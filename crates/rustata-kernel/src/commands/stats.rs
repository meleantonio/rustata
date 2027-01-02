//! Descriptive-statistics and export commands of the locked W3 replication workflows:
//! `correlate`, `tabstat` (with `save`), `codebook`, `outsheet`, and `tabulate ...,
//! summarize()`.
//!
//! Every observable result (`r()` contents, written files) was established by black-box
//! differential execution against StataNow/SE 19.5:
//!
//! - `correlate` deletes observations casewise over its numeric variables (string variables,
//!   named or not, are skipped; `r(102)` when none is left) and saves `r(N)`, `r(rho)` (the
//!   correlation of the first two variables; `0` with a single variable) and the correlation
//!   matrix `r(C)` (bare variable-name stripes); `covariance` saves the covariance matrix and
//!   `r(cov_12)`, `r(Var_1)`, `r(Var_2)` instead of `r(rho)` (`0` past a single variable);
//! - `tabstat` (`statistics()`, abbreviated down to `s()`, or `stats()`) saves results only
//!   with `save`: `r(StatTotal)` (one row per statistic, named `N`, `Mean`, `SD`, ...; each
//!   variable over its own non-missing observations), plus with `by(var)` one `r(Stat#)` and
//!   `r(name#)` per nonmissing group in ascending order; without `save`, `r()` is cleared;
//! - `codebook` and `tabulate ..., summarize()` only display: `codebook` clears `r()`, while
//!   `tabulate ..., summarize()` drops the `r()` scalars and macros but keeps `r()` matrices;
//! - `outsheet` writes every numeric value in its variable's display format (trimmed), `.` as an
//!   empty field, extended missing values as `.a` ..., value-labelled values as their quoted
//!   label, and every string quoted.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::byte_text::display_text;
use crate::commands::column_numbers::{WeightedRows, Work, in_turn};
use crate::commands::data_glue::{eval_numeric, numeric_as_listed};
use crate::commands::inspect::{first_columns, screen_width};
use crate::commands::result_tables::{Interval, interval};
use crate::commands::tabdisp::{centered, title, wrapped};
use crate::commands::vars_egen::{
    DetailStats, Moments, Need, Numbers, detail_stats, lookup_value_label, value_is_missing,
};
use crate::commands::{
    ParsedOption, RowSelection, eval_row_mask, eval_row_selection, extract_if_in, parse_options,
    quoted_len, resolve_varlist, resolve_varlist_repeats, split_options, split_options_relocated,
    split_quoted_tokens, unquote_stata_string,
};
use crate::dataset::{
    ColumnData, ColumnLevels, FxBuildHasher, PackedLong, RowGroups, StataDataset, StataNum,
    StataStorageType, StataValue, StataVariable, StrLValue,
};
use crate::estimation::estout::abbrev_row_label;
use crate::estimation::mi::counter;
use crate::estimation::multiple_comparisons::{Compared, LargestDifference};
use crate::estimation::pairwise::{numbers_of_columns, sums_of_pairs};
use crate::estimation::sample::{
    WeightKind, WeightSpec, extract_raw_weight_clause, extract_weight_clause,
    extract_weight_clause_with_default,
};
use crate::runtime::expr_ext::{
    DisplayFormat, NumericKind, display_width, format_parsed, parse_display_format,
};
use crate::runtime::str_expr::before_nul;
use crate::session::inner_sorts::sort_keys;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};
use rustata_mata::pairwise::place_of_pair;

/// [`resolve_varlist`] for a command that works through its list one variable at a time: `x y x`
/// is three variables, and `r()` keeps the results of the last (Stata 19.5).
pub(crate) fn resolve_varlist_as_listed(
    dataset: &StataDataset,
    raw: &str,
    empty_means_all: bool,
) -> Result<Vec<String>, SessionError> {
    resolve_varlist_repeats(dataset, raw)
        .or_else(|_| resolve_varlist(dataset, raw, empty_means_all))
}

/// Whether `cmd_lower` is implemented by [`exec_stats_command`].
#[must_use]
pub fn is_stats_command(cmd_lower: &str) -> bool {
    is_correlate(cmd_lower)
        || matches!(
            cmd_lower,
            "tabstat"
                | "codebook"
                | "outsheet"
                | "misstable"
                | "drawnorm"
                | "pwmean"
                | "robvar"
                | "ztesti"
                | "sktest"
                | "cci"
                | "csi"
                | "cc"
                | "cs"
                | "cii"
        )
}

fn is_correlate(cmd_lower: &str) -> bool {
    cmd_lower.len() >= 3 && "correlate".starts_with(cmd_lower)
}

/// Run one of the commands of [`is_stats_command`].
pub fn exec_stats_command(
    session: &mut StataSession,
    cmd_lower: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match cmd_lower {
        // Black-box Stata 19.5: a refused `tabstat` leaves no `r()` results.
        "tabstat" => exec_tabstat(session, rest).inspect_err(|_| session.r_returns_mut().clear()),
        "codebook" => exec_codebook(session, rest),
        "outsheet" => exec_outsheet(session, rest),
        // Black-box Stata 19.5: every error leaves `r()` empty.
        "misstable" => {
            exec_misstable(session, rest).inspect_err(|_| session.r_returns_mut().clear())
        }
        "drawnorm" => exec_drawnorm(session, rest),
        "pwmean" => exec_pwmean(session, rest),
        "robvar" => exec_robvar(session, rest),
        "ztesti" => exec_ztesti(session, rest),
        "sktest" => exec_sktest(session, rest),
        "cci" => exec_cci(session, rest),
        "csi" => exec_csi(session, rest),
        "cc" => exec_cc(session, rest),
        "cs" => exec_cs(session, rest),
        "cii" => exec_cii(session, rest),
        c if is_correlate(c) => exec_correlate(session, rest),
        other => Err(SessionError::not_implemented(other.to_string())),
    }
}

fn opt_matches(name: &str, full: &str, min: usize) -> bool {
    name.len() >= min && full.starts_with(name)
}

/// Finite value of `var` at `row` (`None` for missing values and strings).
fn finite(session: &StataSession, var: &str, row: usize) -> Option<f64> {
    match session.dataset().variable(var)?.data().get_num(row)? {
        StataNum::Finite(v) => Some(v),
        StataNum::Missing(_) => None,
    }
}

fn require_numeric(session: &StataSession, vars: &[String]) -> Result<(), SessionError> {
    for v in vars {
        let var = session.dataset().variable(v).expect("resolved variable");
        if var.storage_type().is_string() {
            return Err(SessionError::runtime(109, "type mismatch"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// correlate
// ---------------------------------------------------------------------------------------------

/// The rows that a command uses: a flag for each row of the data, or for each of a few chosen rows.
///
/// A place is a row of the data, or the place among the chosen rows. Both stand in the order of the
/// data, so that sums over the places take the same numbers one after the other.
pub(crate) struct UsedRows {
    few: Option<Vec<usize>>,
    used: Vec<bool>,
}

impl UsedRows {
    pub(crate) fn new(selection: RowSelection, n_obs: usize) -> Self {
        let few = selection.few_rows(n_obs);
        let used = match (&few, selection) {
            (Some(rows), _) => vec![true; rows.len()],
            (None, RowSelection::Mask(mask)) => mask,
            (None, selection) => selection.to_mask(n_obs),
        };
        Self { few, used }
    }

    /// The row of the data at a place.
    fn row(&self, place: usize) -> usize {
        self.few.as_ref().map_or(place, |rows| rows[place])
    }

    /// Leaves out the rows without `keeps`.
    pub(crate) fn keep_where(&mut self, keeps: impl Fn(usize) -> bool) {
        for place in 0..self.used.len() {
            self.used[place] = self.used[place] && keeps(self.row(place));
        }
    }

    /// Something of the row at each place.
    pub(crate) fn map<T>(&self, of_row: impl Fn(usize) -> T) -> Vec<T> {
        (0..self.used.len())
            .map(|place| of_row(self.row(place)))
            .collect()
    }

    /// The cells of `column` at the places, and which of the places are used.
    fn cells<'a>(&'a self, column: &'a ColumnData) -> (Cow<'a, ColumnData>, &'a [bool]) {
        let cells = match &self.few {
            None => Cow::Borrowed(column),
            Some(rows) => Cow::Owned(column.gather_rows(rows)),
        };
        (cells, &self.used)
    }

    /// Leaves out the rows without a value in `column`.
    pub(crate) fn unselect_missing(&mut self, column: &ColumnData) {
        let Some(rows) = &self.few else {
            return column.unselect_missing(&mut self.used);
        };
        column.gather_rows(rows).unselect_missing(&mut self.used);
    }

    /// Leaves out the places whose number in `values` is NaN.
    pub(crate) fn unselect_nan(&mut self, values: &[f64]) {
        for (used, value) in self.used.iter_mut().zip(values) {
            *used &= !value.is_nan();
        }
    }

    /// Whether any row is used.
    pub(crate) fn any(&self) -> bool {
        self.used.contains(&true)
    }

    /// The used places, each with its row of the data.
    pub(crate) fn places(&self) -> impl Iterator<Item = (usize, usize)> + Clone + '_ {
        let used = self.used.iter().enumerate().filter(|(_, used)| **used);
        used.map(|(place, _)| (place, self.row(place)))
    }

    /// The distinct values of variable number `column` in the used rows, with a code for each place.
    pub(crate) fn levels(
        &self,
        data: &StataDataset,
        column: usize,
        threads: usize,
    ) -> ColumnLevels {
        match &self.few {
            None => data.column_levels(column, &self.used, threads),
            Some(rows) => data.variables()[column].data().levels_in(rows, &self.used),
        }
    }

    /// [`Self::values_or_nan`] of each column.
    pub(super) fn values_of(&self, threads: usize, columns: &[&ColumnData]) -> Vec<Vec<f64>> {
        match &self.few {
            Some(_) => columns.iter().map(|c| self.values_or_nan(c)).collect(),
            None => numbers_of_columns(threads, columns, &self.used),
        }
    }

    /// The numbers of the numeric `column` at all places; NaN if there is none or the row is not used.
    pub(crate) fn values_or_nan(&self, column: &ColumnData) -> Vec<f64> {
        let Some(rows) = &self.few else {
            return column.values_or_nan(&self.used);
        };
        let number = |(&row, &used): (&usize, &bool)| {
            let cell = column.get_num(row).filter(|_| used);
            cell.and_then(StataNum::finite).unwrap_or(f64::NAN)
        };
        rows.iter().zip(&self.used).map(number).collect()
    }
}

/// `correlate [varlist] [if] [in] [weight] [, covariance]` (casewise deletion; supports
/// time-series operators and `aweight`/`fweight`).
fn exec_correlate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use crate::estimation::sample::{WeightKind, extract_weight_clause};
    use crate::runtime::expr::{Expr, eval_expr, parse_expr};

    let (main, opts_raw) = split_options(rest);
    let mut given = std::collections::HashSet::new();
    for opt in parse_options(opts_raw)? {
        let name = opt.raw_name.as_str();
        let bare = name.strip_prefix("no").unwrap_or(name);
        let words = [
            ("covariance", name),
            ("means", name),
            ("format", bare),
            ("wrap", bare),
        ];
        let known = words.iter().find(|(full, name)| opt_matches(name, full, 1));
        if opt.arg.is_some() || !known.is_some_and(|(full, _)| given.insert(*full)) {
            return Err(SessionError::option_not_allowed(name));
        }
    }
    if given.contains("means") {
        return Err(SessionError::not_implemented("correlate, means"));
    }
    let covariance = given.contains("covariance");
    let (main_no_wt, weight_spec) = extract_weight_clause(main)?;
    if let Some(ref wt) = weight_spec
        && !matches!(wt.kind, WeightKind::Analytic | WeightKind::Frequency)
    {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&main_no_wt)?;

    let (vars, strings) = numeric_as_listed(session, &varlist_raw)?;
    for name in strings {
        session.write_output_line(&format!("({name} ignored because string variable)"));
    }
    if vars.is_empty() {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let weight_ast = match &weight_spec {
        Some(wt) => Some((wt.kind, parse_expr(&wt.expr)?)),
        None => None,
    };
    let mut rows = UsedRows::new(selection, session.dataset().n_obs());

    let k = vars.len();
    let mut columns: Vec<&ColumnData> = vars
        .iter()
        .filter_map(|v| Some(session.dataset().variable(v)?.data()))
        .collect();
    for column in &columns {
        rows.unselect_missing(column);
    }
    let mut weights: Option<Vec<f64>> = None;
    if let Some((kind, ast)) = &weight_ast {
        // Mostly a variable.
        let of_variable = match ast {
            Expr::Ident(name) => session.dataset().variable(name).map(StataVariable::data),
            _ => None,
        };
        let of_variable = of_variable.filter(|column| column.storage_type().is_numeric());
        let weight_of_row = |row: usize| match of_variable.and_then(|c| c.get_num(row)) {
            Some(weight) => Ok(weight),
            None => eval_expr(ast, session, Some(row))?.as_num(),
        };
        let weights = weights.insert(vec![0.0; rows.used.len()]);
        for (place, weight) in weights.iter_mut().enumerate() {
            if !rows.used[place] {
                continue;
            }
            match weight_of_row(rows.row(place))? {
                StataNum::Missing(_) => rows.used[place] = false,
                StataNum::Finite(v) => {
                    if v < 0.0 {
                        return Err(SessionError::runtime(402, "negative weights encountered"));
                    }
                    if v == 0.0 {
                        rows.used[place] = false;
                        continue;
                    }
                    if *kind == WeightKind::Frequency && (v.fract().abs() > 1e-9 || v < 1.0) {
                        return Err(SessionError::runtime(
                            401,
                            "may not use noninteger frequency weights",
                        ));
                    }
                    *weight = v;
                }
            }
        }
    }
    let used = || (0..rows.used.len()).filter(|&place| rows.used[place]);
    let weight_at = |row: usize| weights.as_ref().map_or(1.0, |w| w[row]);
    let n_obs = used().count();
    let sum_w: f64 = used().map(weight_at).sum();
    let effective_n = match weight_spec.as_ref().map(|w| w.kind) {
        Some(WeightKind::Frequency) => sum_w,
        _ => n_obs as f64,
    };
    if n_obs == 0 || effective_n < 2.0 {
        // Black-box Stata 19.5: no complete observation is `r(2000)` and a single one
        // `r(2001)`; the failing call clears every `r()` result except a matrix `r(C)` left by
        // an earlier `correlate`, and posts `r(N) = 0`.
        let r = session.r_returns_mut();
        let earlier_c = r.get_matrix("C").cloned();
        r.clear();
        if let Some(c) = earlier_c {
            r.set_matrix("C", c);
        }
        r.set_scalar("N", StataScalar::from_f64(0.0));
        return Err(if n_obs == 0 {
            SessionError::runtime(2000, "no observations")
        } else {
            SessionError::runtime(2001, "insufficient observations")
        });
    }
    // The weight goes to the first variable of a pair, in `sums_of_pairs` to the later column.
    columns.reverse();
    let values = rows.values_of(session.processors(), &columns);
    let sums = sums_of_pairs(session.processors(), &values, weights.as_deref());
    let cov = |a: usize, b: usize| sums[place_of_pair(k - 1 - a, k - 1 - b)].xy;
    // Denominator matching Stata 19.5:
    // - unweighted / fweight: `sum_w - 1` (`n - 1` for unweighted)
    // - aweight: normalized weights `w_i * (n / sum_w)` -> divisor `sum_w * (n - 1) / n`
    let cov_denom = match weight_spec.as_ref().map(|w| w.kind) {
        Some(WeightKind::Analytic) => sum_w * (n_obs as f64 - 1.0) / (n_obs as f64),
        Some(WeightKind::Frequency) => sum_w - 1.0,
        _ => n_obs as f64 - 1.0,
    };
    let mut corr = vec![MatrixCell::Missing(StataMissing::Dot); k * k];
    for a in 0..k {
        for b in a..k {
            let denom = (cov(a, a) * cov(b, b)).sqrt();
            let value = if covariance {
                MatrixCell::Finite(cov(a, b) / cov_denom)
            } else if a == b && cov(a, a) > 0.0 {
                MatrixCell::Finite(1.0)
            } else if denom > 0.0 {
                MatrixCell::Finite(cov(a, b) / denom)
            } else {
                MatrixCell::Missing(StataMissing::Dot)
            };
            corr[a * k + b] = value;
            corr[b * k + a] = value;
        }
    }
    let cell_scalar = |cell: &MatrixCell| match cell {
        MatrixCell::Finite(v) => StataScalar::from_f64(*v),
        MatrixCell::Missing(m) => StataScalar::Missing(*m),
    };
    // Black-box Stata 19.5: a single variable has `r(rho) = 0` (`r(cov_12) = r(Var_2) = 0`).
    let first_pair = if k >= 2 {
        cell_scalar(&corr[1])
    } else {
        StataScalar::Float(0.0)
    };
    let nf = effective_n;
    session.write_output_line(&format!("(obs={})", effective_n as u64));
    session.write_output_line("");
    let width = vars.iter().map(String::len).max().unwrap_or(8).max(12);
    let header: String = vars
        .iter()
        .map(|v| format!(" {:>8}", abbrev(v, 8)))
        .collect();
    session.write_output_line(&format!("{:>width$} |{header}", ""));
    session.write_output_line(&format!("{}-+-{}", "-".repeat(width), "-".repeat(9 * k)));
    let rows_shown = if session.output_enabled() { k } else { 0 };
    for a in 0..rows_shown {
        let cells: String = (0..=a)
            .map(|b| match &corr[a * k + b] {
                MatrixCell::Finite(v) => format!(" {v:>8.4}"),
                MatrixCell::Missing(_) => format!(" {:>8}", "."),
            })
            .collect();
        session.write_output_line(&format!("{:>width$} |{cells}", vars[a]));
    }
    let stripes: Vec<(String, String)> = vars.iter().map(|v| (String::new(), v.clone())).collect();
    let var_2 = if k >= 2 {
        cell_scalar(&corr[k + 1])
    } else {
        StataScalar::Float(0.0)
    };
    let var_1 = cell_scalar(&corr[0]);
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(nf));
    if covariance {
        r.set_scalar("cov_12", first_pair);
        r.set_scalar("Var_1", var_1);
        r.set_scalar("Var_2", var_2);
    } else {
        r.set_scalar("rho", first_pair);
    }
    r.set_matrix("C", StataMatrix::new(k, k, stripes.clone(), stripes, corr));
    Ok(())
}

fn abbrev(name: &str, width: usize) -> String {
    if name.chars().count() <= width {
        name.to_string()
    } else {
        let head: String = name.chars().take(width - 1).collect();
        format!("{head}~")
    }
}

// ---------------------------------------------------------------------------------------------
// tabstat
// ---------------------------------------------------------------------------------------------

/// `tabstat` statistics: name, shortest abbreviation, row name in `r(StatTotal)`.
const TABSTAT_STATS: [(&str, usize, &str); 23] = [
    ("n", 1, "N"),
    ("count", 2, "N"),
    ("mean", 2, "Mean"),
    ("sum", 2, "Sum"),
    ("max", 2, "Max"),
    ("min", 2, "Min"),
    ("range", 1, "Range"),
    ("sd", 2, "SD"),
    ("variance", 1, "Variance"),
    ("cv", 2, "CV"),
    ("semean", 3, "se(mean)"),
    ("skewness", 2, "Skewness"),
    ("kurtosis", 1, "Kurtosis"),
    ("p1", 2, "p1"),
    ("p5", 2, "p5"),
    ("p10", 3, "p10"),
    ("p25", 3, "p25"),
    ("median", 3, "p50"),
    ("p50", 3, "p50"),
    ("p75", 3, "p75"),
    ("p90", 3, "p90"),
    ("p95", 3, "p95"),
    ("p99", 3, "p99"),
];

/// The row names `statistics(arg)` asks for. Black-box Stata 19.5: words are separated by blanks,
/// a comma may only end a word or stand alone, and an empty list is the mean.
fn parse_tabstat_stats(arg: &str) -> Result<Vec<&'static str>, SessionError> {
    let unknown = |word: &str| SessionError::syntax(format!("unknown statistic: {word}"));
    let mut rows = Vec::new();
    let mut comma = false;
    for token in split_quoted_tokens(arg)? {
        for piece in unquote_stata_string(&token)?.split_whitespace() {
            let word = piece.trim_end_matches(',').to_ascii_lowercase();
            match word.as_str() {
                "" => comma = true,
                "q" => rows.extend(["p25", "p50", "p75"]),
                "iqr" => rows.push("IQR"),
                _ => rows.push(
                    TABSTAT_STATS
                        .iter()
                        .find(|(name, min, _)| opt_matches(&word, name, *min))
                        .ok_or_else(|| unknown(piece))?
                        .2,
                ),
            }
        }
    }
    match (rows.is_empty(), comma) {
        (true, true) => Err(unknown(",")),
        (true, false) => Ok(vec!["Mean"]),
        _ => Ok(rows),
    }
}

/// One cell of `r(StatTotal)`. An empty sample has a count and a sum of zero.
fn tabstat_cell(stats: &DetailStats, row: &str) -> MatrixCell {
    let sd = stats.var.map(f64::sqrt);
    let percentile = |name: &str| {
        let p = name.strip_prefix('p')?.parse::<u32>().ok()?;
        stats.pctiles.iter().find(|(q, _)| *q == p)?.1
    };
    let value = match row {
        "N" => Some(stats.n),
        "Sum" => Some(stats.sum),
        "Mean" => stats.mean,
        "Max" => stats.max,
        "Min" => stats.min,
        "Range" => stats.max.zip(stats.min).map(|(max, min)| max - min),
        "SD" => sd,
        "Variance" => stats.var,
        "CV" => sd.zip(stats.mean).map(|(sd, mean)| sd / mean),
        "se(mean)" => sd.map(|sd| sd / stats.n.sqrt()),
        "Skewness" => stats.skewness,
        "Kurtosis" => stats.kurtosis,
        "IQR" => percentile("p75")
            .zip(percentile("p25"))
            .map(|(hi, lo)| hi - lo),
        _ => percentile(row),
    };
    value
        .filter(|v| v.is_finite())
        .map_or(MatrixCell::Missing(StataMissing::Dot), MatrixCell::Finite)
}

/// The weight of each `mask` row (`None`: not in the sample). Black-box Stata 19.5: negative and
/// noninteger weights are refused even where the variables are missing.
fn tabstat_weights(
    session: &StataSession,
    spec: &WeightSpec,
    mask: &[bool],
) -> Result<Vec<Option<f64>>, SessionError> {
    if !matches!(spec.kind, WeightKind::Analytic | WeightKind::Frequency) {
        return Err(SessionError::runtime(
            101,
            format!("{}s not allowed", spec.kind.stata_name()),
        ));
    }
    eval_numeric(session, &spec.expr)?
        .into_iter()
        .zip(mask)
        .map(|(value, &keep)| match value {
            StataNum::Finite(w) if keep && w < 0.0 => {
                Err(SessionError::runtime(402, "negative weights encountered"))
            }
            StataNum::Finite(w)
                if keep && spec.kind == WeightKind::Frequency && w.fract() != 0.0 =>
            {
                Err(SessionError::runtime(
                    401,
                    "may not use noninteger frequency weights",
                ))
            }
            StataNum::Finite(w) if keep && w > 0.0 => Ok(Some(w)),
            _ => Ok(None),
        })
        .collect()
}

/// The statistics of each of `columns` in each of `samples`, which are lists of rows.
fn summaries_of(
    threads: usize,
    columns: &[&ColumnData],
    samples: &[&[usize]],
    weights: Option<(&[Option<f64>], WeightKind)>,
    need: Need<'_>,
) -> Vec<Vec<DetailStats>> {
    /// Small samples are taken together until they have this many rows.
    const ROWS_AT_ONCE: usize = 1 << 14;
    let mut parts: Vec<&[&[usize]]> = Vec::new();
    let (mut first, mut rows, mut all, mut longest) = (0, 0, 0, 0);
    for (place, sample) in samples.iter().enumerate() {
        rows += sample.len();
        all += sample.len();
        longest = longest.max(sample.len());
        if rows >= ROWS_AT_ONCE || place + 1 == samples.len() {
            parts.push(&samples[first..=place]);
            (first, rows) = (place + 1, 0);
        }
    }
    let work = Work {
        numbers: columns.len() * all,
        shared_from: 1 << 18,
        held: longest,
    };
    let count = columns.len() * parts.len();
    let mut found = in_turn(threads, count, &work, |lists, k| -> Vec<DetailStats> {
        let column = columns[k / parts.len()];
        let summary = |&rows: &&[usize]| {
            let numbers = match weights {
                Some((weights, kind)) => {
                    let rows = WeightedRows { rows, weights };
                    Numbers::Weighted(lists.weighted(column, &rows), kind)
                }
                None => Numbers::Plain(lists.plain(column, rows)),
            };
            detail_stats(numbers, need, false)
        };
        parts[k % parts.len()].iter().map(summary).collect()
    })
    .into_iter();
    (columns.iter())
        .map(|_| found.by_ref().take(parts.len()).flatten().collect())
        .collect()
}

/// `tabstat varlist [if] [in] [aweight|fweight] [, statistics() by() save casewise ...]`: every
/// variable uses its own non-missing observations.
/// `tabstat` sorts by the groups, and for percentiles the values of each group and of all.
fn count_tabstat_sorts(
    session: &StataSession,
    by: Option<&String>,
    groups: Option<&RowGroups>,
    kept: &[usize],
    columns: Option<&Vec<&ColumnData>>,
    with_total: bool,
) {
    let Some(columns) = columns else {
        if let Some(by) = by.filter(|_| groups.is_some()) {
            // The groups are the values of `by` in rising order.
            let (rows, by) = (session.dataset().n_obs(), std::slice::from_ref(by));
            session.inner_sort_of_rows(rows, kept.iter().copied(), by);
        }
        return;
    };
    if groups.is_none() {
        for column in columns {
            let numbers = kept.iter().filter_map(|&row| column.get_num(row));
            session.inner_value_sort(numbers.filter_map(StataNum::finite));
        }
        return;
    }
    let rows = session.dataset().n_obs();
    let members = || groups.into_iter().flatten();
    let in_order = (members().flatten().enumerate()).all(|(place, &row)| place == row);
    if !in_order && let Some(counts) = counts_of_mixed_groups(members(), columns) {
        session.skip_sort(rows);
        for numbers in &counts {
            session.skip_sort(numbers / 2);
        }
        for column in (0..columns.len()).filter(|_| with_total) {
            let numbers = counts.iter().skip(column).step_by(columns.len());
            session.skip_sort(numbers.sum::<usize>() / 2);
        }
        return;
    }
    let mut number = vec![PackedLong::MISSING_DOT; rows];
    for (group, members) in groups.into_iter().flatten().enumerate() {
        for &row in members {
            number[row] = PackedLong::finite(group as i32);
        }
    }
    let number = StataVariable::new("group", ColumnData::Long(number.into()));
    let by_group = sort_keys(rows, [number]);
    let sorted = session.sort_order_of(&by_group, &[0], 0, rows, false);
    let sorted = sorted.as_deref();
    let mut start = 0;
    let sizes = groups.into_iter().flatten().map(<[usize]>::len);
    let parts = sizes.map(|size| {
        start += size;
        start - size..start
    });
    let parts: Vec<std::ops::Range<usize>> =
        parts.chain(with_total.then_some(0..kept.len())).collect();
    for part in parts {
        for column in columns {
            let values = (part.clone()).map(|place| sorted.map_or(place, |sorted| sorted[place]));
            let finite = values.filter_map(|row| column.get_num(row).and_then(StataNum::finite));
            session.inner_value_sort(finite);
        }
    }
}

/// How many numbers each of `columns` has in each group, if in all of them so many pairs of rows
/// differ that an order by chance neither rises nor falls (less than one time in 10^12).
fn counts_of_mixed_groups<'a>(
    groups: impl Iterator<Item = &'a [usize]>,
    columns: &[&ColumnData],
) -> Option<Vec<usize>> {
    const ENOUGH: usize = 41;
    let mut counts = Vec::new();
    for group in groups {
        for column in columns {
            let number = |row: &usize| column.get_num(*row).and_then(StataNum::finite);
            let differ = |pair: &&[usize]| match (number(&pair[0]), number(&pair[1])) {
                (Some(a), Some(b)) => a != b,
                _ => false,
            };
            let mixed = group.chunks_exact(2).filter(differ).take(ENOUGH).count();
            if mixed < ENOUGH {
                return None;
            }
            counts.push(group.iter().filter_map(number).count());
        }
    }
    Some(counts)
}

fn exec_tabstat(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    /// Options without an argument, each with a `no` form.
    const FLAGS: [(&str, usize); 8] = [
        ("save", 4),
        ("missing", 1),
        ("casewise", 4),
        ("same", 4),
        ("total", 1),
        ("longstub", 2),
        ("separator", 3),
        ("format", 1),
    ];
    const WITH_ARG: [(&str, usize); 6] = [
        ("statistics", 1),
        ("by", 2),
        ("columns", 1),
        ("format", 1),
        ("labelwidth", 2),
        ("varwidth", 2),
    ];
    let (main, opts_raw) = split_options_relocated(rest)?;
    let mut stats = vec!["Mean"];
    let mut by: Option<String> = None;
    // The table alone: the posted matrices keep statistics x variables.
    let mut style = TabstatStyle::default();
    let mut seen: Vec<(&str, bool)> = Vec::new();
    // Black-box Stata 19.5: option names are case-sensitive and none may be repeated.
    for opt in parse_options(&opts_raw)? {
        let raw = opt.raw_name.as_str();
        let find = |table: &[(&'static str, usize)], word: &str| {
            let mut names = table
                .iter()
                .filter(|(name, min)| opt_matches(word, name, *min));
            names.next().map(|(name, _)| *name)
        };
        let (name, on) = match (&opt.arg, raw.strip_prefix("no")) {
            (Some(_), _) if raw == "stats" => (Some("statistics"), true),
            (Some(_), _) => (find(&WITH_ARG, raw), true),
            (None, Some(word)) => (find(&FLAGS, word), false),
            (None, None) => (find(&FLAGS, raw), true),
        };
        let name = name.ok_or_else(|| SessionError::syntax(format!("option {raw} not allowed")))?;
        if seen.iter().any(|(other, _)| *other == name) {
            return Err(SessionError::syntax(format!(
                "option {raw} already specified"
            )));
        }
        seen.push((name, on));
        let Some(arg) = opt.arg.as_deref().map(str::trim) else {
            style.own_formats |= name == "format" && on;
            continue;
        };
        if name == "statistics" {
            stats = parse_tabstat_stats(arg)?;
            continue;
        }
        let value = unquote_stata_string(arg)?;
        let refused = || SessionError::syntax(format!("option {raw}({arg}) invalid"));
        match name {
            "by" if !value.is_empty() => {
                let vars = resolve_varlist_repeats(session.dataset(), &value).or_else(|err| {
                    // A quoted blank is a list without variables.
                    if value.trim().is_empty() {
                        Ok(Vec::new())
                    } else {
                        Err(err)
                    }
                })?;
                let [var] = vars.as_slice() else {
                    return Err(SessionError::runtime(103, "by() takes one variable"));
                };
                by = Some(var.clone());
            }
            "columns" if "variables".starts_with(&value) => style.stat_columns = Some(false),
            "columns" if value == "stats" || "statistics".starts_with(&value) => {
                style.stat_columns = Some(true);
            }
            "columns" => return Err(refused()),
            // Empty, it is not `format`: it asks for nothing.
            "format" if value.is_empty() => {}
            "format" if parse_display_format(value.trim()).is_some() => {
                style.format = Some(value.trim().to_string());
            }
            "format" if value.contains(' ') => return Err(refused()),
            "format" => {
                return Err(SessionError::runtime(
                    120,
                    format!("invalid %format {value}"),
                ));
            }
            "labelwidth" | "varwidth" => {
                let width = arg.replace(['d', 'D'], "e").parse::<f64>();
                let width = width.ok().filter(|w| f64::from(*w as i32) == *w);
                let width = width.ok_or_else(refused)?;
                let used = width.clamp(8.0, 32.0);
                if used != width {
                    // The note on `varwidth()` comes first.
                    let place = if name == "varwidth" {
                        0
                    } else {
                        style.notes.len()
                    };
                    let note =
                        format!("(option {name}() outside valid range 8..32; {used} assumed)");
                    style.notes.insert(place, note);
                }
                let place = match name {
                    "varwidth" => &mut style.variable_width,
                    _ => &mut style.label_width,
                };
                *place = Some(used as usize);
            }
            _ => {}
        }
    }
    let enabled = |name: &str| seen.contains(&(name, true));
    style.longstub = enabled("longstub") || style.variable_width.is_some();
    style.separators = !seen.contains(&("separator", false));
    style.total = !seen.contains(&("total", false));
    let (body, weight) = extract_weight_clause(&main)?;
    let (varlist, if_expr, in_range) = extract_if_in(&body)?;
    if varlist.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let vars = resolve_varlist_repeats(session.dataset(), &varlist)?;
    require_numeric(session, &vars)?;
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let weights = match &weight {
        Some(spec) => Some(tabstat_weights(
            session,
            spec,
            &selection.to_mask(ds.n_obs()),
        )?),
        None => None,
    };
    let by_var = by.as_deref().and_then(|name| ds.variable(name));
    let casewise = enabled("casewise") || enabled("same");
    // Black-box Stata 19.5: a missing `by()` value (`.`, each extended code separately, or `""`)
    // is a group of its own only under `missing`; otherwise it is not in `r(StatTotal)` either.
    let with_missing = enabled("missing");
    let is_kept = |row: usize| {
        weights.as_ref().is_none_or(|w| w[row].is_some())
            && (!casewise || vars.iter().all(|v| finite(session, v, row).is_some()))
            && by_var
                .and_then(|v| v.data().get(row))
                .is_none_or(|level| with_missing || !value_is_missing(&level))
    };
    let mut kept = Vec::with_capacity(selection.count());
    selection.for_each_row(|row| {
        if is_kept(row) {
            kept.push(row);
        }
    });
    if kept.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let kind = weight.as_ref().map(|w| w.kind);
    let any = |wanted: fn(&str) -> bool| stats.iter().any(|row| wanted(row));
    let mut wanted: Vec<u32> = Vec::new();
    for row in &stats {
        if *row == "IQR" {
            wanted.extend([25, 75]);
        } else {
            wanted.extend(row.strip_prefix('p').and_then(|p| p.parse::<u32>().ok()));
        }
    }
    let need = Need {
        moments: if any(|row| matches!(row, "Skewness" | "Kurtosis")) {
            Moments::Shape
        } else {
            Moments::Variance
        },
        percentiles: &wanted,
    };
    let k = vars.len();
    let columns: Vec<&ColumnData> = vars
        .iter()
        .filter_map(|v| Some(ds.variable(v)?.data()))
        .collect();
    // `r(name#)` is the value label of the group, else its value; it is undefined for `""`.
    let by_column = by.as_deref().and_then(|name| ds.variable_index(name));
    let by_groups = by_column.map(|column| ds.group_rows_sorted(&[column], &kept));
    let name_of = |rows: &[usize]| {
        let name = match by_var?.data().get(rows[0])? {
            StataValue::Numeric(num) => match (lookup_value_label(ds, by_var?, num), num) {
                (Some(label), _) => label.to_string(),
                (None, StataNum::Finite(v)) => crate::session::format_macro_number(v),
                (None, StataNum::Missing(m)) => m.to_string(),
            },
            text => crate::byte_text::bytes_to_text(text.as_bytes_if_string()?).into_owned(),
        };
        Some(name)
    };
    let names: Vec<Option<String>> = by_groups.iter().flatten().map(name_of).collect();
    // The groups and all of them together.
    let samples: Vec<&[usize]> = by_groups.iter().flatten().chain([&kept[..]]).collect();
    let summaries = summaries_of(
        session.processors(),
        &columns,
        &samples,
        weights.as_deref().zip(kind),
        need,
    );
    let cells_of = |sample: usize| -> Vec<MatrixCell> {
        let mut cells = Vec::with_capacity(stats.len() * k);
        for row in &stats {
            cells.extend(summaries.iter().map(|of| tabstat_cell(&of[sample], row)));
        }
        cells
    };
    let groups: Vec<(String, Vec<MatrixCell>)> = (names.into_iter().enumerate())
        .filter_map(|(group, name)| Some((name?, cells_of(group))))
        .collect();
    let cells = cells_of(samples.len() - 1);
    let percentiles = !wanted.is_empty();
    count_tabstat_sorts(
        session,
        by.as_ref(),
        by_groups.as_ref(),
        &kept,
        percentiles.then_some(&columns),
        !seen.contains(&("total", false)),
    );
    let firsts = by_groups.iter().flat_map(|all| all.iter());
    let firsts: Vec<usize> = firsts.map(|rows| rows[0]).collect();
    let shown: Vec<&[MatrixCell]> = groups.iter().map(|(_, cells)| cells.as_slice()).collect();
    let by_column = by_var.map(|var| (var, firsts.as_slice()));
    let lines = style.table(session, &vars, &stats, by_column, &shown, &cells);
    for line in lines {
        session.write_output_line(&line);
    }
    let table = |cells: Vec<MatrixCell>| {
        StataMatrix::new(
            stats.len(),
            k,
            stats
                .iter()
                .map(|row| (String::new(), (*row).to_string()))
                .collect(),
            vars.iter().map(|v| (String::new(), v.clone())).collect(),
            cells,
        )
    };
    let (save, total) = (enabled("save"), !seen.contains(&("total", false)));
    let r = session.r_returns_mut();
    r.clear();
    // Black-box Stata 19.5: results are saved only with `save`.
    if save {
        for (g, (name, cells)) in groups.into_iter().enumerate() {
            if !name.is_empty() {
                r.set_macro(format!("name{}", g + 1), name);
            }
            r.set_matrix(format!("Stat{}", g + 1), table(cells));
        }
        if total {
            r.set_matrix("StatTotal", table(cells));
        }
    }
    Ok(())
}

/// How `tabstat` prints its table. The rules are black-box StataNow/SE 19.5.
#[derive(Default)]
struct TabstatStyle {
    /// Statistics across, variables down. Unless asked, only a single variable is shown so.
    stat_columns: Option<bool>,
    /// `format(%fmt)`, for all numbers.
    format: Option<String>,
    /// `format`: every variable in its own format.
    own_formats: bool,
    label_width: Option<usize>,
    variable_width: Option<usize>,
    /// `longstub`, which `varwidth()` implies.
    longstub: bool,
    separators: bool,
    total: bool,
    /// What it says about the options above the table.
    notes: Vec<String>,
}

impl TabstatStyle {
    /// The lines of the table: one section for each of the `groups` of `by`, whose first rows are
    /// known, and one for `total`. All cells are statistics x `vars`.
    fn table(
        &self,
        session: &StataSession,
        vars: &[String],
        stats: &[&str],
        by: Option<(&StataVariable, &[usize])>,
        groups: &[&[MatrixCell]],
        total: &[MatrixCell],
    ) -> Vec<String> {
        if by.is_none() && !self.total {
            return vec!["nothing to display".to_string()];
        }
        let ds = session.dataset();
        let names: Vec<String> = ds.variables().iter().map(|v| v.name.clone()).collect();
        let short = |name: &str, width: usize| {
            display_text(&abbrev_row_label(name, width, true, &names)).into_owned()
        };
        let stat_columns = self.stat_columns.unwrap_or(vars.len() == 1);
        let mut formats: Vec<DisplayFormat> = vars
            .iter()
            .map(|name| {
                let own = ds.variable(name).filter(|_| self.own_formats);
                let own = own.map(|var| var.display_format.as_str());
                let format = own.or(self.format.as_deref()).unwrap_or("%9.0g");
                parse_display_format(format).unwrap_or_else(|| table_format("%9.0g", 9))
            })
            .collect();
        let widest = formats.iter().map(display_width).max().unwrap_or(9);
        let cell_width = widest.max(9);
        for format in &mut formats {
            // A format for text only sets the width of the column.
            if matches!(format, DisplayFormat::Str { .. }) {
                *format = table_format("%10.0g", 10);
            }
        }
        let padded = |text: &str, width: usize| {
            format!("{:1$}{text}", "", width.saturating_sub(screen_width(text)))
        };

        let mut lines = self.notes.clone();
        let line_size = session.linesize().max(20);
        let shown_names: Vec<_> = vars.iter().map(|v| display_text(v)).collect();
        if let Some((by, _)) = by.filter(|_| !self.longstub) {
            let label = by.label.as_deref().filter(|label| !label.is_empty());
            let label = label.map_or(String::new(), |label| format!("({})", display_text(label)));
            let contents = if stat_columns {
                format!("Summary for variables: {}", shown_names.join(" "))
            } else {
                format!("Summary statistics: {}", stats.join(", "))
            };
            lines.push(String::new());
            lines.extend(continued_lines(&contents, line_size));
            let group = format!("Group variable: {} {label}", display_text(&by.name));
            lines.extend(continued_lines(&group, line_size));
        }

        // The left side: a group, a variable or a statistic, or two of them.
        let group_column = by.map(|(by, firsts)| tabstat_groups(ds, by, firsts, self.label_width));
        let two = group_column.is_none() || self.longstub;
        let (row_title, row_width) = match (stat_columns, two) {
            (_, false) => ("", 0),
            (true, _) => ("Variable", self.variable_width.unwrap_or(12)),
            (false, _) => ("Stats", 8),
        };
        let row_names: Vec<String> = if stat_columns {
            vars.iter()
                .map(|name| short(name, row_width.max(8)))
                .collect()
        } else {
            stats.iter().map(|name| (*name).to_string()).collect()
        };
        let left_side = |group: &str, row: &str| match &group_column {
            None => padded(row, row_width),
            Some((width, _)) if !self.longstub => padded(group, *width),
            Some((width, _)) => {
                let gap = width.saturating_sub(screen_width(group)) + 1;
                format!("{group}{:gap$}{}", "", padded(row, row_width))
            }
        };
        let title = by.map_or(String::new(), |(by, _)| {
            let width = group_column.as_ref().map_or(0, |(width, _)| *width);
            short(&by.name, width)
        });
        let corner = left_side(&title, row_title);
        let left_width = screen_width(&corner);

        let columns = if stat_columns {
            stats.len()
        } else {
            vars.len()
        };
        let room = line_size.saturating_sub(left_width + 2);
        let at_once = (room / (cell_width + 1)).max(1);
        for first in (0..columns).step_by(at_once) {
            let block = first..columns.min(first + at_once);
            let rule = "-".repeat((cell_width + 1) * block.len());
            let inner_rule = format!("{}+{rule}", "-".repeat(left_width + 1));
            let titles = block.clone().map(|c| {
                let title = match stat_columns {
                    true => stats[c].to_string(),
                    false => short(&vars[c], 8),
                };
                format!(" {}", padded(&title, cell_width))
            });
            lines.push(String::new());
            lines.push(format!("{corner} |{}", titles.collect::<String>()));
            let section = |name: &str, cells: &[MatrixCell], lines: &mut Vec<String>| {
                for (r, row_name) in row_names.iter().enumerate() {
                    let numbers = block.clone().map(|c| {
                        let (stat, var) = if stat_columns { (c, r) } else { (r, c) };
                        let text = match &cells[stat * vars.len() + var] {
                            MatrixCell::Finite(v) => {
                                format_parsed(StataNum::Finite(*v), &formats[var])
                            }
                            MatrixCell::Missing(_) => Some(".".to_string()),
                        };
                        let text = text.unwrap_or_default();
                        format!(" {}", padded(text.trim_start(), cell_width))
                    });
                    let name = if r == 0 { name } else { "" };
                    let numbers: String = numbers.collect();
                    lines.push(format!("{} |{numbers}", left_side(name, row_name)));
                }
            };
            let texts = group_column.iter().flat_map(|(_, texts)| texts);
            for (at, (text, cells)) in texts.zip(groups).enumerate() {
                if at == 0 || self.separators && row_names.len() > 1 {
                    lines.push(inner_rule.clone());
                }
                section(text, cells, &mut lines);
            }
            if by.is_none() || self.total {
                lines.push(inner_rule);
                section("Total", total, &mut lines);
            }
            lines.push(format!("{}{rule}", "-".repeat(left_width + 2)));
        }
        lines
    }
}

/// [`first_columns`] for a text of any length, which that function shortens one character at a time.
fn cut_to_columns(text: &str, width: usize) -> &str {
    // Every character takes at least one column.
    let end = text
        .char_indices()
        .nth(width + 1)
        .map_or(text.len(), |c| c.0);
    first_columns(&text[..end], width)
}

/// `text` in lines of `width` columns. After the first they begin with `> `.
fn continued_lines(text: &str, width: usize) -> Vec<String> {
    let first = cut_to_columns(text, width);
    let mut lines = vec![first.to_string()];
    let mut rest = &text[first.len()..];
    while !rest.is_empty() {
        let part = cut_to_columns(rest, width - 2);
        lines.push(format!("> {part}"));
        rest = &rest[part.len()..];
    }
    lines
}

/// The width of the column with the groups of `by`, and the name of each group, given one of its
/// rows. Longer names are cut, dates stick out.
fn tabstat_groups(
    ds: &StataDataset,
    by: &StataVariable,
    firsts: &[usize],
    label_width: Option<usize>,
) -> (usize, Vec<String>) {
    let most = label_width.unwrap_or(16);
    let format = parse_display_format(&by.display_format);
    let date = format.filter(|format| matches!(format, DisplayFormat::Time { .. }));
    let name_width = screen_width(&display_text(&by.name));
    let width = match (by.storage_type(), &by.value_label_name) {
        (StataStorageType::Str(length), _) => usize::from(length).min(most).max(6),
        (StataStorageType::StrL, _) => most,
        (_, _) if date.is_some() => 9,
        (_, Some(label)) => {
            // Also the texts that no group has.
            let texts = ds.value_labels().get(label.as_str());
            let texts = texts.iter().flat_map(|texts| texts.values());
            let longest = texts.map(|text| screen_width(&display_text(text))).max();
            longest.unwrap_or(0).min(most).max(6)
        }
        _ => 8,
    };
    let width = if date.is_some() {
        width
    } else {
        width.max(name_width)
    };
    let text = |&row: &usize| {
        let Some(value) = by.data().get(row) else {
            return String::new();
        };
        let text = match (&value, &date) {
            (StataValue::Numeric(num), date) => match (lookup_value_label(ds, by, *num), num) {
                (Some(label), _) => display_text(label).into_owned(),
                (None, _) if by.value_label_name.is_none() && date.is_some() => {
                    let shown = date.as_ref().and_then(|date| {
                        let text = format_parsed(*num, date)?;
                        Some(format!("{text:>0$}", display_width(date)))
                    });
                    return shown.unwrap_or_default();
                }
                (None, StataNum::Finite(v)) => crate::session::format_macro_number(*v),
                (None, StataNum::Missing(m)) => m.to_string(),
            },
            (text, _) => {
                let bytes = text.as_bytes_if_string().unwrap_or_default();
                String::from_utf8_lossy(bytes).into_owned()
            }
        };
        cut_to_columns(&text, width).to_string()
    };
    (width, firsts.iter().map(text).collect())
}

// ---------------------------------------------------------------------------------------------
// codebook
// ---------------------------------------------------------------------------------------------

/// Whether a look at some of the rows already finds ten different values.
fn has_ten_values(column: &ColumnData, rows: &[usize]) -> bool {
    const LOOKS: usize = 1000;
    let mut found: Vec<usize> = Vec::new();
    for &row in rows.iter().step_by(rows.len() / LOOKS + 1) {
        if !found
            .iter()
            .any(|&other| column.cmp_rows(other, row).is_eq())
        {
            found.push(row);
            if found.len() == 10 {
                return true;
            }
        }
    }
    false
}

/// `codebook [varlist] [if] [in] [, options]`: a short description per variable; `r()` is cleared.
/// `codebook` sorts by each variable, one after the other, and once more to tabulate up to 9 values.
fn count_codebook_sorts(session: &StataSession, sample: &RowSelection, names: &[String]) {
    let data = session.dataset();
    let rows = data.n_obs();
    let in_sample: Vec<usize> = sample.rows().collect();
    let all = in_sample.len() == rows;
    let mut is_shuffled = false;
    for key in names.iter().filter_map(|name| data.variable_index(name)) {
        let column = data.variables()[key].data();
        let is_sorted = if is_shuffled {
            all && (1..rows).all(|row| column.cmp_rows(0, row).is_eq())
        } else {
            // The rows of the sample stand in front of the others.
            in_sample.iter().enumerate().all(|(place, &row)| {
                row == place && (row == 0 || column.cmp_rows(row - 1, row).is_le())
            })
        };
        if !is_sorted {
            session.skip_sort(rows);
            is_shuffled = true;
        }
        if !has_ten_values(column, &in_sample)
            && (2..=9).contains(&data.group_rows_sorted(&[key], &in_sample).len())
        {
            session.skip_sort(rows);
        }
    }
}

fn exec_codebook(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut compact = false;
    let mut dots = false;
    let mut non_compact_opt = false;
    let mut seen_header = false;
    let mut seen_noheader = false;
    let mut seen_notes = false;
    let mut seen_nonotes = false;
    let mut requested_langs: Vec<String> = Vec::new();
    for opt in parse_options(opts_raw)? {
        // Black-box Stata 19.5: `codebook` option names are case-sensitive (`ALL`/`Compact` are
        // r(198)), `dots`/`noheader`/`nonotes` cannot be repeated or combined with `header`/`notes`,
        // `compact` allows `dots`/`noheader`/`nonotes` and rejects all other options, `tabulate(#)`
        // accepts 32-bit signed integers (including `1e2`, rejecting `3e9`/`2.5`), and
        // `languages(...)` accepts quoted tokens and `_all` (validating unknown names as r(100)
        // after varlist resolution).
        let raw = opt.raw_name.as_str();
        let has_arg = opt.arg.is_some();
        let valid = match raw {
            s if !s.is_empty() && "compact".starts_with(s) => {
                if has_arg {
                    false
                } else {
                    compact = true;
                    true
                }
            }
            "dots" => {
                if has_arg || dots {
                    false
                } else {
                    dots = true;
                    true
                }
            }
            s if !s.is_empty() && "all".starts_with(s) => {
                non_compact_opt = true;
                !has_arg
            }
            s if !s.is_empty() && "mv".starts_with(s) => {
                non_compact_opt = true;
                !has_arg
            }
            s if !s.is_empty() && "header".starts_with(s) => {
                non_compact_opt = true;
                if has_arg || seen_noheader {
                    false
                } else {
                    seen_header = true;
                    true
                }
            }
            s if s.len() >= 3 && "noheader".starts_with(s) => {
                if has_arg || seen_header || seen_noheader {
                    false
                } else {
                    seen_noheader = true;
                    true
                }
            }
            s if !s.is_empty() && "notes".starts_with(s) => {
                non_compact_opt = true;
                if has_arg || seen_nonotes {
                    false
                } else {
                    seen_notes = true;
                    true
                }
            }
            s if s.len() >= 3 && "nonotes".starts_with(s) => {
                if has_arg || seen_notes || seen_nonotes {
                    false
                } else {
                    seen_nonotes = true;
                    true
                }
            }
            s if !s.is_empty() && "problems".starts_with(s) => {
                non_compact_opt = true;
                !has_arg
            }
            s if !s.is_empty() && "detail".starts_with(s) => {
                non_compact_opt = true;
                !has_arg
            }
            s if !s.is_empty() && "tabulate".starts_with(s) => {
                non_compact_opt = true;
                opt.arg.as_deref().map(str::trim).is_some_and(|a| {
                    !a.is_empty()
                        && a.parse::<f64>().is_ok_and(|v| {
                            v.is_finite()
                                && v.fract() == 0.0
                                && v >= f64::from(i32::MIN)
                                && v <= f64::from(i32::MAX)
                        })
                })
            }
            s if s.len() >= 4 && "languages".starts_with(s) => {
                non_compact_opt = true;
                if let Some(arg) = opt.arg.as_deref() {
                    for tok in crate::commands::split_quoted_tokens(arg)? {
                        let name = crate::commands::unquote_stata_string(&tok)?;
                        if !name.is_empty() {
                            requested_langs.push(name);
                        }
                    }
                }
                true
            }
            _ => false,
        };
        if !valid {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.raw_name
            )));
        }
    }
    if (dots && !compact) || (compact && non_compact_opt) {
        return Err(SessionError::syntax(
            "option combination not allowed on codebook",
        ));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist_as_listed(session.dataset(), &varlist_raw, true)?;
    if !requested_langs.is_empty() {
        let defined: Vec<&str> = session
            .dataset()
            .characteristic("_dta", "_lang_list")
            .map(|s| s.split_whitespace().collect())
            .filter(|v: &Vec<&str>| !v.is_empty())
            .unwrap_or_else(|| vec!["default"]);
        for lang in &requested_langs {
            if lang != "_all" && !defined.iter().any(|&d| d == lang) {
                return Err(SessionError::runtime(
                    100,
                    format!("language {lang} not found"),
                ));
            }
        }
    }
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    // Black-box Stata 19.5: non-`compact` `codebook` initializes `_dta[_lang_c]` and
    // `_dta[_lang_list]` to `"default"` when absent (even when `_N == 0`, before `r(2000)`),
    // without marking the dataset dirty (`c(changed)`).
    if !compact {
        let ds = session.dataset_mut();
        let was_dirty = ds.is_dirty();
        if ds.characteristic("_dta", "_lang_c").is_none() {
            ds.set_characteristic("_dta", "_lang_c", "default".to_string());
        }
        if ds.characteristic("_dta", "_lang_list").is_none() {
            ds.set_characteristic("_dta", "_lang_list", "default".to_string());
        }
        if !was_dirty {
            ds.mark_clean();
        }
    }
    if sample.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if !compact {
        count_codebook_sorts(session, &sample, &vars);
    }
    // Nothing but the text needs the values.
    if !session.output_enabled() {
        session.r_returns_mut().clear();
        return Ok(());
    }
    let mut lines = Vec::new();
    for v in &vars {
        let var = session.dataset().variable(v).expect("resolved variable");
        let data = var.data();
        // A binary `strL` counts apart from the same text.
        let mut numbers: std::collections::HashSet<u64> = Default::default();
        let mut texts: std::collections::HashSet<(bool, &[u8])> = Default::default();
        let mut missing = 0usize;
        let mut total = 0usize;
        sample.for_each_row(|row| {
            total += 1;
            match data {
                ColumnData::Str(col) => {
                    texts.insert((false, col.bytes_at(row)));
                }
                ColumnData::StrL(values) => {
                    let value = &values[row];
                    texts.insert((matches!(value, StrLValue::Binary(_)), value.as_bytes()));
                }
                _ => match data.get_num(row) {
                    Some(StataNum::Finite(x)) => {
                        numbers.insert(x.to_bits());
                    }
                    Some(StataNum::Missing(_)) => missing += 1,
                    None => {}
                },
            }
        });
        lines.push(format!("{v}  {}", var.label.clone().unwrap_or_default()));
        lines.push(format!(
            "    unique values: {}    missing .: {missing}/{total}",
            numbers.len() + texts.len()
        ));
    }
    for line in lines {
        session.write_output_line(&line);
    }
    session.r_returns_mut().clear();
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// outsheet
// ---------------------------------------------------------------------------------------------

/// `outsheet [varlist] using filename [if] [in] [, comma nonames nolabel noquote replace
/// delimiter("char")]` (a file name without an extension gets `.out`).
fn exec_outsheet(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut replace = false;
    let mut delimiter = "\t".to_string();
    let mut names = true;
    let mut labels = true;
    let mut quote = true;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        if name == "replace" {
            replace = true;
        } else if opt_matches(&name, "comma", 1) {
            delimiter = ",".to_string();
        } else if opt_matches(&name, "nonames", 4) {
            names = false;
        } else if opt_matches(&name, "nolabel", 3) {
            labels = false;
        } else if opt_matches(&name, "noquote", 3) {
            quote = false;
        } else if opt_matches(&name, "delimiter", 5) {
            let arg = opt.arg.unwrap_or_default();
            delimiter = arg.trim().trim_matches('"').to_string();
        } else {
            return Err(SessionError::not_implemented(format!("outsheet, {name}")));
        }
    }
    let (varlist_raw, raw_path, if_expr, in_range) =
        crate::commands::io::parse_export_delimited_main(main)?;
    let vars = resolve_varlist(session.dataset(), &varlist_raw, true)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let mut path = session.lexical_path(&raw_path);
    if path.extension().is_none() {
        path = path.with_extension("out");
    }
    let path = session.authorize_path(&path, crate::session::PathAccess::Write)?;
    let ds = session.dataset();
    struct OutsheetCol<'a> {
        data: &'a ColumnData,
        value_label_name: Option<&'a str>,
        parsed_fmt: Option<DisplayFormat>,
    }
    let cols: Vec<OutsheetCol<'_>> = vars
        .iter()
        .map(|v| {
            let var = ds.variable(v).expect("resolved variable");
            let value_label_name = if labels {
                var.value_label_name.as_deref()
            } else {
                None
            };
            let parsed_fmt =
                parse_display_format(&var.display_format).map(DisplayFormat::in_data_file);
            OutsheetCol {
                data: var.data(),
                value_label_name,
                parsed_fmt,
            }
        })
        .collect();
    let selected_rows = mask.iter().filter(|&&on| on).count();
    let est_cap = selected_rows
        .saturating_mul(cols.len().max(1))
        .saturating_mul(12)
        .saturating_add(vars.len() * 12);
    let mut out = String::with_capacity(est_cap.min(64 * 1024 * 1024));
    if names {
        for (idx, v) in vars.iter().enumerate() {
            if idx > 0 {
                out.push_str(&delimiter);
            }
            out.push_str(v);
        }
        out.push('\n');
    }
    let write_quoted = |out: &mut String, text: &str| {
        if quote {
            out.push('"');
            out.push_str(text);
            out.push('"');
        } else {
            out.push_str(text);
        }
    };
    let label = |col: &OutsheetCol<'_>, key: i32| {
        ds.value_label_entry_bytes(col.value_label_name?, key)
            .map(crate::byte_text::bytes_to_text)
    };
    for (row, &on) in mask.iter().enumerate() {
        if !on {
            continue;
        }
        for (j, col) in cols.iter().enumerate() {
            if j > 0 {
                out.push_str(&delimiter);
            }
            match col.data {
                ColumnData::Str(col) => {
                    let s = crate::byte_text::bytes_to_text(col.bytes_at(row));
                    write_quoted(&mut out, &s);
                }
                ColumnData::StrL(values) => match &values[row] {
                    StrLValue::Text(s) => write_quoted(&mut out, s),
                    StrLValue::Binary(b) => {
                        let s = crate::byte_text::bytes_to_text(&b[before_nul(b)]);
                        write_quoted(&mut out, &s);
                    }
                },
                _ => match col.data.get_num(row).expect("valid numeric row") {
                    StataNum::Missing(StataMissing::Dot) => {}
                    missing @ StataNum::Missing(ext) => {
                        let key = crate::commands::vars_egen::label_key(missing);
                        match key.and_then(|key| label(col, key)) {
                            Some(text) => write_quoted(&mut out, &text),
                            None => out.push_str(ext.as_str()),
                        }
                    }
                    StataNum::Finite(x) => {
                        let whole = x.fract() == 0.0 && x.abs() < 2_147_483_648.0;
                        if let Some(text) = whole.then(|| label(col, x as i32)).flatten() {
                            write_quoted(&mut out, &text);
                        } else if let Some(ref parsed) = col.parsed_fmt {
                            if !crate::runtime::expr_ext::write_display_trimmed(&mut out, parsed, x)
                            {
                                let fallback = crate::session::format_stata_number(x);
                                out.push_str(fallback.trim());
                            }
                        } else {
                            let fallback = crate::session::format_stata_number(x);
                            out.push_str(fallback.trim());
                        }
                    }
                },
            }
        }
        out.push('\n');
    }
    let raw_out = crate::byte_text::text_to_bytes(&out);
    crate::commands::io::write_session_bytes_atomically(session, &path, &raw_out, replace)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// tabulate ..., summarize()
// ---------------------------------------------------------------------------------------------

/// Whether a `tabulate` option list requests `summarize(varname)`.
#[must_use]
pub fn tabulate_requests_summarize(opts_raw: &str) -> bool {
    parse_options(opts_raw).is_ok_and(|opts| {
        let mut opts = opts.iter();
        opts.any(|o| opt_matches(&o.raw_name, "summarize", 1) && has_argument(o))
    })
}

fn has_argument(opt: &ParsedOption) -> bool {
    opt.arg.as_ref().is_some_and(|arg| !arg.is_empty())
}

/// The numbers of a cell: the heading of each in a table of one variable, and its name in the
/// title of a table of two.
const CELL_STATS: [(&str, &str); 4] = [
    ("Mean", "Means"),
    ("Std. dev.", "Standard Deviations"),
    ("Freq.", "Frequencies"),
    ("Obs", "Number of observations"),
];

/// The options beside `summarize()`, with their shortest forms. Each may have `no` before it. The
/// first four are the numbers of [`CELL_STATS`].
const SUMMARIZE_OPTIONS: [(&str, usize); 7] = [
    ("means", 2),
    ("standard", 2),
    ("freq", 1),
    ("obs", 1),
    ("label", 1),
    ("missing", 2),
    ("wrap", 1),
];

/// More categories than these are `r(134)`.
const MOST_CATEGORIES: usize = 375;

/// The observations of a cell.
#[derive(Clone, Default)]
struct CellSums {
    rows: f64,
    weight: f64,
    mean: f64,
    squares: f64,
}

/// Fill the last column, unless it is the only one, and then the last row.
fn add_totals(cells: &mut [Vec<CellSums>], add: impl Fn(&mut CellSums, &CellSums)) {
    let Some((totals, rows)) = cells.split_last_mut() else {
        return;
    };
    for row in rows {
        if let Some((total, parts @ [_, ..])) = row.split_last_mut() {
            parts.iter().for_each(|cell| add(total, cell));
        }
        for (total, cell) in totals.iter_mut().zip(row) {
            add(total, cell);
        }
    }
}

/// `format` in `width` columns. Stata 19.5 shows numbers this way in a table of `summarize` or
/// `tabulate, summarize()`: `%20.0g` becomes `%9.0g`, `%12.2f` and `%12,2f` become `%9.2f`, a
/// format like `%9.2e` is not used, and a date format stays.
pub(crate) fn table_format(format: &str, width: usize) -> DisplayFormat {
    let general = |decimals| format!("%{width}.{decimals}g");
    let plain = || parse_display_format(&general(0)).expect("a valid format");
    match parse_display_format(format) {
        Some(DisplayFormat::Numeric {
            kind: kind @ (NumericKind::General | NumericKind::Fixed),
            decimals,
            comma,
            ..
        }) => DisplayFormat::Numeric {
            kind,
            width,
            decimals,
            comma,
            euro_comma: false,
            left: false,
            zero_pad: false,
        },
        Some(time @ DisplayFormat::Time { .. }) => time,
        _ => plain(),
    }
}

fn table_number(value: f64, format: &DisplayFormat) -> String {
    let text = format_parsed(StataNum::from_f64(value), format).unwrap_or_default();
    text.trim().to_owned()
}

/// The categories of a variable of the table.
struct TableAxis {
    title: String,
    /// The category of each observation.
    codes: Vec<u32>,
    texts: Vec<String>,
    /// The width of a string variable.
    width: usize,
}

impl TableAxis {
    fn new(
        session: &StataSession,
        name: &str,
        used: &[bool],
        labels: bool,
    ) -> Result<Self, SessionError> {
        let ds = session.dataset();
        let column = ds.variable_index(name).expect("resolved");
        let var = &ds.variables()[column];
        let levels = ds.column_levels(column, used, session.processors());
        if levels.first_rows.len() > MOST_CATEGORIES {
            return Err(SessionError::runtime(134, "too many values"));
        }
        let format = table_format(&var.display_format, 9);
        let text = |&row: &usize| match var.data().get(row) {
            Some(StataValue::Numeric(number)) => {
                let label = lookup_value_label(ds, var, number).filter(|_| labels);
                match (label, number) {
                    (Some(label), _) => display_text(label).chars().take(9).collect(),
                    (None, StataNum::Finite(value)) => table_number(value, &format),
                    (None, StataNum::Missing(tag)) => tag.as_str().to_owned(),
                }
            }
            Some(text) => {
                let bytes = text.as_bytes_if_string().unwrap_or_default();
                display_text(&String::from_utf8_lossy(bytes)).into_owned()
            }
            None => String::new(),
        };
        let texts: Vec<String> = levels.first_rows.iter().map(text).collect();
        let width = match var.storage_type() {
            StataStorageType::Str(width) => usize::from(width),
            StataStorageType::StrL => texts.iter().map(String::len).max().unwrap_or(0),
            _ => 0,
        };
        Ok(Self {
            title: title(var),
            codes: levels.codes,
            texts,
            width,
        })
    }

    /// The text of a category in `width` columns.
    fn text(&self, category: usize, width: usize) -> String {
        let text = self.texts.get(category).map_or("Total", String::as_str);
        if self.width == 0 || text.chars().count() <= width {
            return text.to_owned();
        }
        let start: String = text.chars().take(width - 2).collect();
        start + ".."
    }
}

/// `tabulate var1 [var2] [if] [in] [weight], summarize(var3) [[no]means [no]standard [no]freq
/// [no]obs nolabel wrap missing]`: the mean, standard deviation and frequency of `var3` in each
/// category. Only a table. An `if` may read `r()`; afterwards, also after an error, the scalars
/// and macros of `r()` are gone. The rules are black-box StataNow/SE 19.5.
pub fn exec_tabulate_summarize(
    session: &mut StataSession,
    main: &str,
    opts_raw: &str,
) -> Result<(), SessionError> {
    let done = summary_table(session, main, opts_raw);
    let r = session.r_returns_mut();
    r.scalars.clear();
    r.scalar_order.clear();
    r.macros.clear();
    done
}

fn summary_table(
    session: &mut StataSession,
    main: &str,
    opts_raw: &str,
) -> Result<(), SessionError> {
    let mut summarized = None;
    let mut given = [None; SUMMARIZE_OPTIONS.len()];
    for opt in parse_options(opts_raw)? {
        let name = opt.raw_name.as_str();
        if summarized.is_none() && has_argument(&opt) && opt_matches(name, "summarize", 1) {
            summarized = opt.arg;
            continue;
        }
        let (word, on) = name.strip_prefix("no").map_or((name, true), |w| (w, false));
        let known = |(full, least): &(&str, usize)| opt_matches(word, full, *least);
        match SUMMARIZE_OPTIONS.iter().position(known) {
            Some(at) if opt.arg.is_none() && given[at].is_none() => given[at] = Some(on),
            _ => return Err(SessionError::option_not_allowed(name)),
        }
    }
    let summarized = summarized.unwrap_or_default();
    let (body, weight) = extract_weight_clause_with_default(main, WeightKind::Analytic)?;
    if weight.as_ref().map(|w| w.kind) == Some(WeightKind::Probability) {
        return Err(SessionError::runtime(101, "pweights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = resolve_varlist_as_listed(session.dataset(), &varlist_raw, false)?;
    let (rc, message) = match vars.len() {
        0 => (100, "varlist required"),
        1 | 2 => (0, ""),
        _ => (103, "too many variables specified"),
    };
    if rc != 0 {
        return Err(SessionError::runtime(rc, message));
    }
    if !summarized.chars().all(|c| c.is_alphanumeric() || c == '_') {
        return Err(SessionError::syntax(format!("{summarized} invalid name")));
    }
    if summarized == "_all" {
        return Err(SessionError::runtime(111, "variable _all not found"));
    }
    let target = resolve_varlist(session.dataset(), &summarized, false)?;

    // The rows of the table and the weight of each. A weight counts only where the row does.
    let mut used = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let summarized = ds.variable(&target[0]).expect("resolved");
    if summarized.storage_type().is_string() {
        used.fill(false);
    }
    summarized.data().unselect_missing(&mut used);
    if given[5] != Some(true) {
        for name in &vars {
            let var = ds.variable(name).expect("resolved");
            var.data().unselect_missing(&mut used);
        }
    }
    let counts = weight
        .as_ref()
        .is_some_and(|w| w.kind != WeightKind::Analytic);
    let mut weights = vec![1.0; used.len()];
    if let Some(spec) = &weight {
        let ast = crate::runtime::expr::parse_expr(&spec.expr)?;
        let number = |row| {
            crate::runtime::expr::eval_expr(&ast, session, Some(row)).and_then(|v| v.as_num())
        };
        // `[fw=text]` is an error also when no row counts.
        if !used.is_empty() {
            number(0)?;
        }
        for row in (0..used.len()).filter(|&row| used[row]) {
            weights[row] = number(row)?.finite().unwrap_or(0.0);
            if counts && weights[row] > 0.0 && weights[row].fract() != 0.0 {
                return Err(SessionError::runtime(
                    401,
                    "may not use noninteger frequency weights",
                ));
            }
        }
        for (on, weight) in used.iter_mut().zip(&weights) {
            *on &= *weight > 0.0;
        }
    }
    let axis = |name: &String| TableAxis::new(session, name, &used, given[4] != Some(false));
    let rows = axis(&vars[0])?;
    let across = vars.get(1).map(axis).transpose()?;

    // The last row of `cells` and, with two variables, the last column are the totals.
    let columns = across.as_ref().map_or(1, |a| a.texts.len() + 1);
    let mut cells = vec![vec![CellSums::default(); columns]; rows.texts.len() + 1];
    let each = || {
        (0..used.len()).filter(|&r| used[r]).filter_map(|r| {
            let x = summarized.data().get_num(r).and_then(StataNum::finite)?;
            let column = across.as_ref().map_or(0, |a| a.codes[r] as usize);
            Some((rows.codes[r] as usize, column, weights[r], x))
        })
    };
    for (row, column, weight, x) in each() {
        let cell = &mut cells[row][column];
        cell.rows += 1.0;
        cell.weight += weight;
        cell.mean += weight * x;
    }
    add_totals(&mut cells, |total, cell| {
        total.rows += cell.rows;
        total.weight += cell.weight;
        total.mean += cell.mean;
    });
    for cell in cells.iter_mut().flatten().filter(|cell| cell.rows > 0.0) {
        cell.mean /= cell.weight;
    }
    for (row, column, weight, x) in each() {
        let cell = &mut cells[row][column];
        cell.squares += weight * (x - cell.mean).powi(2);
    }
    add_totals(&mut cells, |total, cell| {
        // An empty cell may be infinitely far from the mean.
        if cell.rows > 0.0 {
            total.squares += cell.squares + cell.weight * (cell.mean - total.mean).powi(2);
        }
    });

    let chosen = given[..3].contains(&Some(true));
    let mut shown: Vec<usize> = (0..CELL_STATS.len())
        .filter(|&stat| given[stat].unwrap_or(if stat == 3 { weight.is_some() } else { !chosen }))
        .collect();
    if shown == [3] && given[3].is_none() {
        shown.clear();
    }
    let numbers = table_format(&summarized.display_format, 10);
    let whole = table_format(
        if across.is_some() {
            "%10.0g"
        } else {
            "%10.0fc"
        },
        10,
    );
    let text = |cell: &CellSums, stat: usize| {
        let n = if counts { cell.weight } else { cell.rows };
        match stat {
            2 => table_number(cell.weight, &whole),
            3 => table_number(n, &whole),
            _ if cell.rows == 0.0 => ".".to_owned(),
            0 => table_number(cell.mean, &numbers),
            _ if n <= 1.0 => table_number(0.0, &numbers),
            _ => {
                let variance = cell.squares * (n / cell.weight) / (n - 1.0);
                table_number(variance.sqrt(), &numbers)
            }
        }
    };
    let name = title(summarized);
    let lines = if !used.contains(&true) {
        vec!["no observations".to_owned()]
    } else if shown.is_empty() {
        Vec::new()
    } else if let Some(across) = &across {
        let wrap = given[6] == Some(true);
        summary_table_twoway(&name, &rows, across, &cells, &shown, wrap, text)
    } else {
        summary_table_oneway(&name, &rows, &cells, &shown, text)
    };
    for line in lines {
        session.write_output_line(line.trim_end());
    }
    Ok(())
}

/// The heading of a table: `left` and `right`, each at the bottom.
fn table_heading(left: &[String], right: &[String], width: usize) -> Vec<String> {
    let height = left.len().max(right.len());
    let at = |lines: &[String], line: usize| {
        let line = (line + lines.len()).checked_sub(height);
        line.map_or(String::new(), |line| lines[line].clone())
    };
    (0..height)
        .map(|line| format!("{:>width$} |{}", at(left, line), at(right, line)))
        .collect()
}

fn summary_table_oneway(
    name: &str,
    rows: &TableAxis,
    cells: &[Vec<CellSums>],
    shown: &[usize],
    text: impl Fn(&CellSums, usize) -> String,
) -> Vec<String> {
    let left = rows.width.clamp(12, 34) - 1;
    let right = 12 * shown.len();
    let of = wrapped(&format!("Summary of {name}"), right - 1);
    let mut heading: Vec<String> = of.iter().map(|line| centered(line, right)).collect();
    heading.push(
        shown
            .iter()
            .map(|s| format!("{:>12}", CELL_STATS[*s].0))
            .collect(),
    );
    let mut lines = vec![String::new()];
    lines.extend(table_heading(&wrapped(&rows.title, left), &heading, left));
    let rule = format!("{}+{}", "-".repeat(left + 1), "-".repeat(right));
    for (row, cell) in cells.iter().enumerate() {
        if row == 0 || row == rows.texts.len() {
            lines.push(rule.clone());
        }
        let numbers = shown
            .iter()
            .map(|&stat| format!("{:>12}", text(&cell[0], stat)));
        let numbers: String = numbers.collect();
        lines.push(format!("{:>left$} |{numbers}", rows.text(row, left)));
    }
    lines
}

fn summary_table_twoway(
    name: &str,
    rows: &TableAxis,
    across: &TableAxis,
    cells: &[Vec<CellSums>],
    shown: &[usize],
    wrap: bool,
    text: impl Fn(&CellSums, usize) -> String,
) -> Vec<String> {
    let mut lines = vec![String::new()];
    let names: Vec<&str> = shown.iter().map(|&stat| CELL_STATS[stat].1).collect();
    let numbers = match names.split_last() {
        Some((last, before)) if !before.is_empty() => format!("{} and {last}", before.join(", ")),
        _ => names.concat(),
    };
    let whole = format!("{numbers} of {name}");
    if whole.chars().count() <= 74 {
        lines.push(centered(&whole, 74));
    } else {
        lines.push(centered(&numbers, 74));
        lines.push(centered(&format!("of {name}"), 74));
    }
    let left = rows.width.clamp(10, 40);
    let most = if wrap { 10 } else { (67 - left) / 11 };
    let columns: Vec<usize> = (0..across.texts.len()).collect();
    for part in columns.chunks(most) {
        let of = wrapped(&across.title, 10 * part.len() - 1);
        let mut heading: Vec<String> = of
            .iter()
            .map(|line| centered(line, 10 * part.len()))
            .collect();
        let texts = part.iter().map(|&c| format!("{:>10} ", across.text(c, 9)));
        heading.push(format!("{}|{:>10}", texts.collect::<String>(), "Total"));
        lines.push(String::new());
        lines.extend(table_heading(&wrapped(&rows.title, left), &heading, left));
        let (stub, dashes) = ("-".repeat(left + 1), "-".repeat(11 * part.len()));
        let rule = format!("{stub}+{dashes}+----------");
        lines.push(rule.clone());
        for (row, cell) in cells.iter().enumerate() {
            for (at, &stat) in shown.iter().enumerate() {
                let label = rows.text(row, left);
                let label = if at == 0 { label } else { String::new() };
                let numbers = part
                    .iter()
                    .map(|&c| format!("{:>10} ", text(&cell[c], stat)));
                let numbers: String = numbers.collect();
                let total = text(&cell[across.texts.len()], stat);
                lines.push(format!("{label:>left$} |{numbers}|{total:>10}"));
            }
            let last = row + 1 == rows.texts.len();
            if last || shown.len() > 1 && row < rows.texts.len() {
                lines.push(rule.clone());
            }
        }
    }
    lines
}

// ---------------------------------------------------------------------------------------------
// misstable summarize and patterns
// ---------------------------------------------------------------------------------------------

/// `misstable summarize|sum [varlist] [if] [in] [, all showzeros generate(stub[, exok])]` and
/// `misstable patterns`.
fn exec_misstable(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    let (sub_raw, tail) = match trimmed.find(|c: char| c.is_whitespace() || c == ',') {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };
    if sub_raw.is_empty() {
        return Err(SessionError::syntax(
            "misstable requires a subcommand (summarize)",
        ));
    }
    if opt_matches(sub_raw, "summarize", 3) {
        return exec_misstable_summarize(session, tail);
    }
    if opt_matches(sub_raw, "patterns", 3) {
        return exec_misstable_patterns(session, tail);
    }
    if matches!(sub_raw, "tree" | "nested" | "nest") {
        return Err(SessionError::not_implemented(format!(
            "misstable {sub_raw} is not implemented"
        )));
    }
    Err(SessionError::syntax(format!(
        "misstable: unknown subcommand `{sub_raw}`"
    )))
}

/// A variable with missing values, for `misstable patterns`.
struct Gaps<'a> {
    var: &'a crate::dataset::StataVariable,
    /// One bit for each observation of the sample, 1 for a missing value.
    rows: Vec<u64>,
    count: u32,
}

/// The order of the variables in `misstable patterns`. Black-box Stata 19.5: those with the fewest
/// missing values first. Among equals the next one shares the most rows with the one before it, and
/// the first one shares the most with any other; then by name.
fn chained(mut left: Vec<Gaps<'_>>) -> Vec<Gaps<'_>> {
    left.sort_by(|a, b| (a.count, &a.var.name).cmp(&(b.count, &b.var.name)));
    let shared = |a: &Gaps<'_>, b: &Gaps<'_>| {
        let both = a.rows.iter().zip(&b.rows).map(|(a, b)| a & b);
        both.map(u64::count_ones).sum::<u32>()
    };
    let mut chain: Vec<Gaps<'_>> = Vec::with_capacity(left.len());
    while let Some(first) = left.first() {
        let equals = left.partition_point(|gaps| gaps.count == first.count);
        let mut best = (0, 0);
        for at in (0..equals).filter(|_| equals > 1) {
            let score = match chain.last() {
                Some(last) => shared(&left[at], last),
                None => {
                    let others = left[at + 1..equals].iter();
                    others.map(|b| shared(&left[at], b)).max().unwrap_or(0)
                }
            };
            if score > best.1 {
                best = (at, score);
            }
        }
        chain.push(left.remove(best.0));
    }
    chain
}

/// Whether an expression has `r(...)` in it, outside of quotes.
pub(crate) fn reads_results(mut text: &str) -> bool {
    while let Some(at) = text.find(['"', '(']) {
        let (before, rest) = text.split_at(at);
        if let Some(inside) = rest.strip_prefix('(') {
            let before = before.trim_end();
            let name = before
                .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                .next();
            if name == Some("r") {
                return true;
            }
            text = inside;
        } else {
            let start = if before.ends_with('`') { at - 1 } else { at };
            let quoted = &text[start..];
            text = &quoted[quoted_len(quoted).unwrap_or(quoted.len())..];
        }
    }
    false
}

/// `misstable patterns [varlist] [if] [in] [, asis frequency exok bypatterns replace clear]`.
/// Black-box Stata 19.5: the variables are the numeric ones with a missing value in the sample.
/// With `replace`, the data become one row for each pattern, with the complete one last (also if it
/// never occurs).
fn exec_misstable_patterns(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (main, weight) = extract_raw_weight_clause(main);
    if weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&main)?;
    if varlist_raw.contains(['.', '#']) {
        return Err(SessionError::runtime(101, "operators not allowed"));
    }
    let vars = resolve_varlist(session.dataset(), &varlist_raw, true)?;
    // Stata evaluates the condition a second time, after its own `r()` are there.
    if if_expr.as_deref().is_some_and(reads_results) {
        return Err(SessionError::not_implemented(
            "misstable patterns with r() in the condition",
        ));
    }
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let names = [
        ("asis", 4),
        ("frequency", 4),
        ("exok", 4),
        ("bypatterns", 5),
        ("replace", 7),
        ("clear", 5),
    ];
    let mut given = [None; 6];
    for opt in parse_options(opts_raw)? {
        let (name, on) = match opt.raw_name.strip_prefix("no") {
            Some(name) => (name, false),
            None => (&*opt.raw_name, true),
        };
        let is = |&(full, least): &(&str, usize)| opt_matches(name, full, least);
        match names.iter().position(is) {
            Some(at) if opt.arg.is_none() && given[at].is_none() => given[at] = Some(on),
            _ => {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed", opt.raw_name),
                ));
            }
        }
    }
    let [as_is, frequency, exok, by_patterns, replace, clear] = given.map(|on| on == Some(true));
    if clear && !replace {
        return Err(SessionError::syntax("option clear needs option replace"));
    }
    if replace && !clear && session.dataset().is_dirty() {
        return Err(SessionError::runtime(
            4,
            "no; dataset in memory has changed since last saved",
        ));
    }

    let data = session.dataset();
    let rows: Vec<usize> = sample.rows().collect();
    let columns = vars.iter().filter_map(|name| data.variable(name));
    let columns = columns.filter(|var| !var.storage_type().is_string());
    let columns = columns.map(|var| {
        let bits = var.data().missing_bits(&rows, exok);
        let count = bits.iter().map(|word: &u64| word.count_ones()).sum();
        Gaps {
            var,
            rows: bits,
            count,
        }
    });
    let mut columns: Vec<Gaps<'_>> = columns.filter(|gaps| gaps.count > 0).collect();
    if !as_is {
        columns = chained(columns);
    }
    let vars: Vec<String> = columns.iter().map(|gaps| gaps.var.name.clone()).collect();
    // One bit for each variable that is known in the row, the first one in the highest place.
    let width = vars.len().div_ceil(64);
    let mut keys = vec![u64::MAX; width * rows.len()];
    for (at, gaps) in columns.iter().enumerate() {
        for (row, key) in keys.chunks_exact_mut(width).enumerate() {
            key[at / 64] ^= (gaps.rows[row / 64] >> (row % 64) & 1) << (63 - at % 64);
        }
    }
    let mut counts = HashMap::<&[u64], usize, FxBuildHasher>::default();
    for key in keys.chunks_exact(width.max(1)) {
        *counts.entry(key).or_default() += 1;
    }
    let all = vec![u64::MAX; width];
    let complete = counts.remove(all.as_slice()).unwrap_or(0);
    let complete = if width == 0 { rows.len() } else { complete };
    let incomplete = rows.len() - complete;
    let mut patterns: Vec<(&[u64], usize)> = counts.into_iter().collect();
    let known = |key: &[u64]| key.iter().map(|word| word.count_ones()).sum::<u32>();
    if by_patterns {
        patterns.sort_by_key(|&(key, _)| (known(key), key));
    } else {
        patterns.sort_by_key(|&(key, count)| (count, std::cmp::Reverse(key)));
    }
    let count_of_patterns = patterns.len();
    patterns.push((&all, complete));
    let is_known = |key: &[u64], at: usize| key[at / 64] >> (63 - at % 64) & 1 == 1;

    let mut lines = Vec::new();
    if vars.is_empty() {
        lines.push("(no missing values)".to_string());
    } else {
        let digit = |number: usize| format!("{number:>3}");
        let rule = format!("  ------------+{}", "-".repeat(3 * vars.len() + 2));
        let title = if frequency { "Frequency" } else { "  Percent" };
        lines.push("          Missing-value patterns".to_string());
        lines.push("            (1 means complete)\n".to_string());
        lines.push("              |   Pattern".to_string());
        let numbers: String = (1..=vars.len()).map(digit).collect();
        lines.push(format!("  {title}   |{numbers}\n{rule}"));
        let share = |count: usize| {
            let percent = 100.0 * count as f64 / rows.len() as f64;
            match frequency {
                true => format!("{count:>9} "),
                false if count > 0 && percent < 1.0 => format!("{:>9} ", "<1"),
                false => format!("{percent:>9.0} "),
            }
        };
        for (number, (key, count)) in patterns.iter().rev().enumerate() {
            let cells: String = (0..vars.len())
                .map(|at| digit(usize::from(is_known(key, at))))
                .collect();
            let share = share(*count);
            let sign = if number == 0 && !frequency { "%" } else { " " };
            let share = format!("  {}{sign}  |{cells}", share.trim_end());
            lines.push(share);
            if number == 0 {
                lines.push("              |".to_string());
            }
        }
        let total = share(rows.len());
        let sign = if frequency { " " } else { "%" };
        lines.push(format!("{rule}\n  {}{sign}  |\n", total.trim_end()));
        let mut legend = "  Variables are".to_string();
        for (number, name) in vars.iter().enumerate() {
            let entry = format!("  ({}) {name}", number + 1);
            if legend.len() + entry.len() > session.linesize() {
                lines.push(std::mem::replace(&mut legend, " ".repeat(15)));
            }
            legend += &entry;
        }
        lines.push(legend);
    }

    let replaced = if replace && !vars.is_empty() {
        if vars.iter().any(|name| name == "_freq") {
            return Err(SessionError::runtime(110, "variable _freq already defined"));
        }
        let others = data.variables().iter().map(|var| var.name.clone());
        let others: Vec<String> = others.filter(|name| !vars.contains(name)).collect();
        let mut out = data.clone();
        out.remove_variables(&others)?;
        // The variables keep their labels, formats and characteristics.
        let mut out = out.select_rows(&vec![0; patterns.len()])?;
        for (at, name) in vars.iter().enumerate() {
            let cells = patterns.iter().map(|(key, _)| is_known(key, at));
            let cells = cells.map(|known| crate::dataset::PackedByte::finite(i8::from(known)));
            out.replace_variable_data(name, ColumnData::Byte(cells.collect()))?;
        }
        let counts: Vec<usize> = patterns.iter().map(|&(_, count)| count).collect();
        let mut freq = crate::dataset::StataVariable::new("_freq", counter(&counts));
        let wide = incomplete > 32_740;
        freq.display_format = if wide { "%12.0g" } else { "%8.0g" }.to_string();
        out.add_variable(freq)?;
        let mut order = vec!["_freq".to_string()];
        order.extend(vars.iter().cloned());
        out.reorder_variables(&order)?;
        out.set_active_sample(None)?;
        out.clear_stored_samples();
        out.set_source_path(None);
        out.set_file_date(None);
        out.mark_dirty();
        Some(out)
    } else {
        None
    };
    for line in lines {
        session.write_output_line(&line);
    }
    match replaced {
        Some(out) => session.set_dataset(out),
        None if replace => crate::commands::data::exec_drop(session, "_all")?,
        None => {}
    }
    let results = session.r_returns_mut();
    results.clear();
    for (name, value) in [
        ("N_complete", complete),
        ("N_incomplete", incomplete),
        ("K", count_of_patterns),
    ] {
        results.set_scalar(name, StataScalar::Float(value as f64));
    }
    if !vars.is_empty() {
        results.set_macro("vars", vars.join(" "));
    }
    Ok(())
}

fn exec_misstable_summarize(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut show_all = false;
    let mut show_zeros = false;
    let mut gen_stub: Option<(String, bool)> = None;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if lower == "all" {
            if opt.arg.is_some() {
                return Err(SessionError::syntax("all takes no argument"));
            }
            show_all = true;
        } else if opt_matches(&lower, "showzeros", 4) {
            if opt.arg.is_some() {
                return Err(SessionError::syntax("showzeros takes no argument"));
            }
            show_zeros = true;
        } else if opt_matches(&lower, "generate", 3) {
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("generate() requires a stub"))?;
            let (stub_part, sub_opts) = split_options(arg);
            let stub = stub_part.trim().to_string();
            if stub.is_empty() || stub.contains(char::is_whitespace) {
                return Err(SessionError::syntax(format!(
                    "generate(): invalid stub `{arg}`"
                )));
            }
            let mut exok = false;
            for tok in sub_opts.split_whitespace() {
                if tok.eq_ignore_ascii_case("exok") {
                    exok = true;
                } else {
                    return Err(SessionError::syntax(format!(
                        "generate(): invalid suboption `{tok}`"
                    )));
                }
            }
            gen_stub = Some((stub, exok));
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.name),
            ));
        }
    }

    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist_as_listed(session.dataset(), &varlist_raw, true)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();
    // `generate()` asks for each row of the data.
    let mask = match gen_stub {
        Some(_) => sample.to_mask(n_obs),
        None => Vec::new(),
    };
    let used = UsedRows::new(sample, n_obs);

    struct MissRow {
        name: String,
        n_eq_dot: usize,
        n_gt_dot: usize,
        n_lt_dot: usize,
        k_uniq: Option<usize>,
        min: Option<f64>,
        max: Option<f64>,
    }

    let mut displayed = Vec::new();
    let mut to_generate: Vec<(
        String,
        String,
        crate::dataset::PackedCol<crate::dataset::PackedByte>,
    )> = Vec::new();
    for name in &vars {
        let Some(var) = session.dataset().variable(name) else {
            continue;
        };
        if var.storage_type().is_string() {
            continue;
        }
        let (cells, used) = used.cells(var.data());
        if show_all || cells.any_missing(used) {
            let counts = cells.missing_counts(used);
            if let Some((stub, exok)) = &gen_stub {
                let new_name = format!("{stub}{name}");
                if session.dataset().variable(&new_name).is_some() {
                    return Err(SessionError::runtime(
                        110,
                        format!("variable {new_name} already defined"),
                    ));
                }
                let mut col = crate::dataset::PackedCol::with_capacity(n_obs);
                for (row, &on) in mask.iter().enumerate().take(n_obs) {
                    let v = if !on {
                        crate::dataset::PackedByte::MISSING_DOT
                    } else {
                        match var.data().get_num(row) {
                            Some(StataNum::Missing(StataMissing::Dot)) => {
                                crate::dataset::PackedByte::finite(1)
                            }
                            Some(StataNum::Missing(_)) => {
                                crate::dataset::PackedByte::finite(if *exok { 0 } else { 1 })
                            }
                            _ => crate::dataset::PackedByte::finite(0),
                        }
                    };
                    col.push(v);
                }
                let lbl = if *exok {
                    format!("({name}==.)")
                } else {
                    format!("({name}>=.)")
                };
                to_generate.push((new_name, lbl, col));
            }
            displayed.push(MissRow {
                name: name.clone(),
                n_eq_dot: counts.dot,
                n_gt_dot: counts.extended,
                n_lt_dot: counts.finite,
                k_uniq: cells.count_distinct_numbers(used, 500),
                min: (counts.finite > 0).then_some(counts.lowest),
                max: (counts.finite > 0).then_some(counts.highest),
            });
        }
    }

    for (new_name, lbl, col) in to_generate {
        let mut new_var = crate::dataset::StataVariable::new(new_name, ColumnData::Byte(col));
        new_var.set_label_bytes(Some(lbl.into_bytes()));
        session.dataset_mut().add_variable(new_var)?;
    }

    session.r_returns_mut().clear();
    if displayed.is_empty() {
        session.write_output_line("(no missing values)");
        let r = session.r_returns_mut();
        r.set_macro("vartype", "none");
        for k in ["N_eq_dot", "N_gt_dot", "N_lt_dot", "K_uniq", "min", "max"] {
            r.set_scalar(k, StataScalar::Missing(StataMissing::Dot));
        }
        return Ok(());
    }

    session
        .write_output_line("                                                               Obs<.");
    session.write_output_line(
        "                                                +------------------------------",
    );
    session.write_output_line("               |                                | Unique");
    session.write_output_line(
        "      Variable |     Obs=.     Obs>.     Obs<.  | values        Min         Max",
    );
    session.write_output_line(
        "  -------------+--------------------------------+------------------------------",
    );
    let fmt_cnt = |c: usize| -> String {
        if c == 0 && !show_zeros {
            format!("{:>9}", "")
        } else {
            format!("{c:>9}")
        }
    };
    for row in &displayed {
        let uniq_s = match row.k_uniq {
            Some(k) => format!("{k:>6}"),
            None => "  >500".to_string(),
        };
        let min_s = row
            .min
            .map(crate::session::format_stata_number)
            .unwrap_or_else(|| ".".to_string());
        let max_s = row
            .max
            .map(crate::session::format_stata_number)
            .unwrap_or_else(|| ".".to_string());
        session.write_output_line(&format!(
            "  {:>12} | {} {} {}  | {} {:>10} {:>11}",
            abbrev(&row.name, 12),
            fmt_cnt(row.n_eq_dot),
            fmt_cnt(row.n_gt_dot),
            fmt_cnt(row.n_lt_dot),
            uniq_s,
            min_s,
            max_s,
        ));
    }
    session.write_output_line(
        "  -----------------------------------------------------------------------------",
    );

    if let Some(last) = displayed.last() {
        let r = session.r_returns_mut();
        r.set_macro("vartype", "numeric");
        r.set_scalar("N_eq_dot", StataScalar::Float(last.n_eq_dot as f64));
        r.set_scalar("N_gt_dot", StataScalar::Float(last.n_gt_dot as f64));
        r.set_scalar("N_lt_dot", StataScalar::Float(last.n_lt_dot as f64));
        r.set_scalar(
            "K_uniq",
            match last.k_uniq {
                Some(k) => StataScalar::Float(k as f64),
                None => StataScalar::Missing(StataMissing::Dot),
            },
        );
        r.set_scalar(
            "min",
            match last.min {
                Some(v) => StataScalar::Float(v),
                None => StataScalar::Missing(StataMissing::Dot),
            },
        );
        r.set_scalar(
            "max",
            match last.max {
                Some(v) => StataScalar::Float(v),
                None => StataScalar::Missing(StataMissing::Dot),
            },
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// drawnorm
// ---------------------------------------------------------------------------------------------

/// The rows, columns and values of `spec`: the name of a matrix, or numbers written out with
/// blanks or commas between them and `\` between rows. No expressions (black-box Stata 19.5):
/// `e(V)` is a name, `e(V)*4` and `V'` are r(198), and so is `r(M)`, which `drawnorm` clears.
fn typed_matrix(
    session: &StataSession,
    option: &str,
    spec: &str,
) -> Result<(usize, usize, Vec<f64>), SessionError> {
    let missing = || SessionError::runtime(504, format!("{option}() has missing values"));
    let spec = spec.trim();
    let fitted = spec.strip_prefix("e(").and_then(|s| s.strip_suffix(')'));
    let fitted = fitted.and_then(|name| session.e_returns().get_matrix(name.trim()));
    if let Some(matrix) = fitted.or_else(|| session.matrix(spec)) {
        let value = |cell: &MatrixCell| match cell {
            MatrixCell::Finite(v) => Ok(*v),
            MatrixCell::Missing(_) => Err(missing()),
        };
        let values: Result<_, _> = matrix.values.iter().map(value).collect();
        return Ok((matrix.rows, matrix.cols, values?));
    }
    let invalid = || SessionError::runtime(198, format!("{option}({spec}) invalid"));
    let mut rows = Vec::new();
    for row in spec.split('\\') {
        let words = row.split(|c: char| c.is_whitespace() || c == ',');
        let number = |word: &str| match word.as_bytes() {
            [b'.'] | [b'.', b'a'..=b'z'] => Ok(f64::NAN),
            _ => (word.parse().ok().filter(|v: &f64| v.is_finite())).ok_or_else(invalid),
        };
        let values = words.filter(|word| !word.is_empty()).map(number);
        rows.push(values.collect::<Result<Vec<_>, _>>()?);
    }
    let cols = rows[0].len();
    if cols == 0 || rows.iter().any(|row| row.len() != cols) {
        return Err(invalid());
    }
    let values = rows.concat();
    if values.iter().any(|v| v.is_nan()) {
        return Err(missing());
    }
    Ok((rows.len(), cols, values))
}

/// The vector of `k` values in `means()` or `sds()`; `default` for all without the option.
fn drawnorm_vector(
    session: &StataSession,
    option: &str,
    spec: &str,
    k: usize,
    default: f64,
) -> Result<Vec<f64>, SessionError> {
    if spec.is_empty() {
        return Ok(vec![default; k]);
    }
    let (rows, cols, values) = typed_matrix(session, option, spec)?;
    if rows.min(cols) != 1 || values.len() != k {
        let message = format!("{option}() must be a vector of {k} values");
        return Err(SessionError::runtime(503, message));
    }
    Ok(values)
}

/// The matrix in `corr()` or `cov()` in full, and its size.
fn drawnorm_matrix(
    session: &StataSession,
    option: &str,
    spec: &str,
    storage: &str,
    k: usize,
) -> Result<(Vec<f64>, usize), SessionError> {
    let (rows, cols, values) = typed_matrix(session, option, spec)?;
    let refuse = |rc, what: &str| Err(SessionError::runtime(rc, format!("{option}() {what}")));
    let (full, n) = if storage == "full" {
        if rows != cols {
            return refuse(198, "is not square");
        }
        (values, rows)
    } else {
        if rows.min(cols) != 1 {
            return refuse(198, "is not a vector");
        }
        if values.len() != k * (k + 1) / 2 {
            return refuse(503, "has the wrong length");
        }
        // The place of a pair in the rows of the lower or the upper triangle.
        let place = |low: usize, high: usize| match storage {
            "lower" => high * (high + 1) / 2 + low,
            _ => low * (2 * k - low - 1) / 2 + high,
        };
        let cell = |at: usize| values[place((at / k).min(at % k), (at / k).max(at % k))];
        ((0..k * k).map(cell).collect(), k)
    };
    if n > k {
        let what = "drawnorm with a matrix of more rows than there are variables";
        return Err(SessionError::not_implemented(what));
    }
    let off_range = |at: usize| match (option, at.is_multiple_of(n + 1)) {
        ("corr", true) => full[at] != 1.0,
        ("corr", false) => full[at].abs() > 1.0,
        (_, diagonal) => diagonal && full[at] < 0.0,
    };
    if option == "corr" && n < k || (0..n * n).any(off_range) {
        return refuse(198, "has a value out of range");
    }
    Ok((full, n))
}

/// `drawnorm newvarlist [, n(#) means() sds() corr() cov() cstorage() double clear seed() tol()
/// forcepsd]`: draws from a normal distribution (all rules are black-box Stata 19.5).
fn exec_drawnorm(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use crate::estimation::timeseries::read_call;
    let refuse = |rc, message: &str| Err(SessionError::runtime(rc, message));
    let options = "n(string) Means(string) SDs(string) corr(string) cov(string) \
        CStorage(string) Double clear seed(string) tol(string) forcepsd";
    let (list, typed) = split_options(rest);
    if list.trim().is_empty() && !typed.trim().is_empty() {
        return refuse(101, "newvarlist required");
    }
    let call = read_call(session, &format!("[, {options}]"), &format!(", {typed}"))?;
    let value = |name: &str| call.get(name).map_or("", |text| text.trim());
    let old_n = session.dataset().n_obs();
    let results = session.r_returns_mut();
    results.clear();
    results.set_scalar("N", StataScalar::Float(old_n as f64));
    let n = match (value("n"), value("n").parse()) {
        ("", _) => old_n as i64,
        (_, Ok(n)) => n,
        _ => return refuse(7, "n() must be an integer"),
    };
    if n <= 0 {
        return refuse(2000, "no observations");
    }
    let n = n as usize;
    if !call.contains_key("clear") && n != old_n && session.dataset().is_dirty() {
        return refuse(4, "no; dataset in memory has changed since last saved");
    }
    session.check_rng()?;
    if call.contains_key("clear") || n != old_n {
        crate::commands::data::exec_drop(session, "_all")?;
        let data = session.dataset_mut();
        data.replace_characteristics_raw(std::collections::BTreeMap::new());
        data.set_obs(n)?;
        data.mark_clean();
    }
    let list = read_call(session, "newvarlist", list)?;
    let names = list.get("varlist").map_or("", String::as_str);
    let names: Vec<&str> = names.split_whitespace().collect();
    let k = names.len();
    if k == 0 {
        return refuse(198, "a storage type without a name");
    }
    // Refuse what does not fit in memory before the draws and the variables take their room.
    let limit = if cfg!(target_arch = "wasm32") {
        128
    } else {
        512
    } * 1024
        * 1024;
    if n.max(k)
        .checked_mul(k)
        .is_none_or(|cells| cells > limit / 16)
    {
        return refuse(901, "drawnorm: the new variables exceed the memory limit");
    }
    if !value("seed").is_empty() {
        let seed = format!("seed {}", value("seed"));
        crate::runtime::ado_support::exec_set(session, &seed)?;
    }

    let (corr, cov) = (value("corr"), value("cov"));
    if !corr.is_empty() && !cov.is_empty() {
        return refuse(198, "corr() and cov() may not be combined");
    }
    // The factor of the matrix, by rows, and the number of its eigenvalues by sign.
    let mut factor = None;
    if !corr.is_empty() || !cov.is_empty() {
        let typed = value("cstorage");
        let mut storages = ["full", "lower", "upper"].into_iter();
        let Some(storage) = storages.find(|storage| storage.starts_with(typed)) else {
            return refuse(198, "cstorage() invalid");
        };
        let (option, spec) = if cov.is_empty() {
            ("corr", corr)
        } else {
            ("cov", cov)
        };
        let (matrix, size) = drawnorm_matrix(session, option, spec, storage, k)?;
        session.r_returns_mut().clear();
        let tolerance = format!(", tol({})", value("tol"));
        let tolerance = read_call(session, "[, tol(numlist >0 max=1)]", &tolerance)?;
        let tolerance = tolerance
            .get("tol")
            .and_then(|text| text.trim().parse().ok());
        if (0..size * size).any(|at| matrix[at] != matrix[at % size * size + at / size]) {
            return refuse(505, "matrix not symmetric");
        }
        let (values, vectors) = crate::estimation::postest::sorted_eigen(&matrix, size);
        let largest = values.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let zero = largest * tolerance.unwrap_or(1e-8);
        let mut counts = [("npos", 0), ("npzero", 0), ("nnzero", 0), ("nneg", 0)];
        for v in &values {
            let sign = usize::from(*v <= zero) + usize::from(*v < 0.0) + usize::from(*v < -zero);
            counts[sign].1 += 1;
        }
        if counts[3].1 > 0 && !call.contains_key("forcepsd") {
            return refuse(506, "matrix not positive semidefinite");
        }
        if size < k {
            return refuse(503, "matrix has too few rows and columns");
        }
        let cholesky = Some(&matrix).filter(|_| counts[0].1 == k);
        let cholesky = cholesky.and_then(|m| crate::estimation::ivregress::cholesky(m, k));
        let root = |(at, x): (usize, &f64)| x * values[at % k].max(0.0).sqrt();
        let root = || vectors.iter().enumerate().map(root).collect::<Vec<_>>();
        factor = Some((cholesky.unwrap_or_else(root), counts));
    }
    if !cov.is_empty() && !value("sds").is_empty() {
        return refuse(198, "cov() and sds() may not be combined");
    }
    let means = drawnorm_vector(session, "means", value("means"), k, 0.0)?;
    let sds = drawnorm_vector(session, "sds", value("sds"), k, 1.0)?;
    if sds.iter().any(|sd| *sd < 0.0) {
        return refuse(198, "sds() has a negative value");
    }

    // Stata keeps the draws in variables of the new type and their sums in variables of the
    // default type, so each step rounds.
    let round = |v: f64, double: bool| if double { v } else { f64::from(v as f32) };
    let default_double = session.default_numeric_type() == crate::dataset::StataStorageType::Double;
    let double = call.contains_key("double") || default_double;
    let draws = (0..n * k).map(|_| round(session.rng_normal(), double));
    let draws: Vec<f64> = draws.collect();
    for (i, name) in names.into_iter().enumerate() {
        let sum = |row: usize| match &factor {
            None => draws[i * n + row],
            Some((x, _)) => (0..k).fold(0.0, |sum, j| sum + x[i * k + j] * draws[j * n + row]),
        };
        let value = |row: usize| round(sum(row), default_double) * sds[i] + means[i];
        let values = (0..n).map(|row| StataNum::from_f64(value(row)));
        let column = if double {
            ColumnData::Double(values.map(|v| v.to_packed_double()).collect())
        } else {
            ColumnData::Float(values.map(|v| v.to_packed_float()).collect())
        };
        let variable = crate::dataset::StataVariable::new(name, column);
        session.dataset_mut().add_variable(variable)?;
    }
    for (name, count) in factor.iter().flat_map(|(_, counts)| *counts) {
        let count = StataScalar::Float(count as f64);
        session.r_returns_mut().set_scalar(name, count);
    }
    Ok(())
}

// =============================================================================================
// Stata [PSS-2] `power` (twomeans, onemean, oneproportion, twoproportions)
// =============================================================================================

fn ln_gamma_lanczos(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn reg_inc_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_b = ln_gamma_lanczos(a) + ln_gamma_lanczos(b) - ln_gamma_lanczos(a + b);
    let bt = (a * x.ln() + b * (1.0 - x).ln() - ln_b).exp();
    let cf = |aa: f64, bb: f64, xx: f64| -> f64 {
        let mut c = 1.0_f64;
        let mut d = (1.0 - (aa + bb) * xx / (aa + 1.0)).recip();
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        let mut h = d;
        for m in 1..=200 {
            let mf = m as f64;
            let num1 = mf * (bb - mf) * xx / ((aa + 2.0 * mf - 1.0) * (aa + 2.0 * mf));
            d = 1.0 + num1 * d;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = 1.0 + num1 / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = d.recip();
            h *= d * c;
            let num2 = -(aa + mf) * (aa + bb + mf) * xx / ((aa + 2.0 * mf) * (aa + 2.0 * mf + 1.0));
            d = 1.0 + num2 * d;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = 1.0 + num2 / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = d.recip();
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-13 {
                break;
            }
        }
        h
    };
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * cf(a, b, x) / a
    } else {
        1.0 - bt * cf(b, a, 1.0 - x) / b
    }
}

fn std_normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + libm_erf(z / std::f64::consts::SQRT_2))
}

fn libm_erf(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 / Cody rational approximation accurate to ~1.5e-7;
    // refine with Halley/Newton against normal density or use standard erf series/continued fraction
    // for 1e-13 precision.
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax < 3.5 {
        // Taylor series: erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{k=0}^inf (2^k x^(2k+1)) / (1*3*...*(2k+1))
        let mut term = ax;
        let mut sum = term;
        for k in 1..120 {
            term *= 2.0 * ax * ax / (2 * k + 1) as f64;
            sum += term;
            if term.abs() <= 1e-15 * sum.abs() {
                break;
            }
        }
        sign * (2.0 / std::f64::consts::PI.sqrt()) * (-ax * ax).exp() * sum
    } else {
        // Continued fraction for erfc(x)
        let mut b = ax * ax + 0.5;
        let mut c = 1e30_f64;
        let mut d = b.recip();
        let mut h = d;
        for i in 1..100 {
            let an = -(i as f64) * (i as f64 - 0.5);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = d.recip();
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        let erfc = (-ax * ax).exp() * ax * h / std::f64::consts::PI.sqrt();
        sign * (1.0 - erfc)
    }
}

fn inv_std_normal(p: f64) -> f64 {
    // Acklam rational approximation refined with 2 Halley steps -> machine epsilon.
    let mut z = if p <= 0.0 {
        f64::NEG_INFINITY
    } else if p >= 1.0 {
        f64::INFINITY
    } else {
        // Initial guess via bisection on [-10, 10]
        let (mut lo, mut hi) = (-10.0_f64, 10.0_f64);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if std_normal_cdf(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    if z.is_finite() {
        for _ in 0..4 {
            let err = std_normal_cdf(z) - p;
            let pdf = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
            if pdf > 1e-300 {
                z -= err / pdf;
            }
        }
    }
    z
}

fn central_t_cdf(t: f64, df: f64) -> f64 {
    let x = df / (df + t * t);
    let ib = reg_inc_beta(0.5 * df, 0.5, x);
    if t >= 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib }
}

/// Infinite where no number is large enough, as with nearly no degrees of freedom.
fn inv_central_t(p: f64, df: f64) -> f64 {
    if (p - 0.5).abs() <= 1e-15 {
        return 0.0;
    }
    if p < 0.5 {
        return -inv_central_t(1.0 - p, df);
    }
    let mut hi = inv_std_normal(p).max(1.0);
    while central_t_cdf(hi, df) < p {
        if hi >= 1e9 {
            return f64::INFINITY;
        }
        hi *= 2.0;
    }
    halve(0.0, hi, 80, |t| central_t_cdf(t, df) < p)
}

/// `P(T_{df, ncp} <= t)`, and that of a normal distribution where the degrees of freedom have (nearly) no end.
fn noncentral_t_cdf(t: f64, df: f64, ncp: f64) -> f64 {
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    if !df.is_finite() || df > 1e7 {
        return std_normal_cdf(t - ncp);
    }
    crate::estimation::postest::noncentral_t_cdf(df, ncp, t)
}

/// The test of one or two means at one sample size. Its critical value is worked out once.
struct MeanTest {
    df: f64,
    onesided: bool,
    known_sd: bool,
    critical: f64,
}

impl MeanTest {
    fn new(df: f64, alpha: f64, onesided: bool, known_sd: bool) -> Self {
        let p = 1.0 - if onesided { alpha } else { 0.5 * alpha };
        let critical = if known_sd {
            inv_std_normal(p)
        } else {
            inv_central_t(p, df)
        };
        Self {
            df,
            onesided,
            known_sd,
            critical,
        }
    }

    fn power(&self, ncp: f64) -> f64 {
        let at = self.critical;
        match (self.known_sd, self.onesided) {
            (true, true) => 1.0 - std_normal_cdf(at - ncp.abs()),
            (true, false) => (1.0 - std_normal_cdf(at - ncp)) + std_normal_cdf(-at - ncp),
            (false, true) => 1.0 - noncentral_t_cdf(at, self.df, ncp.abs()),
            (false, false) => {
                (1.0 - noncentral_t_cdf(at, self.df, ncp)) + noncentral_t_cdf(-at, self.df, ncp)
            }
        }
    }
}

fn t_test_power(df: f64, ncp: f64, alpha: f64, onesided: bool, known_sd: bool) -> f64 {
    MeanTest::new(df, alpha, onesided, known_sd).power(ncp)
}

/// The point between `lo` and `hi` at which `is_below` changes from true to false, after at most `steps` halvings.
/// Ends as soon as no number lies between the two: further halvings would change nothing.
fn halve(mut lo: f64, mut hi: f64, steps: usize, is_below: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..steps {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            return mid;
        }
        if is_below(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn solve_ncp_for_power(
    df: f64,
    target_power: f64,
    alpha: f64,
    onesided: bool,
    known_sd: bool,
) -> f64 {
    let mut hi = (inv_std_normal(1.0 - if onesided { alpha } else { 0.5 * alpha })
        + inv_std_normal(target_power))
    .abs()
    .max(1.0)
        * 1.5;
    let test = MeanTest::new(df, alpha, onesided, known_sd);
    while test.power(hi) < target_power && hi < 1e6 {
        hi *= 2.0;
    }
    halve(0.0, hi, 80, |ncp| test.power(ncp) < target_power)
}

/// Exact binomial PMF `P(X = k)` for `X ~ Binomial(n, p)` using log-gamma.
fn binom_pmf(k: usize, n: usize, p: f64) -> f64 {
    let kf = k as f64;
    let nf = n as f64;
    let log_p =
        ln_gamma_lanczos(nf + 1.0) - ln_gamma_lanczos(kf + 1.0) - ln_gamma_lanczos(nf - kf + 1.0)
            + if k > 0 { kf * p.ln() } else { 0.0 }
            + if k < n {
                (nf - kf) * (1.0 - p).ln()
            } else {
                0.0
            };
    log_p.exp()
}

/// Exact binomial test power for `power oneproportion p0 pa, test(binomial) n(N)`.
fn oneprop_exact_binomial_power(p0: f64, pa: f64, n: usize, alpha: f64, onesided: bool) -> f64 {
    let p0s: Vec<f64> = (0..=n).map(|k| binom_pmf(k, n, p0)).collect();
    let pas: Vec<f64> = (0..=n).map(|k| binom_pmf(k, n, pa)).collect();
    if onesided {
        let mut s = 0.0;
        let mut pwr = 0.0;
        if pa > p0 {
            for k in (0..=n).rev() {
                if s + p0s[k] <= alpha + 1e-12 {
                    s += p0s[k];
                    pwr += pas[k];
                } else {
                    break;
                }
            }
        } else {
            for k in 0..=n {
                if s + p0s[k] <= alpha + 1e-12 {
                    s += p0s[k];
                    pwr += pas[k];
                } else {
                    break;
                }
            }
        }
        pwr.clamp(0.0, 1.0)
    } else {
        let half = 0.5 * alpha + 1e-12;
        let mut s = 0.0;
        let mut pwr = 0.0;
        for k in 0..=n {
            if s + p0s[k] <= half {
                s += p0s[k];
                pwr += pas[k];
            } else {
                break;
            }
        }
        let mut s_hi = 0.0;
        for k in (0..=n).rev() {
            if s_hi + p0s[k] <= half {
                s_hi += p0s[k];
                pwr += pas[k];
            } else {
                break;
            }
        }
        pwr.clamp(0.0, 1.0)
    }
}

/// Observed significance level of the same binomial rejection region as
/// [`oneprop_exact_binomial_power`].
fn oneprop_exact_binomial_alpha_a(p0: f64, pa: f64, n: usize, alpha: f64, onesided: bool) -> f64 {
    let p0s: Vec<f64> = (0..=n).map(|k| binom_pmf(k, n, p0)).collect();
    if onesided {
        let mut s = 0.0;
        if pa > p0 {
            for &p in p0s.iter().rev() {
                if s + p <= alpha + 1e-12 {
                    s += p;
                } else {
                    break;
                }
            }
        } else {
            for &p in &p0s {
                if s + p <= alpha + 1e-12 {
                    s += p;
                } else {
                    break;
                }
            }
        }
        s.clamp(0.0, 1.0)
    } else {
        let half = 0.5 * alpha + 1e-12;
        let mut s = 0.0;
        for &p in &p0s {
            if s + p <= half {
                s += p;
            } else {
                break;
            }
        }
        let mut s_hi = 0.0;
        for &p in p0s.iter().rev() {
            if s_hi + p <= half {
                s_hi += p;
            } else {
                break;
            }
        }
        (s + s_hi).clamp(0.0, 1.0)
    }
}

/// Exact Fisher's test power and actual alpha for `power twoproportions p1 p2, test(fisher) n(...)`.
/// Actual alpha is the same rejection rule evaluated with both groups at the control proportion `p1`.
fn twoprop_exact_fisher_power(
    p1: f64,
    p2: f64,
    n1: usize,
    n2: usize,
    alpha: f64,
    onesided: bool,
) -> (f64, f64) {
    let b1: Vec<f64> = (0..=n1).map(|k| binom_pmf(k, n1, p1)).collect();
    let b2: Vec<f64> = (0..=n2).map(|k| binom_pmf(k, n2, p2)).collect();
    let b2_null: Vec<f64> = (0..=n2).map(|k| binom_pmf(k, n2, p1)).collect();
    let n_tot = n1 + n2;
    let lg_n1 = ln_gamma_lanczos((n1 + 1) as f64);
    let lg_n2 = ln_gamma_lanczos((n2 + 1) as f64);
    let lg_n = ln_gamma_lanczos((n_tot + 1) as f64);
    let mut lg_fact = vec![0.0_f64; n_tot + 1];
    for (k, slot) in lg_fact.iter_mut().enumerate() {
        *slot = ln_gamma_lanczos((k + 1) as f64);
    }
    let mut pwr = 0.0;
    let mut alpha_a = 0.0;
    let mut probs: Vec<(usize, f64)> = Vec::new();
    for m in 0..=n_tot {
        let k1_lo = m.saturating_sub(n2);
        let k1_hi = n1.min(m);
        let lg_den = lg_n - lg_fact[m] - lg_fact[n_tot - m];
        probs.clear();
        for k1 in k1_lo..=k1_hi {
            let k2 = m - k1;
            let lp = (lg_n1 - lg_fact[k1] - lg_fact[n1 - k1])
                + (lg_n2 - lg_fact[k2] - lg_fact[n2 - k2])
                - lg_den;
            probs.push((k1, lp.exp()));
        }
        if onesided {
            let mut s = 0.0;
            if p2 > p1 {
                for &(k1, pr) in &probs {
                    s += pr;
                    if s <= alpha + 1e-12 {
                        pwr += b1[k1] * b2[m - k1];
                        alpha_a += b1[k1] * b2_null[m - k1];
                    } else {
                        break;
                    }
                }
            } else {
                for &(k1, pr) in probs.iter().rev() {
                    s += pr;
                    if s <= alpha + 1e-12 {
                        pwr += b1[k1] * b2[m - k1];
                        alpha_a += b1[k1] * b2_null[m - k1];
                    } else {
                        break;
                    }
                }
            }
        } else {
            // Black-box Stata 19.5: two-sided `power twoproportions, test(fisher)` uses the
            // equal-tailed rejection rule `min(P(X <= k1), P(X >= k1)) <= alpha / 2` (which
            // coincides with the small-p rule for equal arms and differs for unequal arms).
            let mut left = Vec::with_capacity(probs.len());
            let mut cum = 0.0;
            for &(_, pr) in &probs {
                cum += pr;
                left.push(cum);
            }
            let mut right = vec![0.0; probs.len()];
            let mut rcum = 0.0;
            for i in (0..probs.len()).rev() {
                rcum += probs[i].1;
                right[i] = rcum;
            }
            for (idx, &(k1, _)) in probs.iter().enumerate() {
                if left[idx].min(right[idx]) <= 0.5 * alpha + 1e-12 {
                    pwr += b1[k1] * b2[m - k1];
                    alpha_a += b1[k1] * b2_null[m - k1];
                }
            }
        }
    }
    (pwr.clamp(0.0, 1.0), alpha_a.clamp(0.0, 1.0))
}

/// Allocate `(n1, n2, n_tot)` for two-sample `power` given any combination of `n()`, `n1()`,
/// `n2()`, `nratio()`, and `nfractional` (matching black-box Stata 19.5 exact floor rules).
fn allocate_two_sample_n(
    n1_opt: Option<f64>,
    n2_opt: Option<f64>,
    n_opt: Option<f64>,
    nratio_opt: Option<f64>,
    nfractional: bool,
) -> Result<(f64, f64, f64), SessionError> {
    let nratio = nratio_opt.unwrap_or(1.0);
    match (n1_opt, n2_opt, n_opt) {
        (Some(a), Some(b), None) => {
            if nratio_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "nratio() may not be combined with both n1() and n2()",
                ));
            }
            Ok((a, b, a + b))
        }
        (Some(_), Some(_), Some(_)) => Err(SessionError::runtime(
            198,
            "at most two of n(), n1(), and n2() may be specified",
        )),
        (Some(a), None, Some(tot)) => {
            if nratio_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "nratio() may not be combined with both n() and n1()",
                ));
            }
            if a >= tot {
                return Err(SessionError::runtime(198, "n1() must be less than n()"));
            }
            Ok((a, tot - a, tot))
        }
        (None, Some(b), Some(tot)) => {
            if nratio_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "nratio() may not be combined with both n() and n2()",
                ));
            }
            if b >= tot {
                return Err(SessionError::runtime(198, "n2() must be less than n()"));
            }
            Ok((tot - b, b, tot))
        }
        (Some(a), None, None) => {
            let b = if nfractional {
                a * nratio
            } else {
                // Black-box Stata 19.5: `n1(21) nratio(.5)` -> N2=10, `n1(13) nratio(1.6)` -> N2=20;
                // if `floor(n1 * nratio) < 1` (e.g. `n1(5) nratio(.1)`), Stata returns r(498).
                (a * nratio).floor()
            };
            if (!nfractional && b < 1.0) || b <= 0.0 {
                return Err(SessionError::runtime(
                    498,
                    "computed group sample size is less than 1",
                ));
            }
            Ok((a, b, a + b))
        }
        (None, Some(b), None) => {
            let a = if nfractional {
                b / nratio
            } else {
                // Black-box Stata 19.5: `power twomeans 0 0.5, n2(10) nratio(3)` -> N1=3, N=13;
                // if `floor(n2 / nratio) < 1` (e.g. `n2(5) nratio(10)`), Stata returns r(498).
                (b / nratio).floor()
            };
            if (!nfractional && a < 1.0) || a <= 0.0 {
                return Err(SessionError::runtime(
                    498,
                    "computed group sample size is less than 1",
                ));
            }
            Ok((a, b, a + b))
        }
        (None, None, Some(tot)) => {
            if nfractional {
                let a = tot / (1.0 + nratio);
                let b = tot * nratio / (1.0 + nratio);
                if a <= 0.0 || b <= 0.0 {
                    return Err(SessionError::runtime(
                        498,
                        "computed group sample size is not positive",
                    ));
                }
                Ok((a, b, tot))
            } else {
                // Black-box Stata 19.5: `power twomeans 0 .5, n(91)` allocates N1=45, N2=45 while
                // reporting r(N)=91 (`floor(N/(1+r))`, `floor(r*N/(1+r))`); if either group floors
                // to 0 (e.g. `n(6) nratio(10)`), Stata returns r(498).
                let a = (tot / (1.0 + nratio)).floor();
                let b = (tot * nratio / (1.0 + nratio)).floor();
                if a < 1.0 || b < 1.0 {
                    return Err(SessionError::runtime(
                        498,
                        "computed group sample size is less than 1",
                    ));
                }
                Ok((a, b, tot))
            }
        }
        (None, None, None) => Err(SessionError::runtime(
            198,
            "sample size specification required",
        )),
    }
}

/// Solve continuous `n_lo` (`> min_n`) such that `power_fn(n) == target` via bracketing + bisection.
fn solve_continuous_sample_size(
    min_n: f64,
    init_guess: f64,
    target: f64,
    power_fn: impl Fn(f64) -> f64,
) -> f64 {
    let mut lo = min_n;
    if power_fn(lo) >= target {
        return lo;
    }
    let mut hi = init_guess.max(min_n * 2.0);
    while power_fn(hi) < target && hi < 1e9 {
        lo = hi;
        hi *= 2.0;
    }
    halve(lo, hi, 90, |n| power_fn(n) < target)
}

/// The smallest whole number of observations with a power of at least `target`, for a `t` test of means.
///
/// `shape` gives the degrees of freedom and the noncentrality at a sample size; both grow with it, and so does the
/// power. The search therefore only looks at whole numbers near the answer. The result is the same whole number that
/// [`solve_continuous_sample_size`] leads to, or `None` where that is not certain: in very small and very large
/// samples, and where the power at a whole number is too close to the target.
fn whole_sample_size(
    min_n: f64,
    guess: f64,
    target: f64,
    shape: impl Fn(f64) -> (f64, f64),
    power: impl Fn(f64) -> f64,
) -> Option<f64> {
    const MOST_TRIES: usize = 12;
    const MOST_DF: f64 = 1e6;
    const MOST_NCP: f64 = 20.0;
    // Far more than the rounding errors of a computed power, which grow with the degrees of freedom.
    let clear = |df: f64| 1e-8 + 5e-13 * df;

    if power(min_n) >= target {
        return Some(min_n);
    }
    let fewest = (4.0 * min_n.max(1.0)).ceil();
    let wanted = inv_std_normal(target);
    let (mut below, mut reaches) = (fewest - 1.0, f64::INFINITY);
    let mut knows_below = false;
    let mut n = guess.ceil().max(fewest);
    for _ in 0..MOST_TRIES {
        // The full search may look at sizes of up to four times this one.
        let (df, ncp) = shape(4.0 * n);
        let is_exact = df <= MOST_DF && ncp.abs() <= MOST_NCP;
        let p = if is_exact { power(n) } else { f64::NAN };
        let distance = (p - target).abs();
        if distance.is_nan() || distance <= clear(df) {
            return None;
        }
        if p < target {
            (below, knows_below) = (n, true);
        } else {
            reaches = n;
        }
        if reaches - below == 1.0 {
            return knows_below.then_some(reaches);
        }
        // The power is close to that of a normal test whose noncentrality grows with the root of the sample size.
        let ncp = shape(n).1.abs();
        let next = n * (1.0 + (wanted - inv_std_normal(p)) / ncp).powi(2);
        if !next.is_finite() {
            return None;
        }
        n = next.ceil().max(below + 1.0).min(reaches - 1.0);
    }
    None
}

/// Parse `power`'s positional numeric arguments, supporting bare numbers and parenthesized
/// Stata numlists (e.g. `0 0.5`, `(0 1) (0.5 1.5)`, `0 (0.2(0.1)0.5)`).
fn parse_power_pos_args(args_str: &str) -> Result<Vec<Vec<f64>>, SessionError> {
    let mut out = Vec::new();
    let bytes = args_str.as_bytes();
    let mut i = 0usize;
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
                return Err(SessionError::runtime(
                    198,
                    "unmatched '(' in power arguments",
                ));
            }
            let inner = args_str[start..i - 1].trim();
            if inner.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "empty numlist in power arguments",
                ));
            }
            let nums = crate::runtime::ado_loader::expand_numlist(inner)?;
            if nums.is_empty() || nums.iter().any(|v| !v.is_finite()) {
                return Err(SessionError::runtime(
                    121,
                    format!("invalid numlist ({inner})"),
                ));
            }
            out.push(nums);
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' {
                i += 1;
            }
            let tok = &args_str[start..i];
            let v: f64 = tok.parse().map_err(|_| {
                SessionError::runtime(198, format!("invalid numeric argument '{tok}'"))
            })?;
            if !v.is_finite() {
                return Err(SessionError::runtime(
                    198,
                    format!("invalid numeric argument '{tok}'"),
                ));
            }
            out.push(vec![v]);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct PowerRowInput<'a> {
    sub: &'a str,
    pos_nums: Vec<f64>,
    alpha: f64,
    power_opt: Option<f64>,
    seen_beta: bool,
    multi: bool,
    n_opt: Option<f64>,
    n1_opt: Option<f64>,
    n2_opt: Option<f64>,
    nratio_opt: Option<f64>,
    sd_opt: Option<f64>,
    sd1_opt: Option<f64>,
    sd2_opt: Option<f64>,
    diff_opt: Option<f64>,
    test_opt: Option<&'a str>,
    direction_opt: Option<bool>,
    onesided: bool,
    knownsd: bool,
    nfractional: bool,
}

#[derive(Debug, Clone)]
struct PowerRowOutput {
    table_cols: Vec<(&'static str, f64)>,
    r_macros: Vec<(&'static str, &'static str)>,
    r_scalars: Vec<(&'static str, f64)>,
    summary_line: Option<String>,
}

/// Right-align a PSS label in 13 columns and its value in 10, matching Stata's
/// published `[PSS-2]` single-scenario report.
fn pss_row(label: &str, value: &str) -> String {
    format!("{label:>13} ={value:>10}")
}

fn pss_fixed4(x: f64) -> String {
    format!("{x:.4}")
}

fn pss_int_commas(n: f64) -> String {
    let v = n.round() as i64;
    let neg = v < 0;
    let digits = v.unsigned_abs().to_string();
    let mut grouped = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(ch);
    }
    if neg { format!("-{grouped}") } else { grouped }
}

fn pss_n_text(n: f64, nfractional: bool) -> String {
    if nfractional {
        format!("{n:.4}")
    } else {
        pss_int_commas(n)
    }
}

fn pss_power_or_beta(seen_beta: bool, power: f64) -> String {
    if seen_beta {
        pss_row("beta", &pss_fixed4(1.0 - power))
    } else {
        pss_row("power", &pss_fixed4(power))
    }
}

fn oneprop_test_label(test_kind: &str) -> &'static str {
    match test_kind {
        "wald" => "Wald z test",
        "binomial" => "Binomial test",
        _ => "Score z test",
    }
}

fn oneprop_hypothesis(
    onesided: bool,
    solving_effect: bool,
    direction_lower: bool,
    p0: f64,
    pa: f64,
) -> &'static str {
    if solving_effect {
        if onesided {
            if direction_lower {
                "H0: p = p0  versus  Ha: p < p0"
            } else {
                "H0: p = p0  versus  Ha: p > p0"
            }
        } else if direction_lower {
            "H0: p = p0  versus  Ha: p != p0; pa < p0"
        } else {
            "H0: p = p0  versus  Ha: p != p0; pa > p0"
        }
    } else if onesided {
        if pa > p0 {
            "H0: p = p0  versus  Ha: p > p0"
        } else {
            "H0: p = p0  versus  Ha: p < p0"
        }
    } else {
        "H0: p = p0  versus  Ha: p != p0"
    }
}

fn twoprop_test_label(test_kind: &str) -> &'static str {
    match test_kind {
        "lrchi2" => "Likelihood-ratio test",
        "fisher" => "Fisher's exact test",
        _ => "Pearson's chi-squared test ",
    }
}

fn twoprop_hypothesis(
    onesided: bool,
    solving_effect: bool,
    direction_lower: bool,
    p1: f64,
    p2: f64,
) -> &'static str {
    if solving_effect {
        if onesided {
            if direction_lower {
                "H0: p2 = p1  versus  Ha: p2 < p1"
            } else {
                "H0: p2 = p1  versus  Ha: p2 > p1"
            }
        } else if direction_lower {
            "H0: p2 = p1  versus  Ha: p2 != p1; p2 < p1"
        } else {
            "H0: p2 = p1  versus  Ha: p2 != p1; p2 > p1"
        }
    } else if onesided {
        if p2 > p1 {
            "H0: p2 = p1  versus  Ha: p2 > p1"
        } else {
            "H0: p2 = p1  versus  Ha: p2 < p1"
        }
    } else {
        "H0: p2 = p1  versus  Ha: p2 != p1"
    }
}

fn twoprop_equal_groups(n1: f64, n2: f64) -> bool {
    (n1 - n2).abs() <= 1e-9 * n1.abs().max(n2.abs()).max(1.0)
}

struct OnepropPss<'a> {
    test_kind: &'a str,
    onesided: bool,
    solving_n: bool,
    solving_effect: bool,
    direction_lower: bool,
    seen_beta: bool,
    nfractional: bool,
    show_diff: bool,
    alpha: f64,
    power: f64,
    n: f64,
    p0: f64,
    pa: f64,
    alpha_a: Option<f64>,
}

fn format_oneprop_pss(p: &OnepropPss<'_>) -> String {
    let mut lines = Vec::new();
    if (p.solving_n && !p.onesided) || p.solving_effect {
        lines.push("Performing iteration ...".to_string());
        lines.push(String::new());
    }
    let title = if p.solving_n {
        "Estimated sample size for a one-sample proportion test"
    } else if p.solving_effect {
        "Estimated target proportion for a one-sample proportion test"
    } else {
        "Estimated power for a one-sample proportion test"
    };
    lines.push(title.to_string());
    lines.push(oneprop_test_label(p.test_kind).to_string());
    lines.push(
        oneprop_hypothesis(p.onesided, p.solving_effect, p.direction_lower, p.p0, p.pa).to_string(),
    );
    lines.push(String::new());
    lines.push("Study parameters:".to_string());
    lines.push(String::new());
    lines.push(pss_row("alpha", &pss_fixed4(p.alpha)));
    if p.solving_n {
        lines.push(pss_power_or_beta(p.seen_beta, p.power));
        lines.push(pss_row("delta", &pss_fixed4(p.pa - p.p0)));
        lines.push(pss_row("p0", &pss_fixed4(p.p0)));
        lines.push(pss_row("pa", &pss_fixed4(p.pa)));
    } else if p.solving_effect {
        lines.push(pss_power_or_beta(p.seen_beta, p.power));
        lines.push(pss_row("N", &pss_n_text(p.n, p.nfractional)));
        lines.push(pss_row("p0", &pss_fixed4(p.p0)));
    } else {
        lines.push(pss_row("N", &pss_n_text(p.n, p.nfractional)));
        lines.push(pss_row("delta", &pss_fixed4(p.pa - p.p0)));
        lines.push(pss_row("p0", &pss_fixed4(p.p0)));
        lines.push(pss_row("pa", &pss_fixed4(p.pa)));
    }
    if p.show_diff {
        lines.push(pss_row("diff", &pss_fixed4(p.pa - p.p0)));
    }
    lines.push(String::new());
    if p.solving_n {
        lines.push("Estimated sample size:".to_string());
        lines.push(String::new());
        lines.push(pss_row("N", &pss_n_text(p.n, p.nfractional)));
    } else if p.solving_effect {
        lines.push("Estimated effect size and target proportion:".to_string());
        lines.push(String::new());
        lines.push(pss_row("delta", &pss_fixed4(p.pa - p.p0)));
        lines.push(pss_row("pa", &pss_fixed4(p.pa)));
    } else if p.alpha_a.is_some() {
        lines.push("Estimated power and alpha:".to_string());
        lines.push(String::new());
        lines.push(pss_row("power", &pss_fixed4(p.power)));
        if let Some(alpha_a) = p.alpha_a {
            lines.push(pss_row("actual alpha", &pss_fixed4(alpha_a)));
        }
    } else {
        lines.push("Estimated power:".to_string());
        lines.push(String::new());
        lines.push(pss_row("power", &pss_fixed4(p.power)));
    }
    lines.join("\n")
}

struct TwopropPss<'a> {
    test_kind: &'a str,
    onesided: bool,
    solving_n: bool,
    solving_effect: bool,
    direction_lower: bool,
    seen_beta: bool,
    nfractional: bool,
    show_diff: bool,
    show_nratio: bool,
    given_n1: bool,
    given_n2: bool,
    alpha: f64,
    power: f64,
    n1: f64,
    n2: f64,
    n_tot: f64,
    p1: f64,
    p2: f64,
    nratio: f64,
    alpha_a: Option<f64>,
    show_actual: bool,
}

fn twoprop_push_group_sizes(lines: &mut Vec<String>, p: &TwopropPss<'_>, nfractional: bool) {
    if p.solving_n && p.given_n2 && !p.given_n1 {
        lines.push(pss_row("N", &pss_n_text(p.n_tot, nfractional)));
        lines.push(pss_row("N1", &pss_n_text(p.n1, nfractional)));
    } else if p.solving_n && p.given_n1 && !p.given_n2 {
        lines.push(pss_row("N", &pss_n_text(p.n_tot, nfractional)));
        lines.push(pss_row("N2", &pss_n_text(p.n2, nfractional)));
    } else if twoprop_equal_groups(p.n1, p.n2) {
        lines.push(pss_row("N", &pss_n_text(p.n_tot, nfractional)));
        lines.push(pss_row("N per group", &pss_n_text(p.n1, nfractional)));
    } else {
        lines.push(pss_row("N", &pss_n_text(p.n_tot, nfractional)));
        lines.push(pss_row("N1", &pss_n_text(p.n1, nfractional)));
        lines.push(pss_row("N2", &pss_n_text(p.n2, nfractional)));
    }
}

fn format_twoprop_pss(p: &TwopropPss<'_>) -> String {
    let mut lines = Vec::new();
    if (p.solving_n && !p.onesided) || p.solving_effect {
        lines.push("Performing iteration ...".to_string());
        lines.push(String::new());
    }
    let title = if p.solving_n {
        "Estimated sample sizes for a two-sample proportions test"
    } else if p.solving_effect {
        "Estimated experimental-group proportion for a two-sample proportions test"
    } else {
        "Estimated power for a two-sample proportions test"
    };
    lines.push(title.to_string());
    lines.push(twoprop_test_label(p.test_kind).to_string());
    lines.push(
        twoprop_hypothesis(p.onesided, p.solving_effect, p.direction_lower, p.p1, p.p2).to_string(),
    );
    lines.push(String::new());
    lines.push("Study parameters:".to_string());
    lines.push(String::new());
    lines.push(pss_row("alpha", &pss_fixed4(p.alpha)));
    let delta = pss_fixed4(p.p2 - p.p1);
    let delta_row = format!("{}  (difference)", pss_row("delta", &delta));
    if p.solving_n {
        lines.push(pss_power_or_beta(p.seen_beta, p.power));
        lines.push(delta_row);
        lines.push(pss_row("p1", &pss_fixed4(p.p1)));
        lines.push(pss_row("p2", &pss_fixed4(p.p2)));
        if p.given_n2 && !p.given_n1 {
            lines.push(pss_row("N2", &pss_n_text(p.n2, p.nfractional)));
        } else if p.given_n1 && !p.given_n2 {
            lines.push(pss_row("N1", &pss_n_text(p.n1, p.nfractional)));
        }
    } else if p.solving_effect {
        lines.push(pss_power_or_beta(p.seen_beta, p.power));
        twoprop_push_study_n(&mut lines, p);
        lines.push(pss_row("p1", &pss_fixed4(p.p1)));
    } else {
        twoprop_push_power_study_n(&mut lines, p);
        if p.show_nratio && !twoprop_power_study_shows_nratio(p) {
            lines.push(pss_row("N2/N1", &pss_fixed4(p.nratio)));
        }
        lines.push(delta_row);
        lines.push(pss_row("p1", &pss_fixed4(p.p1)));
        lines.push(pss_row("p2", &pss_fixed4(p.p2)));
    }
    if p.show_diff {
        lines.push(pss_row("diff", &pss_fixed4(p.p2 - p.p1)));
    }
    if p.show_nratio && (p.solving_n || p.solving_effect) {
        lines.push(pss_row("N2/N1", &pss_fixed4(p.nratio)));
    }
    lines.push(String::new());
    if p.solving_n {
        lines.push("Estimated sample sizes:".to_string());
        lines.push(String::new());
        twoprop_push_group_sizes(&mut lines, p, p.nfractional);
    } else if p.solving_effect {
        lines.push("Estimated effect size and experimental-group proportion:".to_string());
        lines.push(String::new());
        lines.push(format!("{}  (difference)", pss_row("delta", &delta)));
        lines.push(pss_row("p2", &pss_fixed4(p.p2)));
    } else {
        if p.show_actual {
            lines.push("Actual sample sizes:".to_string());
            lines.push(String::new());
            twoprop_push_actual_sizes(&mut lines, p);
            lines.push(String::new());
        }
        if p.alpha_a.is_some() {
            lines.push("Estimated power and alpha:".to_string());
            lines.push(String::new());
            lines.push(pss_row("power", &pss_fixed4(p.power)));
            if let Some(alpha_a) = p.alpha_a {
                lines.push(pss_row("actual alpha", &pss_fixed4(alpha_a)));
            }
        } else {
            lines.push("Estimated power:".to_string());
            lines.push(String::new());
            lines.push(pss_row("power", &pss_fixed4(p.power)));
        }
    }
    lines.join("\n")
}

fn twoprop_push_study_n(lines: &mut Vec<String>, p: &TwopropPss<'_>) {
    if twoprop_equal_groups(p.n1, p.n2) {
        lines.push(pss_row("N", &pss_n_text(p.n_tot, p.nfractional)));
        lines.push(pss_row("N per group", &pss_n_text(p.n1, p.nfractional)));
    } else {
        lines.push(pss_row("N", &pss_n_text(p.n_tot, p.nfractional)));
        lines.push(pss_row("N1", &pss_n_text(p.n1, p.nfractional)));
        lines.push(pss_row("N2", &pss_n_text(p.n2, p.nfractional)));
    }
}

fn twoprop_power_study_shows_nratio(p: &TwopropPss<'_>) -> bool {
    (p.given_n1 && !p.given_n2) || (p.given_n2 && !p.given_n1) || !twoprop_equal_groups(p.n1, p.n2)
}

fn twoprop_push_power_study_n(lines: &mut Vec<String>, p: &TwopropPss<'_>) {
    if p.given_n1 && !p.given_n2 {
        lines.push(pss_row("N1", &pss_n_text(p.n1, p.nfractional)));
        lines.push(pss_row("N2/N1", &pss_fixed4(p.nratio)));
    } else if p.given_n2 && !p.given_n1 {
        lines.push(pss_row("N2", &pss_n_text(p.n2, p.nfractional)));
        lines.push(pss_row("N2/N1", &pss_fixed4(p.nratio)));
    } else if twoprop_equal_groups(p.n1, p.n2) && (p.nratio - 1.0).abs() <= 1e-12 {
        lines.push(pss_row("N", &pss_n_text(p.n_tot, p.nfractional)));
        lines.push(pss_row("N per group", &pss_n_text(p.n1, p.nfractional)));
    } else {
        lines.push(pss_row("N", &pss_n_text(p.n_tot, p.nfractional)));
        lines.push(pss_row("N1", &pss_n_text(p.n1, p.nfractional)));
        lines.push(pss_row("N2", &pss_n_text(p.n2, p.nfractional)));
        lines.push(pss_row(
            "N2/N1",
            &pss_fixed4(if p.n1 == 0.0 { p.nratio } else { p.n2 / p.n1 }),
        ));
    }
}

fn twoprop_push_actual_sizes(lines: &mut Vec<String>, p: &TwopropPss<'_>) {
    let actual_n = p.n1 + p.n2;
    if twoprop_equal_groups(p.n1, p.n2) && (p.n2 / p.n1 - 1.0).abs() <= 1e-12 {
        lines.push(pss_row("N", &pss_n_text(actual_n, false)));
        lines.push(pss_row("N per group", &pss_n_text(p.n1, false)));
    } else {
        lines.push(pss_row("N", &pss_n_text(actual_n, false)));
        lines.push(pss_row("N1", &pss_n_text(p.n1, false)));
        lines.push(pss_row("N2", &pss_n_text(p.n2, false)));
        lines.push(pss_row("N2/N1", &pss_fixed4(p.n2 / p.n1)));
    }
}

/// Evaluate one single parameter combination for `power`.
#[allow(clippy::too_many_lines)]
fn eval_power_row(inp: &PowerRowInput<'_>) -> Result<PowerRowOutput, SessionError> {
    let PowerRowInput {
        sub,
        ref pos_nums,
        alpha,
        power_opt,
        seen_beta,
        multi,
        n_opt,
        n1_opt,
        n2_opt,
        nratio_opt,
        sd_opt,
        sd1_opt,
        sd2_opt,
        diff_opt,
        test_opt,
        direction_opt,
        onesided,
        knownsd,
        nfractional,
    } = *inp;
    let nratio = nratio_opt.unwrap_or(1.0);
    let direction_lower = direction_opt.unwrap_or(false);

    match sub {
        "twomeans" | "twomean" => {
            if test_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option test() not allowed on power twomeans",
                ));
            }
            if pos_nums.is_empty() || pos_nums.len() > 2 {
                return Err(SessionError::syntax(
                    "power twomeans requires 1 or 2 mean arguments",
                ));
            }
            if pos_nums.len() == 2 && diff_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option diff() not allowed when both means are specified",
                ));
            }
            if sd1_opt.is_some() != sd2_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "both sd1() and sd2() must be specified together",
                ));
            }
            if sd_opt.is_some() && (sd1_opt.is_some() || sd2_opt.is_some()) {
                return Err(SessionError::runtime(
                    198,
                    "sd() may not be combined with sd1() or sd2()",
                ));
            }
            let m1 = pos_nums[0];
            let m2_given = pos_nums
                .get(1)
                .copied()
                .or_else(|| diff_opt.map(|d| m1 + d));
            if m2_given.is_some() && direction_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "direction() not allowed when both means are specified",
                ));
            }
            let sd1 = sd1_opt.or(sd_opt).unwrap_or(1.0);
            let sd2 = sd2_opt.or(sd_opt).unwrap_or(1.0);
            let unequal = sd1_opt.is_some() || sd2_opt.is_some();
            let sd_common = sd_opt.unwrap_or(1.0);
            let twomeans_df = |a: f64, b: f64| -> f64 {
                if unequal {
                    let v1 = sd1 * sd1 / a;
                    let v2 = sd2 * sd2 / b;
                    (v1 + v2).powi(2) / (v1 * v1 / (a - 1.0) + v2 * v2 / (b - 1.0))
                } else {
                    a + b - 2.0
                }
            };
            let twomeans_shape = |a: f64, b: f64, delta: f64| -> (f64, f64) {
                let se = (sd1 * sd1 / a + sd2 * sd2 / b).sqrt();
                (twomeans_df(a, b), delta / se)
            };
            let twomeans_pwr = |a: f64, b: f64, delta: f64| -> f64 {
                let (df, ncp) = twomeans_shape(a, b, delta);
                t_test_power(df, ncp, alpha, onesided, knownsd)
            };

            let (n1, n2, n_tot, m2, power, power_a) = if let Some(m2) = m2_given {
                let delta = m2 - m1;
                if delta == 0.0 {
                    return Err(SessionError::runtime(
                        if multi { 498 } else { 198 },
                        "control and experimental means cannot be equal",
                    ));
                }
                let has_n = n1_opt.is_some() || n2_opt.is_some() || n_opt.is_some();
                if has_n && power_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one of power(), n(), or second mean may be computed",
                    ));
                }
                if has_n {
                    let (n1, n2, n_tot) =
                        allocate_two_sample_n(n1_opt, n2_opt, n_opt, nratio_opt, nfractional)?;
                    let invalid_df = if unequal {
                        n1 <= 1.0 || n2 <= 1.0
                    } else {
                        n1 <= 0.0 || n2 <= 0.0 || n1 + n2 <= 2.0
                    };
                    if !knownsd && invalid_df {
                        return Err(SessionError::runtime(
                            498,
                            "sample sizes too small for degrees of freedom",
                        ));
                    }
                    let pwr = twomeans_pwr(n1, n2, delta);
                    (n1, n2, n_tot, m2, pwr, None)
                } else {
                    let target = power_opt.unwrap_or(0.8);
                    if target <= alpha {
                        return Err(SessionError::runtime(
                            498,
                            "target power must exceed significance level alpha",
                        ));
                    }
                    let z_a = inv_std_normal(1.0 - if onesided { alpha } else { 0.5 * alpha });
                    let z_b = inv_std_normal(target);
                    let approx_n1 =
                        ((z_a + z_b) / delta).powi(2) * (sd1 * sd1 + sd2 * sd2 / nratio);
                    let n1_init = if nfractional {
                        if approx_n1 < 1.0 { 2.0 } else { approx_n1 }
                    } else {
                        approx_n1.ceil().max(2.0)
                    };
                    if unequal && !knownsd && (n1_init <= 1.0 || n1_init * nratio <= 1.0) {
                        return Err(SessionError::runtime(
                            498,
                            "no solution exists for target power",
                        ));
                    }
                    let min_n1 = if knownsd {
                        1e-6_f64.max(1e-6 / nratio)
                    } else if unequal {
                        (1.0_f64 + 1e-6).max((1.0_f64 + 1e-6) / nratio)
                    } else {
                        2.0_f64 / (1.0_f64 + nratio) + 1e-6
                    };
                    let shape = |a: f64| twomeans_shape(a, a * nratio, delta);
                    let power_at = |a: f64| twomeans_pwr(a, a * nratio, delta);
                    let guess = approx_n1.max(min_n1);
                    let whole = if nfractional || knownsd {
                        None
                    } else {
                        whole_sample_size(min_n1, guess, target, shape, power_at)
                    };
                    let n1_c = whole.unwrap_or_else(|| {
                        solve_continuous_sample_size(min_n1, guess, target, power_at)
                    });
                    let n2_c = n1_c * nratio;
                    if nfractional {
                        if n1_c < 2.0 || n2_c < 2.0 {
                            return Err(SessionError::runtime(
                                498,
                                "no solution exists for target power",
                            ));
                        }
                        (n1_c, n2_c, n1_c + n2_c, m2, target, Some(target))
                    } else {
                        let a = n1_c.ceil();
                        if a < 2.0 || (a * nratio).floor() < 2.0 {
                            return Err(SessionError::runtime(
                                498,
                                "no solution exists for target power",
                            ));
                        }
                        if !knownsd && n1_c < 2.0 {
                            let lb = if unequal {
                                1.0_f64.max(1.0_f64 / nratio)
                            } else {
                                2.0_f64 / (1.0_f64 + nratio)
                            };
                            let p2 = twomeans_pwr(2.0, 2.0 * nratio, delta);
                            let h = 1e-5;
                            let df2 = (twomeans_pwr(2.0 + h, (2.0 + h) * nratio, delta)
                                - twomeans_pwr(2.0 - h, (2.0 - h) * nratio, delta))
                                / (2.0 * h);
                            let fail_498 = if 1.0 - p2 <= 1e-8 {
                                if unequal || !df2.is_finite() || df2 <= 1e-9 || n1_c < 1.0 {
                                    true
                                } else {
                                    let mut s = (p2 - target) / df2;
                                    while 2.0 - s <= 0.0 && s > 1e-12 {
                                        s *= 0.5;
                                    }
                                    2.0 - s <= lb
                                }
                            } else {
                                df2.is_finite()
                                    && df2 > 1e-12
                                    && (p2 - target) / df2 > 2.30 * (2.0 - lb)
                            };
                            if fail_498 {
                                return Err(SessionError::runtime(
                                    498,
                                    "no solution exists for target power",
                                ));
                            }
                        }
                        let b = (a * nratio).ceil().max(2.0);
                        let pwr = twomeans_pwr(a, b, delta);
                        (a, b, a + b, m2, target, Some(pwr))
                    }
                }
            } else {
                let Some(target) = power_opt else {
                    return Err(SessionError::runtime(
                        198,
                        "power() or beta() required when computing experimental mean",
                    ));
                };
                if target < alpha {
                    return Err(SessionError::runtime(
                        498,
                        "target power must be at least significance level alpha",
                    ));
                }
                let (n1, n2, n_tot) =
                    allocate_two_sample_n(n1_opt, n2_opt, n_opt, nratio_opt, nfractional)?;
                let invalid_df = if unequal {
                    n1 <= 1.0 || n2 <= 1.0
                } else {
                    n1 <= 0.0 || n2 <= 0.0 || n1 + n2 <= 2.0
                };
                if !knownsd && invalid_df {
                    return Err(SessionError::runtime(
                        498,
                        "sample sizes too small for degrees of freedom",
                    ));
                }
                let se = (sd1 * sd1 / n1 + sd2 * sd2 / n2).sqrt();
                let df = twomeans_df(n1, n2);
                let ncp = solve_ncp_for_power(df, target, alpha, onesided, knownsd);
                let delta = if direction_lower { -ncp * se } else { ncp * se };
                (n1, n2, n_tot, m1 + delta, target, None)
            };

            let delta = m2 - m1;
            let reported_nratio =
                nratio_opt.unwrap_or(if power_a.is_some() { 1.0 } else { n2 / n1 });
            let pwr_col = if seen_beta {
                ("beta", 1.0 - power)
            } else {
                ("power", power)
            };
            let mut table_cols = vec![
                ("alpha", alpha),
                pwr_col,
                ("N", n_tot),
                ("N1", n1),
                ("N2", n2),
            ];
            if nratio_opt.is_some() {
                table_cols.push(("nratio", reported_nratio));
            }
            table_cols.push(("delta", delta));
            table_cols.push(("m1", m1));
            table_cols.push(("m2", m2));
            if diff_opt.is_some() {
                table_cols.push(("diff", delta));
            }
            if unequal {
                table_cols.push(("sd1", sd1));
                table_cols.push(("sd2", sd2));
            } else {
                table_cols.push(("sd", sd_common));
            }

            let mut r_scalars = vec![
                ("alpha", alpha),
                ("power", power),
                ("beta", 1.0 - power),
                ("delta", delta),
                ("N", n_tot),
                ("N1", n1),
                ("N2", n2),
                ("nratio", reported_nratio),
                ("nratio_a", n2 / n1),
                ("onesided", if onesided { 1.0 } else { 0.0 }),
                ("nfractional", if nfractional { 1.0 } else { 0.0 }),
                ("m1", m1),
                ("m2", m2),
                ("diff", delta),
                ("sd1", sd1),
                ("sd2", sd2),
            ];
            if let Some(pa) = power_a {
                r_scalars.push(("power_a", pa));
            }
            if !unequal {
                r_scalars.push(("sd", sd_common));
            }
            let mut r_macros = vec![("type", "test"), ("method", "twomeans")];
            if pos_nums.len() == 1 && diff_opt.is_none() {
                r_macros.push(("direction", if direction_lower { "lower" } else { "upper" }));
            }
            Ok(PowerRowOutput {
                table_cols,
                r_macros,
                r_scalars,
                summary_line: Some(format!(
                    "Two-sample t test: N = {:.0} (N1 = {:.0}, N2 = {:.0}), alpha = {:.4}, power = {:.4}, delta = {:.4}, m1 = {:.4}, m2 = {:.4}",
                    n_tot, n1, n2, alpha, power, delta, m1, m2
                )),
            })
        }
        "onemean" => {
            if test_opt.is_some()
                || n1_opt.is_some()
                || n2_opt.is_some()
                || nratio_opt.is_some()
                || sd1_opt.is_some()
                || sd2_opt.is_some()
            {
                return Err(SessionError::runtime(
                    198,
                    "two-sample or test() option not allowed on power onemean",
                ));
            }
            if pos_nums.is_empty() || pos_nums.len() > 2 {
                return Err(SessionError::syntax(
                    "power onemean requires 1 or 2 mean arguments",
                ));
            }
            if pos_nums.len() == 2 && diff_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option diff() not allowed when both means are specified",
                ));
            }
            let m0 = pos_nums[0];
            let ma_given = pos_nums
                .get(1)
                .copied()
                .or_else(|| diff_opt.map(|d| m0 + d));
            if ma_given.is_some() && direction_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "direction() not allowed when both means are specified",
                ));
            }
            let sd = sd_opt.unwrap_or(1.0);
            let onemean_shape = |n: f64, diff: f64| -> (f64, f64) {
                let se = sd / n.sqrt();
                (n - 1.0, diff / se)
            };
            let onemean_pwr = |n: f64, diff: f64| -> f64 {
                let (df, ncp) = onemean_shape(n, diff);
                t_test_power(df, ncp, alpha, onesided, knownsd)
            };
            let (n, ma, power, power_a, solved_n) = if let Some(ma) = ma_given {
                let diff = ma - m0;
                if diff == 0.0 {
                    return Err(SessionError::runtime(
                        if multi { 498 } else { 198 },
                        "null and alternative means cannot be equal",
                    ));
                }
                if n_opt.is_some() && power_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one of power(), n(), or alternative mean may be computed",
                    ));
                }
                if let Some(n) = n_opt {
                    if !knownsd && n < 2.0 {
                        (n, ma, f64::NAN, None, false)
                    } else {
                        (n, ma, onemean_pwr(n, diff), None, false)
                    }
                } else {
                    let target = power_opt.unwrap_or(0.8);
                    if target <= alpha {
                        return Err(SessionError::runtime(
                            498,
                            "target power must exceed significance level alpha",
                        ));
                    }
                    let z_a = inv_std_normal(1.0 - if onesided { alpha } else { 0.5 * alpha });
                    let z_b = inv_std_normal(target);
                    let approx = ((z_a + z_b) * sd / diff).powi(2);
                    let min_n = if knownsd { 1e-6 } else { 1.000_001 };
                    let shape = |n: f64| onemean_shape(n, diff);
                    let power_at = |n: f64| onemean_pwr(n, diff);
                    let guess = approx.max(2.0);
                    let whole = if nfractional || knownsd {
                        None
                    } else {
                        whole_sample_size(min_n, guess, target, shape, power_at)
                    };
                    let n_c = whole.unwrap_or_else(|| {
                        solve_continuous_sample_size(min_n, guess, target, power_at)
                    });
                    if nfractional {
                        (n_c, ma, target, Some(target), true)
                    } else {
                        let nf = n_c.ceil().max(if knownsd { 1.0 } else { 2.0 });
                        (nf, ma, target, Some(onemean_pwr(nf, diff)), true)
                    }
                }
            } else {
                let Some(target) = power_opt else {
                    return Err(SessionError::runtime(
                        198,
                        "power() or beta() required when computing alternative mean",
                    ));
                };
                if (!onesided && target <= alpha) || target < alpha {
                    return Err(SessionError::runtime(
                        498,
                        "target power must exceed significance level alpha",
                    ));
                }
                let Some(n) = n_opt else {
                    return Err(SessionError::runtime(
                        198,
                        "power onemean requires n() or alternative mean",
                    ));
                };
                if !knownsd && n < 2.0 {
                    return Err(SessionError::runtime(
                        198,
                        "n() must be at least 2 when sd is unknown",
                    ));
                }
                let ncp = solve_ncp_for_power(n - 1.0, target, alpha, onesided, knownsd);
                let diff = if direction_lower {
                    -ncp * sd / n.sqrt()
                } else {
                    ncp * sd / n.sqrt()
                };
                (n, m0 + diff, target, Some(target), false)
            };
            let diff = ma - m0;
            let delta = diff / sd;
            let pwr_col = if seen_beta {
                ("beta", 1.0 - power)
            } else {
                ("power", power)
            };
            let mut table_cols = vec![
                ("alpha", alpha),
                pwr_col,
                ("N", n),
                ("delta", delta),
                ("m0", m0),
                ("ma", ma),
            ];
            if diff_opt.is_some() {
                table_cols.push(("diff", diff));
            }
            table_cols.push(("sd", sd));
            let mut r_scalars = vec![
                ("alpha", alpha),
                ("delta", delta),
                ("N", n),
                ("onesided", if onesided { 1.0 } else { 0.0 }),
                ("m0", m0),
                ("ma", ma),
                ("diff", diff),
                ("sd", sd),
            ];
            if power.is_finite() {
                r_scalars.push(("power", power));
                r_scalars.push(("beta", 1.0 - power));
            }
            if let Some(pa) = power_a {
                r_scalars.push(("power_a", pa));
            }
            if solved_n {
                r_scalars.push(("nfractional", if nfractional { 1.0 } else { 0.0 }));
            }
            let mut r_macros = vec![("type", "test"), ("method", "onemean")];
            if pos_nums.len() == 1 && diff_opt.is_none() {
                r_macros.push(("direction", if direction_lower { "lower" } else { "upper" }));
            }
            Ok(PowerRowOutput {
                table_cols,
                r_macros,
                r_scalars,
                summary_line: Some(format!(
                    "One-sample t test: N = {:.0}, alpha = {:.4}, power = {:.4}, delta = {:.4}, m0 = {:.4}, ma = {:.4}",
                    n, alpha, power, delta, m0, ma
                )),
            })
        }
        "oneproportion" | "oneprop" => {
            let test_kind = match test_opt.unwrap_or("chi2") {
                "chi2" | "score" => "score",
                "wald" => "wald",
                "binomial" => "binomial",
                other => {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid test({other}) for power oneproportion"),
                    ));
                }
            };
            if n1_opt.is_some()
                || n2_opt.is_some()
                || nratio_opt.is_some()
                || sd_opt.is_some()
                || sd1_opt.is_some()
                || sd2_opt.is_some()
                || knownsd
            {
                return Err(SessionError::runtime(
                    198,
                    "two-sample or sd option not allowed on power oneproportion",
                ));
            }
            if test_kind == "binomial" && nfractional {
                return Err(SessionError::runtime(
                    198,
                    "option nfractional not allowed with test(binomial)",
                ));
            }
            if pos_nums.is_empty() || pos_nums.len() > 2 {
                return Err(SessionError::syntax(
                    "power oneproportion requires 1 or 2 proportion arguments",
                ));
            }
            if pos_nums.len() == 2 && diff_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option diff() not allowed when both proportions are specified",
                ));
            }
            let p0 = pos_nums[0];
            if !(0.0 < p0 && p0 < 1.0) {
                return Err(SessionError::runtime(198, "p0 must be in (0, 1)"));
            }
            let pa_given = pos_nums
                .get(1)
                .copied()
                .or_else(|| diff_opt.map(|d| p0 + d));
            if pa_given.is_some() && direction_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "direction() not allowed when both proportions are specified",
                ));
            }
            if let Some(pa) = pa_given {
                if !(0.0 < pa && pa < 1.0) {
                    return Err(SessionError::runtime(198, "pa must be in (0, 1)"));
                }
                if pa == p0 {
                    return Err(SessionError::runtime(
                        if multi { 498 } else { 198 },
                        "null and alternative proportions cannot be equal",
                    ));
                }
            }
            let s0 = (p0 * (1.0 - p0)).sqrt();
            let z_a = inv_std_normal(1.0 - if onesided { alpha } else { 0.5 * alpha });
            let prop_power = |n: f64, pa: f64| -> f64 {
                if test_kind == "binomial" {
                    return oneprop_exact_binomial_power(
                        p0,
                        pa,
                        n.round() as usize,
                        alpha,
                        onesided,
                    );
                }
                let sa = (pa * (1.0 - pa)).sqrt();
                let s_crit = if test_kind == "wald" { sa } else { s0 };
                let num = (pa - p0).abs() * n.sqrt();
                if onesided {
                    1.0 - std_normal_cdf((z_a * s_crit - num) / sa)
                } else {
                    (1.0 - std_normal_cdf((z_a * s_crit - num) / sa))
                        + std_normal_cdf((-z_a * s_crit - num) / sa)
                }
            };
            let (n, pa, power, power_a, solved_n) = if let Some(pa) = pa_given {
                if n_opt.is_some() && power_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one of power(), n(), or pa may be computed",
                    ));
                }
                if let Some(n) = n_opt {
                    (n, pa, prop_power(n, pa), None, false)
                } else {
                    if test_kind == "binomial" {
                        return Err(SessionError::runtime(
                            198,
                            "power oneproportion, test(binomial) requires n()",
                        ));
                    }
                    let target = power_opt.unwrap_or(0.8);
                    let z_b = inv_std_normal(target);
                    let sa = (pa * (1.0 - pa)).sqrt();
                    let s_crit = if test_kind == "wald" { sa } else { s0 };
                    let approx = ((z_a * s_crit + z_b * sa) / (pa - p0)).powi(2);
                    let n_c = if onesided {
                        approx.max(1e-6)
                    } else {
                        if target < alpha || prop_power(1e-9, pa) >= target {
                            return Err(SessionError::runtime(
                                498,
                                "no solution exists for target power",
                            ));
                        }
                        solve_continuous_sample_size(1e-6, approx.max(2.0), target, |nf| {
                            prop_power(nf, pa)
                        })
                    };
                    if nfractional {
                        (n_c, pa, target, Some(target), true)
                    } else {
                        let nf = n_c.ceil().max(1.0);
                        (nf, pa, target, Some(prop_power(nf, pa)), true)
                    }
                }
            } else {
                if test_kind == "binomial" {
                    return Err(SessionError::runtime(
                        198,
                        "power oneproportion, test(binomial) requires pa",
                    ));
                }
                let Some(target) = power_opt else {
                    return Err(SessionError::runtime(
                        198,
                        "power() or beta() required when computing alternative proportion",
                    ));
                };
                if target <= alpha {
                    return Err(SessionError::runtime(
                        498,
                        "target power must exceed significance level alpha",
                    ));
                }
                let Some(n) = n_opt else {
                    return Err(SessionError::runtime(
                        198,
                        "power oneproportion requires n() or pa",
                    ));
                };
                let bisect_side = |lower: bool| -> Option<f64> {
                    let (mut lo, mut hi) = if lower { (1e-9, p0) } else { (p0, 1.0 - 1e-9) };
                    let boundary_pwr = prop_power(n, if lower { 1e-9 } else { 1.0 - 1e-9 });
                    if boundary_pwr < target {
                        return None;
                    }
                    for _ in 0..80 {
                        let mid = 0.5 * (lo + hi);
                        let pwr = prop_power(n, mid);
                        if lower {
                            if pwr < target {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        } else if pwr < target {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let pa = 0.5 * (lo + hi);
                    if (prop_power(n, pa) - target).abs() > 1e-3 && prop_power(n, pa) < target {
                        None
                    } else {
                        Some(pa)
                    }
                };
                let opposite_side_reachable = || -> bool {
                    let lp0 = (p0 / (1.0 - p0)).ln();
                    let shift = if direction_lower { -3.8 } else { 3.8 };
                    let pa0 = 1.0 / (1.0 + (-(lp0 + shift)).exp());
                    let h = 1e-5;
                    let xp = (pa0 + h).min(1.0 - 1e-12);
                    let xm = (pa0 - h).max(1e-12);
                    let fx = prop_power(n, pa0) - target;
                    let dfx = (prop_power(n, xp) - prop_power(n, xm)) / (xp - xm);
                    let min_df = if direction_lower { 1e-12 } else { 1e-11 };
                    if !dfx.is_finite() || dfx.abs() < min_df {
                        return false;
                    }
                    let step = fx / dfx;
                    let sgn = if direction_lower { -1.0 } else { 1.0 };
                    if step * sgn < 0.0 {
                        let mut s = step;
                        let mut k = 0usize;
                        while !(0.0 < pa0 - s && pa0 - s < 1.0) && k < 60 {
                            s *= 0.5;
                            k += 1;
                        }
                        let pa1 = pa0 - s;
                        if !(0.0 < pa1 && pa1 < 1.0) {
                            return false;
                        }
                        let xp1 = (pa1 + h).min(1.0 - 1e-12);
                        let xm1 = (pa1 - h).max(1e-12);
                        let fx1 = prop_power(n, pa1) - target;
                        let dfx1 = (prop_power(n, xp1) - prop_power(n, xm1)) / (xp1 - xm1);
                        if !dfx1.is_finite() || dfx1.abs() < min_df {
                            return false;
                        }
                        let step1 = fx1 / dfx1;
                        if direction_lower {
                            dfx.abs() < 3.0
                        } else {
                            step1.abs() > 0.015
                        }
                    } else if direction_lower {
                        dfx.abs() < 7e-5 || step.abs() / pa0 <= 70.0
                    } else {
                        (dfx.abs() >= 3e-7 && dfx.abs() < 2e-6) || step.abs() <= 3.5
                    }
                };
                let pa = if let Some(v) = bisect_side(direction_lower) {
                    v
                } else if !onesided
                    && opposite_side_reachable()
                    && let Some(v) = bisect_side(!direction_lower)
                {
                    v
                } else {
                    return Err(SessionError::runtime(
                        498,
                        "no solution exists for target power",
                    ));
                };
                (n, pa, target, Some(target), false)
            };
            let pwr_col = if seen_beta {
                ("beta", 1.0 - power)
            } else {
                ("power", power)
            };
            let mut table_cols = vec![
                ("alpha", alpha),
                pwr_col,
                ("N", n),
                ("delta", pa - p0),
                ("p0", p0),
                ("pa", pa),
            ];
            if diff_opt.is_some() {
                table_cols.push(("diff", pa - p0));
            }
            let mut r_scalars = vec![
                ("alpha", alpha),
                ("power", power),
                ("beta", 1.0 - power),
                ("delta", pa - p0),
                ("N", n),
                ("onesided", if onesided { 1.0 } else { 0.0 }),
                ("p0", p0),
                ("pa", pa),
                ("diff", pa - p0),
            ];
            if let Some(pa_val) = power_a {
                r_scalars.push(("power_a", pa_val));
            }
            if solved_n {
                r_scalars.push(("nfractional", if nfractional { 1.0 } else { 0.0 }));
            }
            let mut r_macros = vec![("type", "test"), ("method", "oneproportion")];
            if pos_nums.len() == 1 && diff_opt.is_none() {
                r_macros.push(("direction", if direction_lower { "lower" } else { "upper" }));
            }
            let solving_effect = pos_nums.len() == 1 && diff_opt.is_none();
            let alpha_a = if test_kind == "binomial" {
                Some(oneprop_exact_binomial_alpha_a(
                    p0,
                    pa,
                    n.round() as usize,
                    alpha,
                    onesided,
                ))
            } else {
                None
            };
            Ok(PowerRowOutput {
                table_cols,
                r_macros,
                r_scalars,
                summary_line: Some(format_oneprop_pss(&OnepropPss {
                    test_kind,
                    onesided,
                    solving_n: solved_n,
                    solving_effect,
                    direction_lower,
                    seen_beta,
                    nfractional,
                    show_diff: diff_opt.is_some(),
                    alpha,
                    power,
                    n,
                    p0,
                    pa,
                    alpha_a,
                })),
            })
        }
        "twoproportions" | "twoproportion" | "twoprop" => {
            let test_kind = match test_opt.unwrap_or("chi2") {
                "chi2" | "pearson" => "chi2",
                "lrchi2" => "lrchi2",
                "fisher" => "fisher",
                other => {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid test({other}) for power twoproportions"),
                    ));
                }
            };
            if sd_opt.is_some() || sd1_opt.is_some() || sd2_opt.is_some() || knownsd {
                return Err(SessionError::runtime(
                    198,
                    "sd option not allowed on power twoproportions",
                ));
            }
            if test_kind == "fisher" && nfractional {
                return Err(SessionError::runtime(
                    184,
                    "options test(fisher) and nfractional may not be combined",
                ));
            }
            if pos_nums.is_empty() || pos_nums.len() > 2 {
                return Err(SessionError::syntax(
                    "power twoproportions requires 1 or 2 proportion arguments",
                ));
            }
            if pos_nums.len() == 2 && diff_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option diff() not allowed when both proportions are specified",
                ));
            }
            let p1 = pos_nums[0];
            if !(0.0 < p1 && p1 < 1.0) {
                return Err(SessionError::runtime(198, "p1 must be in (0, 1)"));
            }
            let p2_given = pos_nums
                .get(1)
                .copied()
                .or_else(|| diff_opt.map(|d| p1 + d));
            if p2_given.is_some() && direction_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "direction() not allowed when both proportions are specified",
                ));
            }
            if let Some(p2) = p2_given {
                if !(0.0 < p2 && p2 < 1.0) {
                    return Err(SessionError::runtime(198, "p2 must be in (0, 1)"));
                }
                if p2 == p1 {
                    return Err(SessionError::runtime(
                        if multi { 498 } else { 198 },
                        "control and experimental proportions cannot be equal",
                    ));
                }
            }
            let z_a = inv_std_normal(1.0 - if onesided { alpha } else { 0.5 * alpha });
            let two_prop_power = |n1: f64, n2: f64, p2: f64| -> f64 {
                if test_kind == "fisher" {
                    return twoprop_exact_fisher_power(
                        p1,
                        p2,
                        n1.round() as usize,
                        n2.round() as usize,
                        alpha,
                        onesided,
                    )
                    .0;
                }
                if test_kind == "lrchi2" {
                    let pbar = (n1 * p1 + n2 * p2) / (n1 + n2);
                    let g2 = 2.0
                        * (n1
                            * (p1 * (p1 / pbar).ln()
                                + (1.0 - p1) * ((1.0 - p1) / (1.0 - pbar)).ln())
                            + n2 * (p2 * (p2 / pbar).ln()
                                + (1.0 - p2) * ((1.0 - p2) / (1.0 - pbar)).ln()));
                    let ncp = g2.max(0.0).sqrt();
                    return if onesided {
                        1.0 - std_normal_cdf(z_a - ncp)
                    } else {
                        (1.0 - std_normal_cdf(z_a - ncp)) + std_normal_cdf(-z_a - ncp)
                    };
                }
                let pbar = (n1 * p1 + n2 * p2) / (n1 + n2);
                let se0 = (pbar * (1.0 - pbar) * (1.0 / n1 + 1.0 / n2)).sqrt();
                let sea = (p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2).sqrt();
                let d = (p2 - p1).abs();
                if onesided {
                    1.0 - std_normal_cdf((z_a * se0 - d) / sea)
                } else {
                    (1.0 - std_normal_cdf((z_a * se0 - d) / sea))
                        + std_normal_cdf((-z_a * se0 - d) / sea)
                }
            };
            let (n1, n2, n_tot, p2, power, power_a) = if let Some(p2) = p2_given {
                let has_n = n1_opt.is_some() || n2_opt.is_some() || n_opt.is_some();
                if has_n && power_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one of power(), n(), or p2 may be computed",
                    ));
                }
                if has_n {
                    let (n1, n2, n_tot) =
                        allocate_two_sample_n(n1_opt, n2_opt, n_opt, nratio_opt, nfractional)?;
                    (n1, n2, n_tot, p2, two_prop_power(n1, n2, p2), None)
                } else {
                    if test_kind == "fisher" {
                        return Err(SessionError::runtime(
                            198,
                            "power twoproportions, test(fisher) requires n()",
                        ));
                    }
                    let target = power_opt.unwrap_or(0.8);
                    let z_b = inv_std_normal(target);
                    let pbar = (p1 + nratio * p2) / (1.0 + nratio);
                    let approx = ((z_a * (pbar * (1.0 - pbar) * (1.0 + 1.0 / nratio)).sqrt()
                        + z_b * (p1 * (1.0 - p1) + p2 * (1.0 - p2) / nratio).sqrt())
                        / (p2 - p1))
                        .powi(2);
                    let n1_c = if onesided && test_kind == "chi2" {
                        approx.max(1e-6)
                    } else {
                        if !onesided
                            && (target <= alpha
                                || two_prop_power(1e-9, 1e-9 * nratio, p2) >= target)
                        {
                            return Err(SessionError::runtime(
                                498,
                                "target power must exceed significance level alpha",
                            ));
                        }
                        if onesided && target <= alpha {
                            1e-6
                        } else {
                            solve_continuous_sample_size(1e-6, approx.max(2.0), target, |a| {
                                two_prop_power(a, a * nratio, p2)
                            })
                        }
                    };
                    if nfractional {
                        let n2_c = n1_c * nratio;
                        let min_frac = if onesided { 1.0 } else { 2.0 };
                        if target <= alpha || n1_c < min_frac || n2_c < min_frac {
                            return Err(SessionError::runtime(
                                498,
                                "no solution exists for target power",
                            ));
                        }
                        (n1_c, n2_c, n1_c + n2_c, p2, target, Some(target))
                    } else {
                        let a = n1_c.ceil().max(1.0);
                        let b = (a * nratio).ceil().max(1.0);
                        (a, b, a + b, p2, target, Some(two_prop_power(a, b, p2)))
                    }
                }
            } else {
                if test_kind == "fisher" {
                    return Err(SessionError::runtime(
                        198,
                        "power twoproportions, test(fisher) requires p2",
                    ));
                }
                let Some(target) = power_opt else {
                    return Err(SessionError::runtime(
                        198,
                        "power() or beta() required when computing experimental proportion",
                    ));
                };
                if target <= alpha {
                    return Err(SessionError::runtime(
                        498,
                        "target power must exceed significance level alpha",
                    ));
                }
                let (n1, n2, n_tot) =
                    allocate_two_sample_n(n1_opt, n2_opt, n_opt, nratio_opt, nfractional)?;
                let (mut lo, mut hi) = if direction_lower {
                    (1e-9, p1)
                } else {
                    (p1, 1.0 - 1e-9)
                };
                let boundary_pwr =
                    two_prop_power(n1, n2, if direction_lower { 1e-9 } else { 1.0 - 1e-9 });
                if boundary_pwr < target {
                    return Err(SessionError::runtime(
                        498,
                        "no solution exists for target power",
                    ));
                }
                for _ in 0..80 {
                    let mid = 0.5 * (lo + hi);
                    let pwr = two_prop_power(n1, n2, mid);
                    if direction_lower {
                        if pwr < target {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    } else if pwr < target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let p2 = 0.5 * (lo + hi);
                (n1, n2, n_tot, p2, target, None)
            };
            let reported_nratio =
                nratio_opt.unwrap_or(if power_a.is_some() { 1.0 } else { n2 / n1 });
            let pwr_col = if seen_beta {
                ("beta", 1.0 - power)
            } else {
                ("power", power)
            };
            let mut table_cols = vec![
                ("alpha", alpha),
                pwr_col,
                ("N", n_tot),
                ("N1", n1),
                ("N2", n2),
            ];
            if nratio_opt.is_some() {
                table_cols.push(("nratio", reported_nratio));
            }
            table_cols.push(("delta", p2 - p1));
            table_cols.push(("p1", p1));
            table_cols.push(("p2", p2));
            if diff_opt.is_some() {
                table_cols.push(("diff", p2 - p1));
            }
            let mut r_scalars = vec![
                ("alpha", alpha),
                ("power", power),
                ("beta", 1.0 - power),
                ("delta", p2 - p1),
                ("N", n_tot),
                ("N1", n1),
                ("N2", n2),
                ("nratio", reported_nratio),
                ("nratio_a", n2 / n1),
                ("onesided", if onesided { 1.0 } else { 0.0 }),
                ("nfractional", if nfractional { 1.0 } else { 0.0 }),
                ("p1", p1),
                ("p2", p2),
                ("diff", p2 - p1),
            ];
            if let Some(pa_val) = power_a {
                r_scalars.push(("power_a", pa_val));
            }
            let mut r_macros = vec![("type", "test"), ("method", "twoproportions")];
            if pos_nums.len() == 1 && diff_opt.is_none() {
                r_macros.push(("direction", if direction_lower { "lower" } else { "upper" }));
            }
            let solving_n = power_a.is_some();
            let solving_effect = pos_nums.len() == 1 && diff_opt.is_none();
            let solving_power = !solving_n && !solving_effect;
            let alpha_a = if solving_power && test_kind == "fisher" {
                Some(
                    twoprop_exact_fisher_power(
                        p1,
                        p2,
                        n1.round() as usize,
                        n2.round() as usize,
                        alpha,
                        onesided,
                    )
                    .1,
                )
            } else {
                None
            };
            let achieved_nratio = if n1 == 0.0 { reported_nratio } else { n2 / n1 };
            let show_actual = solving_power
                && !nfractional
                && ((pss_fixed4(achieved_nratio) != pss_fixed4(reported_nratio))
                    || ((n1 + n2) - n_tot).abs() > 1e-9);
            let show_nratio = if solving_power {
                (reported_nratio - 1.0).abs() > 1e-12 || !twoprop_equal_groups(n1, n2)
            } else {
                nratio_opt.is_some() && (reported_nratio - 1.0).abs() > 1e-12
            };
            Ok(PowerRowOutput {
                table_cols,
                r_macros,
                r_scalars,
                summary_line: Some(format_twoprop_pss(&TwopropPss {
                    test_kind,
                    onesided,
                    solving_n,
                    solving_effect,
                    direction_lower,
                    seen_beta,
                    nfractional,
                    show_diff: diff_opt.is_some(),
                    show_nratio,
                    given_n1: n1_opt.is_some(),
                    given_n2: n2_opt.is_some(),
                    alpha,
                    power,
                    n1,
                    n2,
                    n_tot,
                    p1,
                    p2,
                    nratio: reported_nratio,
                    alpha_a,
                    show_actual,
                })),
            })
        }
        other
            if matches!(
                other,
                "pairedmeans"
                    | "pairedmean"
                    | "onevariance"
                    | "twovariances"
                    | "onecorrelation"
                    | "twocorrelations"
                    | "pairedproportions"
                    | "oneway"
                    | "twoway"
                    | "repeated"
                    | "oneslope"
                    | "rsquared"
                    | "pcorr"
                    | "cmh"
                    | "mcc"
                    | "trend"
                    | "cox"
                    | "exponential"
                    | "logrank"
            ) =>
        {
            Err(SessionError::not_implemented(format!("power {other}")))
        }
        other => Err(SessionError::runtime(
            198,
            format!("unknown power method {other}"),
        )),
    }
}

/// Synthesize a missing-output row for multi-row `power` grids when an individual grid cell
/// fails computationally with `r(498)` (e.g. `n(1)` in `n(1(10)1000)` or equal means/proportions
/// in a multi-row grid — black-box Stata 19.5).
#[allow(clippy::too_many_lines)]
fn power_missing_row(inp: &PowerRowInput<'_>) -> PowerRowOutput {
    let nratio = inp.nratio_opt.unwrap_or(1.0);
    let has_two_n = inp.n1_opt.is_some() || inp.n2_opt.is_some() || inp.n_opt.is_some();
    let has_one_n = inp.n_opt.is_some();
    let pwr_for = |solving_n: bool| -> f64 {
        if solving_n {
            inp.power_opt.unwrap_or(0.8)
        } else {
            inp.power_opt.unwrap_or(f64::NAN)
        }
    };
    let pwr_col = |pwr: f64| -> (&'static str, f64) {
        if inp.seen_beta {
            ("beta", 1.0 - pwr)
        } else {
            ("power", pwr)
        }
    };
    let solving_effect = inp.pos_nums.len() == 1 && inp.diff_opt.is_none();
    let dir_str = if inp.direction_opt.unwrap_or(false) {
        "lower"
    } else {
        "upper"
    };
    let make_macros = |method: &'static str| -> Vec<(&'static str, &'static str)> {
        let mut m = vec![("type", "test"), ("method", method)];
        if solving_effect {
            m.push(("direction", dir_str));
        }
        m
    };
    let two_n = || -> (f64, f64, f64) {
        match (inp.n1_opt, inp.n2_opt, inp.n_opt) {
            (Some(a), Some(b), None) => (a, b, a + b),
            (Some(a), None, Some(tot)) => (a, (tot - a).max(0.0), tot),
            (None, Some(b), Some(tot)) => ((tot - b).max(0.0), b, tot),
            (Some(a), None, None) => {
                let b = if inp.nfractional {
                    a * nratio
                } else {
                    (a * nratio).floor()
                };
                (a, b, a + b)
            }
            (None, Some(b), None) => {
                let a = if inp.nfractional {
                    b / nratio
                } else {
                    (b / nratio).floor()
                };
                (a, b, a + b)
            }
            (None, None, Some(tot)) => {
                if inp.nfractional {
                    (tot / (1.0 + nratio), tot * nratio / (1.0 + nratio), tot)
                } else {
                    (
                        (tot / (1.0 + nratio)).floor(),
                        (tot * nratio / (1.0 + nratio)).floor(),
                        tot,
                    )
                }
            }
            _ => (f64::NAN, f64::NAN, f64::NAN),
        }
    };
    match inp.sub {
        "twomeans" | "twomean" => {
            let (n1, n2, n_tot) = two_n();
            let m1 = inp.pos_nums[0];
            let m2 = inp
                .pos_nums
                .get(1)
                .copied()
                .or_else(|| inp.diff_opt.map(|d| m1 + d))
                .unwrap_or(f64::NAN);
            let delta = m2 - m1;
            let unequal = inp.sd1_opt.is_some() || inp.sd2_opt.is_some();
            let sd1 = inp.sd1_opt.or(inp.sd_opt).unwrap_or(1.0);
            let sd2 = inp.sd2_opt.or(inp.sd_opt).unwrap_or(1.0);
            let sd_common = inp.sd_opt.unwrap_or(1.0);
            let solving_n = !has_two_n && m2.is_finite();
            let pwr = pwr_for(solving_n);
            let mut table_cols = vec![
                ("alpha", inp.alpha),
                pwr_col(pwr),
                ("N", n_tot),
                ("N1", n1),
                ("N2", n2),
            ];
            if let Some(nr) = inp.nratio_opt {
                table_cols.push(("nratio", nr));
            }
            table_cols.push(("delta", delta));
            table_cols.push(("m1", m1));
            table_cols.push(("m2", m2));
            if inp.diff_opt.is_some() {
                table_cols.push(("diff", delta));
            }
            if unequal {
                table_cols.push(("sd1", sd1));
                table_cols.push(("sd2", sd2));
            } else {
                table_cols.push(("sd", sd_common));
            }
            let reported_nratio = inp.nratio_opt.unwrap_or(1.0);
            let mut r_scalars = vec![
                ("alpha", inp.alpha),
                ("delta", delta),
                ("N", n_tot),
                ("N1", n1),
                ("N2", n2),
                ("nratio", reported_nratio),
                ("onesided", if inp.onesided { 1.0 } else { 0.0 }),
                ("nfractional", if inp.nfractional { 1.0 } else { 0.0 }),
                ("m1", m1),
                ("m2", m2),
                ("diff", delta),
                ("sd1", sd1),
                ("sd2", sd2),
            ];
            if pwr.is_finite() {
                r_scalars.push(("power", pwr));
                r_scalars.push(("beta", 1.0 - pwr));
            }
            if !unequal {
                r_scalars.push(("sd", sd_common));
            }
            PowerRowOutput {
                table_cols,
                r_macros: make_macros("twomeans"),
                r_scalars,
                summary_line: None,
            }
        }
        "onemean" => {
            let m0 = inp.pos_nums[0];
            let ma = inp
                .pos_nums
                .get(1)
                .copied()
                .or_else(|| inp.diff_opt.map(|d| m0 + d))
                .unwrap_or(f64::NAN);
            let sd = inp.sd_opt.unwrap_or(1.0);
            let diff = ma - m0;
            let delta = diff / sd;
            let solving_n = !has_one_n && ma.is_finite();
            let pwr = pwr_for(solving_n);
            let mut table_cols = vec![
                ("alpha", inp.alpha),
                pwr_col(pwr),
                ("N", inp.n_opt.unwrap_or(f64::NAN)),
                ("delta", delta),
                ("m0", m0),
                ("ma", ma),
            ];
            if inp.diff_opt.is_some() {
                table_cols.push(("diff", diff));
            }
            table_cols.push(("sd", sd));
            let mut r_scalars = vec![
                ("alpha", inp.alpha),
                ("delta", delta),
                ("N", inp.n_opt.unwrap_or(f64::NAN)),
                ("onesided", if inp.onesided { 1.0 } else { 0.0 }),
                ("m0", m0),
                ("ma", ma),
                ("diff", diff),
                ("sd", sd),
            ];
            if pwr.is_finite() {
                r_scalars.push(("power", pwr));
                r_scalars.push(("beta", 1.0 - pwr));
            }
            PowerRowOutput {
                table_cols,
                r_macros: make_macros("onemean"),
                r_scalars,
                summary_line: None,
            }
        }
        "oneproportion" | "oneprop" => {
            let p0 = inp.pos_nums[0];
            let pa = inp
                .pos_nums
                .get(1)
                .copied()
                .or_else(|| inp.diff_opt.map(|d| p0 + d))
                .unwrap_or(f64::NAN);
            let solving_n = !has_one_n && pa.is_finite();
            let pwr = pwr_for(solving_n);
            let mut table_cols = vec![
                ("alpha", inp.alpha),
                pwr_col(pwr),
                ("N", inp.n_opt.unwrap_or(f64::NAN)),
                ("delta", pa - p0),
                ("p0", p0),
                ("pa", pa),
            ];
            if inp.diff_opt.is_some() {
                table_cols.push(("diff", pa - p0));
            }
            let mut r_scalars = vec![
                ("alpha", inp.alpha),
                ("delta", pa - p0),
                ("N", inp.n_opt.unwrap_or(f64::NAN)),
                ("onesided", if inp.onesided { 1.0 } else { 0.0 }),
                ("p0", p0),
                ("pa", pa),
                ("diff", pa - p0),
            ];
            if pwr.is_finite() {
                r_scalars.push(("power", pwr));
                r_scalars.push(("beta", 1.0 - pwr));
            }
            PowerRowOutput {
                table_cols,
                r_macros: make_macros("oneproportion"),
                r_scalars,
                summary_line: None,
            }
        }
        _ => {
            let (n1, n2, n_tot) = two_n();
            let p1 = inp.pos_nums[0];
            let p2 = inp
                .pos_nums
                .get(1)
                .copied()
                .or_else(|| inp.diff_opt.map(|d| p1 + d))
                .unwrap_or(f64::NAN);
            let solving_n = !has_two_n && p2.is_finite();
            let pwr = pwr_for(solving_n);
            let mut table_cols = vec![
                ("alpha", inp.alpha),
                pwr_col(pwr),
                ("N", n_tot),
                ("N1", n1),
                ("N2", n2),
            ];
            if let Some(nr) = inp.nratio_opt {
                table_cols.push(("nratio", nr));
            }
            table_cols.push(("delta", p2 - p1));
            table_cols.push(("p1", p1));
            table_cols.push(("p2", p2));
            if inp.diff_opt.is_some() {
                table_cols.push(("diff", p2 - p1));
            }
            let reported_nratio = inp.nratio_opt.unwrap_or(1.0);
            let mut r_scalars = vec![
                ("alpha", inp.alpha),
                ("delta", p2 - p1),
                ("N", n_tot),
                ("N1", n1),
                ("N2", n2),
                ("nratio", reported_nratio),
                ("onesided", if inp.onesided { 1.0 } else { 0.0 }),
                ("nfractional", if inp.nfractional { 1.0 } else { 0.0 }),
                ("p1", p1),
                ("p2", p2),
                ("diff", p2 - p1),
            ];
            if pwr.is_finite() {
                r_scalars.push(("power", pwr));
                r_scalars.push(("beta", 1.0 - pwr));
            }
            PowerRowOutput {
                table_cols,
                r_macros: make_macros("twoproportions"),
                r_scalars,
                summary_line: None,
            }
        }
    }
}

/// Execute Stata `[PSS-2] power` for `twomeans`, `onemean`, `oneproportion`, and `twoproportions`,
/// with full Stata numlist grid evaluation, `parallel`, `r(pss_table)`, `saving()`, and `graph()`.
#[allow(clippy::too_many_lines)]
pub fn exec_power(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let main_trimmed = main.trim();
    let first_end = main_trimmed
        .find(char::is_whitespace)
        .unwrap_or(main_trimmed.len());
    let sub = &main_trimmed[..first_end];
    if sub.is_empty() {
        return Err(SessionError::syntax("power requires a method name"));
    }
    let pos_lists = parse_power_pos_args(&main_trimmed[first_end..])?;

    let mut alphas: Vec<f64> = vec![0.05];
    let mut power_list: Option<Vec<f64>> = None;
    let mut seen_power = false;
    let mut seen_beta = false;
    let mut n_list: Option<Vec<f64>> = None;
    let mut n1_list: Option<Vec<f64>> = None;
    let mut n2_list: Option<Vec<f64>> = None;
    let mut nratio_list: Option<Vec<f64>> = None;
    let mut sd_list: Option<Vec<f64>> = None;
    let mut sd1_list: Option<Vec<f64>> = None;
    let mut sd2_list: Option<Vec<f64>> = None;
    let mut diff_list: Option<Vec<f64>> = None;
    let mut test_opt: Option<String> = None;
    let mut direction_opt: Option<bool> = None;
    let mut onesided = false;
    let mut knownsd = false;
    let mut nfractional = false;
    let mut notable = false;
    let mut parallel = false;
    let mut graph_opt: Option<String> = None;
    let mut saving_opt: Option<(String, bool)> = None;

    let parse_f_list = |opt: &crate::commands::ParsedOption| -> Result<Vec<f64>, SessionError> {
        let raw = opt
            .arg
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                SessionError::syntax(format!("option {}() requires a numlist", opt.name))
            })?;
        let vals = crate::runtime::ado_loader::expand_numlist(raw)?;
        if vals.is_empty() || vals.iter().any(|v| !v.is_finite()) {
            return Err(SessionError::runtime(
                121,
                format!("invalid {}({raw})", opt.name),
            ));
        }
        Ok(vals)
    };
    let parse_pos_int_list =
        |opt: &crate::commands::ParsedOption| -> Result<Vec<f64>, SessionError> {
            let raw = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    SessionError::syntax(format!("option {}() requires an integer", opt.name))
                })?;
            let vals = crate::runtime::ado_loader::expand_numlist(raw)?;
            if vals.is_empty()
                || vals
                    .iter()
                    .any(|&v| !v.is_finite() || v <= 0.0 || v.fract() != 0.0)
            {
                return Err(SessionError::runtime(
                    121,
                    format!("option {}() must contain positive integers", opt.name),
                ));
            }
            Ok(vals)
        };

    let mut seen_alpha = false;
    let mut seen_disp_flags: std::collections::HashSet<&'static str> =
        std::collections::HashSet::new();
    for opt in parse_options(opts_raw)? {
        // Black-box Stata 19.5: `power` option names are case-sensitive (`Alpha()` is r(198))
        // and support standard Stata minimum abbreviations (`nrat`, `onesid`, `nfrac`, `dir`, `gr`, `sav`).
        match opt.raw_name.as_str() {
            "a" | "al" | "alp" | "alph" | "alpha" => {
                if seen_alpha {
                    return Err(SessionError::runtime(
                        198,
                        "option alpha() specified more than once",
                    ));
                }
                seen_alpha = true;
                let vals = parse_f_list(&opt)?;
                if vals.iter().any(|&a| !(0.0 < a && a < 1.0)) {
                    return Err(SessionError::runtime(198, "alpha() must be in (0, 1)"));
                }
                alphas = vals;
            }
            "p" | "po" | "pow" | "powe" | "power" => {
                if seen_beta || seen_power {
                    return Err(SessionError::runtime(
                        198,
                        "options power() and beta() may not be combined or repeated",
                    ));
                }
                let vals = parse_f_list(&opt)?;
                if vals.iter().any(|&p| !(0.0 < p && p < 1.0)) {
                    return Err(SessionError::runtime(198, "power() must be in (0, 1)"));
                }
                seen_power = true;
                power_list = Some(vals);
            }
            "b" | "be" | "bet" | "beta" => {
                if seen_power || seen_beta {
                    return Err(SessionError::runtime(
                        198,
                        "options power() and beta() may not be combined or repeated",
                    ));
                }
                let vals = parse_f_list(&opt)?;
                if vals.iter().any(|&b| !(0.0 < b && b < 1.0)) {
                    return Err(SessionError::runtime(198, "beta() must be in (0, 1)"));
                }
                seen_beta = true;
                power_list = Some(vals.into_iter().map(|b| 1.0 - b).collect());
            }
            "n" => {
                if n_list.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option n() specified more than once",
                    ));
                }
                n_list = Some(parse_pos_int_list(&opt)?);
            }
            "n1" => {
                if n1_list.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option n1() specified more than once",
                    ));
                }
                n1_list = Some(parse_pos_int_list(&opt)?);
            }
            "n2" => {
                if n2_list.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option n2() specified more than once",
                    ));
                }
                n2_list = Some(parse_pos_int_list(&opt)?);
            }
            "nrat" | "nrati" | "nratio" => {
                if nratio_list.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option nratio() specified more than once",
                    ));
                }
                let vals = parse_f_list(&opt)?;
                if vals.iter().any(|&nr| nr <= 0.0) {
                    return Err(SessionError::runtime(198, "nratio() must be positive"));
                }
                nratio_list = Some(vals);
            }
            "sd" => {
                if sd_list.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option sd() specified more than once",
                    ));
                }
                let vals = parse_f_list(&opt)?;
                if vals.iter().any(|&s| s <= 0.0) {
                    return Err(SessionError::runtime(198, "sd() must be positive"));
                }
                sd_list = Some(vals);
            }
            "sd1" => {
                if sd1_list.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option sd1() specified more than once",
                    ));
                }
                let vals = parse_f_list(&opt)?;
                if vals.iter().any(|&s| s <= 0.0) {
                    return Err(SessionError::runtime(198, "sd1() must be positive"));
                }
                sd1_list = Some(vals);
            }
            "sd2" => {
                if sd2_list.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option sd2() specified more than once",
                    ));
                }
                let vals = parse_f_list(&opt)?;
                if vals.iter().any(|&s| s <= 0.0) {
                    return Err(SessionError::runtime(198, "sd2() must be positive"));
                }
                sd2_list = Some(vals);
            }
            "diff" => {
                if diff_list.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option diff() specified more than once",
                    ));
                }
                diff_list = Some(parse_f_list(&opt)?);
            }
            "onesid" | "oneside" | "onesided" => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax("onesided takes no argument"));
                }
                if onesided {
                    return Err(SessionError::runtime(
                        198,
                        "option onesided specified more than once",
                    ));
                }
                onesided = true;
            }
            "knownsd" | "knownsds" => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax("knownsds takes no argument"));
                }
                if knownsd {
                    return Err(SessionError::runtime(
                        198,
                        "option knownsds specified more than once",
                    ));
                }
                knownsd = true;
            }
            "nfrac" | "nfract" | "nfracti" | "nfractio" | "nfraction" | "nfractiona"
            | "nfractional" => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax("nfractional takes no argument"));
                }
                if nfractional {
                    return Err(SessionError::runtime(
                        198,
                        "option nfractional specified more than once",
                    ));
                }
                nfractional = true;
            }
            "test" => {
                if test_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option test() specified more than once",
                    ));
                }
                let t = opt
                    .arg
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SessionError::runtime(198, "test() requires a test name"))?
                    .to_string();
                test_opt = Some(t);
            }
            "dir" | "dire" | "direc" | "direct" | "directi" | "directio" | "direction" => {
                if direction_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option direction() specified more than once",
                    ));
                }
                let d = opt.arg.as_deref().unwrap_or("").trim();
                if !d.is_empty() && "lower".starts_with(d) {
                    direction_opt = Some(true);
                } else if !d.is_empty() && "upper".starts_with(d) {
                    direction_opt = Some(false);
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid direction({d})"),
                    ));
                }
            }
            rn if "table".starts_with(rn) && rn.len() >= 3 => {
                if !seen_disp_flags.insert("table") {
                    return Err(SessionError::runtime(
                        198,
                        "option table specified more than once",
                    ));
                }
                if notable {
                    return Err(SessionError::runtime(
                        198,
                        "options table and notable may not be combined",
                    ));
                }
            }
            rn if "notable".starts_with(rn) && rn.len() >= 5 => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax("notable takes no argument"));
                }
                if seen_disp_flags.contains("table") {
                    return Err(SessionError::runtime(
                        198,
                        "options table and notable may not be combined",
                    ));
                }
                notable = true;
            }
            rn if "notitle".starts_with(rn) && rn.len() >= 4 => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax("notitle takes no argument"));
                }
                if !seen_disp_flags.insert("notitle") {
                    return Err(SessionError::runtime(
                        198,
                        "option notitle specified more than once",
                    ));
                }
            }
            rn if "parallel".starts_with(rn) && rn.len() >= 3 => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax("parallel takes no argument"));
                }
                if !seen_disp_flags.insert("parallel") {
                    return Err(SessionError::runtime(
                        198,
                        "option parallel specified more than once",
                    ));
                }
                parallel = true;
            }
            "noheader" => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax("noheader takes no argument"));
                }
                if !seen_disp_flags.insert("noheader") {
                    return Err(SessionError::runtime(
                        198,
                        "option noheader specified more than once",
                    ));
                }
            }
            "nolegend" => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax("nolegend takes no argument"));
                }
                if !seen_disp_flags.insert("nolegend") {
                    return Err(SessionError::runtime(
                        198,
                        "option nolegend specified more than once",
                    ));
                }
            }
            rn if "graph".starts_with(rn) && rn.len() >= 2 => {
                if graph_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option graph specified more than once",
                    ));
                }
                graph_opt = Some(opt.arg.clone().unwrap_or_default());
            }
            rn if "saving".starts_with(rn) && rn.len() >= 3 => {
                if saving_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option saving() specified more than once",
                    ));
                }
                let arg = opt
                    .arg
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SessionError::runtime(198, "saving() requires a filename"))?;
                let (file_part, sub_opts) = split_options(arg);
                let fname = file_part.trim().trim_matches('"').to_string();
                if fname.is_empty() {
                    return Err(SessionError::runtime(198, "saving() requires a filename"));
                }
                let mut replace = false;
                for subo in parse_options(sub_opts)? {
                    if subo.name.eq_ignore_ascii_case("replace") && subo.arg.is_none() {
                        replace = true;
                    } else {
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid saving() suboption {}", subo.raw_name),
                        ));
                    }
                }
                saving_opt = Some((fname, replace));
            }
            _ => {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed", opt.raw_name),
                ));
            }
        }
    }

    // Build grid of `PowerRowInput` rows in exact Stata `r(pss_table)` order.
    let to_opt_vec = |v: Option<Vec<f64>>| -> Vec<Option<f64>> {
        match v {
            Some(vs) => vs.into_iter().map(Some).collect(),
            None => vec![None],
        }
    };
    let pos1_v: Vec<Option<f64>> = pos_lists
        .first()
        .map(|v| v.iter().copied().map(Some).collect())
        .unwrap_or_else(|| vec![None]);
    let pos2_v: Vec<Option<f64>> = pos_lists
        .get(1)
        .map(|v| v.iter().copied().map(Some).collect())
        .unwrap_or_else(|| vec![None]);
    let extra_pos: Vec<f64> = pos_lists
        .iter()
        .skip(2)
        .filter_map(|v| v.first().copied())
        .collect();
    let p_v = to_opt_vec(power_list);
    let n_v = to_opt_vec(n_list);
    let n1_v = to_opt_vec(n1_list);
    let n2_v = to_opt_vec(n2_list);
    let nr_v = to_opt_vec(nratio_list);
    let diff_v = to_opt_vec(diff_list);
    let sd_v = to_opt_vec(sd_list);
    let sd1_v = to_opt_vec(sd1_list);
    let sd2_v = to_opt_vec(sd2_list);

    let make_row = |a: f64,
                    p: Option<f64>,
                    n: Option<f64>,
                    n1: Option<f64>,
                    n2: Option<f64>,
                    nr: Option<f64>,
                    p1: Option<f64>,
                    p2: Option<f64>,
                    d: Option<f64>,
                    sd: Option<f64>,
                    sd1: Option<f64>,
                    sd2: Option<f64>|
     -> PowerRowInput<'_> {
        let mut pos_nums = Vec::with_capacity(2 + extra_pos.len());
        if let Some(v) = p1 {
            pos_nums.push(v);
        }
        if let Some(v) = p2 {
            pos_nums.push(v);
        }
        pos_nums.extend_from_slice(&extra_pos);
        PowerRowInput {
            sub,
            pos_nums,
            alpha: a,
            power_opt: p,
            seen_beta,
            multi: false,
            n_opt: n,
            n1_opt: n1,
            n2_opt: n2,
            nratio_opt: nr,
            sd_opt: sd,
            sd1_opt: sd1,
            sd2_opt: sd2,
            diff_opt: d,
            test_opt: test_opt.as_deref(),
            direction_opt,
            onesided,
            knownsd,
            nfractional,
        }
    };

    let mut grid: Vec<PowerRowInput<'_>> = Vec::new();
    if parallel {
        let max_len = [
            alphas.len(),
            p_v.len(),
            n_v.len(),
            n1_v.len(),
            n2_v.len(),
            nr_v.len(),
            pos1_v.len(),
            pos2_v.len(),
            diff_v.len(),
            sd_v.len(),
            sd1_v.len(),
            sd2_v.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let at_f = |v: &[f64], i: usize| v[i.min(v.len() - 1)];
        let at_o = |v: &[Option<f64>], i: usize| v[i.min(v.len() - 1)];
        for i in 0..max_len {
            grid.push(make_row(
                at_f(&alphas, i),
                at_o(&p_v, i),
                at_o(&n_v, i),
                at_o(&n1_v, i),
                at_o(&n2_v, i),
                at_o(&nr_v, i),
                at_o(&pos1_v, i),
                at_o(&pos2_v, i),
                at_o(&diff_v, i),
                at_o(&sd_v, i),
                at_o(&sd1_v, i),
                at_o(&sd2_v, i),
            ));
        }
    } else {
        let total = [
            alphas.len(),
            p_v.len(),
            n_v.len(),
            n1_v.len(),
            n2_v.len(),
            nr_v.len(),
            pos1_v.len(),
            pos2_v.len(),
            diff_v.len(),
            sd_v.len(),
            sd1_v.len(),
            sd2_v.len(),
        ]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .unwrap_or(usize::MAX);
        if total > 100_000 {
            return Err(SessionError::runtime(
                198,
                "power parameter grid exceeds maximum size",
            ));
        }
        grid.reserve(total);
        // Black-box StataNow/SE 19.5 canonical Cartesian loop order: positional numlists
        // (`pos1 -> pos2`) outermost, then `alpha -> power/beta -> n -> n1 -> n2 -> nratio ->
        // diff -> sd -> sd1 -> sd2`.
        for &p1 in &pos1_v {
            for &p2 in &pos2_v {
                for &a in &alphas {
                    for &p in &p_v {
                        for &n in &n_v {
                            for &n1 in &n1_v {
                                for &n2 in &n2_v {
                                    for &nr in &nr_v {
                                        for &d in &diff_v {
                                            for &sd in &sd_v {
                                                for &sd1 in &sd1_v {
                                                    for &sd2 in &sd2_v {
                                                        grid.push(make_row(
                                                            a, p, n, n1, n2, nr, p1, p2, d, sd,
                                                            sd1, sd2,
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let multi = grid.len() > 1;
    for row in &mut grid {
        row.multi = multi;
    }
    let mut outputs: Vec<PowerRowOutput> = Vec::with_capacity(grid.len());
    for row_inp in &grid {
        match eval_power_row(row_inp) {
            Ok(out) => outputs.push(out),
            Err(err) if multi && err.rc() == 498 => outputs.push(power_missing_row(row_inp)),
            Err(err) => return Err(err),
        }
    }

    let first_cols = &outputs[0].table_cols;
    let n_rows = outputs.len();
    let n_cols = first_cols.len();
    let row_stripes: Vec<(String, String)> = (1..=n_rows)
        .map(|i| (String::new(), format!("r{i}")))
        .collect();
    let col_stripes: Vec<(String, String)> = first_cols
        .iter()
        .map(|&(name, _)| (String::new(), name.to_string()))
        .collect();
    let mut mat_vals = Vec::with_capacity(n_rows * n_cols);
    for out in &outputs {
        for &(_, v) in &out.table_cols {
            mat_vals.push(if v.is_finite() {
                MatrixCell::Finite(v)
            } else {
                MatrixCell::Missing(StataMissing::Dot)
            });
        }
    }
    let pss_table = StataMatrix::new(n_rows, n_cols, row_stripes, col_stripes, mat_vals);

    if let Some((ref fname, replace)) = saving_opt {
        use crate::dataset::{PackedCol, PackedDouble, StataDataset, StataVariable};
        let mut ds = StataDataset::with_obs(n_rows);
        for (c_idx, &(cname, _)) in first_cols.iter().enumerate() {
            let col: PackedCol<PackedDouble> = outputs
                .iter()
                .map(|o| {
                    let v = o.table_cols[c_idx].1;
                    if v.is_finite() {
                        PackedDouble::from_f64_lossy(v)
                    } else {
                        PackedDouble::MISSING_DOT
                    }
                })
                .collect();
            ds.add_variable(StataVariable::new(
                cname.to_string(),
                ColumnData::Double(col),
            ))?;
        }
        let expanded = crate::commands::graphics::expand_tilde_path(fname);
        let mut path = std::path::PathBuf::from(&expanded);
        if path.extension().is_none() {
            path.set_extension("dta");
        }
        if !path.is_absolute() {
            path = session.working_directory().join(path);
        }
        let resolved = session.authorize_path(&path, crate::session::PathAccess::Write)?;
        session.fs_write_dta(&ds, &resolved, replace)?;
    }

    if let Some(ref gsub) = graph_opt {
        // Choose x-axis = first varying parameter column, y-axis = power (or N if power fixed).
        let is_varying = |idx: usize| -> bool {
            let mut first: Option<f64> = None;
            for o in &outputs {
                let v = o.table_cols[idx].1;
                if v.is_finite() {
                    match first {
                        None => first = Some(v),
                        Some(f) if (v - f).abs() > 1e-12 => return true,
                        _ => {}
                    }
                }
            }
            false
        };
        let col_idx = |name: &str| first_cols.iter().position(|&(c, _)| c == name);
        let pwr_or_beta_idx = col_idx("power").or_else(|| col_idx("beta"));
        let x_idx = [
            "N", "N1", "N2", "delta", "m2", "ma", "p2", "pa", "diff", "sd", "alpha", "power",
            "beta",
        ]
        .into_iter()
        .filter_map(col_idx)
        .find(|&idx| is_varying(idx))
        .or_else(|| col_idx("N"))
        .unwrap_or(0);
        let y_idx = if let Some(p_idx) = pwr_or_beta_idx
            && p_idx != x_idx
            && is_varying(p_idx)
        {
            p_idx
        } else if let Some(n_idx) = col_idx("N")
            && n_idx != x_idx
        {
            n_idx
        } else {
            pwr_or_beta_idx.unwrap_or(0)
        };
        let points: Vec<(f64, f64)> = outputs
            .iter()
            .filter_map(|o| {
                let x = o.table_cols[x_idx].1;
                let y = o.table_cols[y_idx].1;
                (x.is_finite() && y.is_finite()).then_some((x, y))
            })
            .collect();
        let x_name = first_cols[x_idx].0.to_string();
        let y_name = first_cols[y_idx].0.to_string();
        crate::commands::graphics::record_power_graph(
            session,
            format!("power {}", rest.trim()),
            points,
            x_name,
            y_name,
            &format!("Estimated power ({sub})"),
            gsub,
        )?;
    }

    let last = outputs.last().expect("non-empty power grid");
    let r = session.r_returns_mut();
    r.clear();
    for &(k, v) in &last.r_macros {
        r.set_macro(k, v);
    }
    for &(k, v) in &last.r_scalars {
        if v.is_finite() {
            r.set_scalar(k, StataScalar::Float(v));
        }
    }
    r.set_matrix("pss_table", pss_table);

    if !notable && session.output_enabled() {
        if !multi && let Some(ref line) = last.summary_line {
            for part in line.split('\n') {
                session.write_output_line(part);
            }
        } else if multi {
            session.write_output_line(&format!(
                "power {sub}: {n_rows} scenarios evaluated (see r(pss_table))"
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// pwmean
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PwmeanMethod {
    Noadjust,
    Bonferroni,
    Sidak,
    Scheffe,
    Tukey,
    Snk,
    Duncan,
    Dunnett,
}

impl PwmeanMethod {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let lower = raw.trim().to_ascii_lowercase();
        if lower.is_empty() || opt_matches(&lower, "noadjust", 5) {
            Ok(Self::Noadjust)
        } else if opt_matches(&lower, "bonferroni", 4) {
            Ok(Self::Bonferroni)
        } else if opt_matches(&lower, "sidak", 3) {
            Ok(Self::Sidak)
        } else if opt_matches(&lower, "scheffe", 3) {
            Ok(Self::Scheffe)
        } else if opt_matches(&lower, "tukey", 3) {
            Ok(Self::Tukey)
        } else if lower == "snk" {
            Ok(Self::Snk)
        } else if opt_matches(&lower, "duncan", 4) {
            Ok(Self::Duncan)
        } else if opt_matches(&lower, "dunnett", 5) {
            Ok(Self::Dunnett)
        } else {
            Err(SessionError::runtime(
                198,
                format!("mcompare({raw}) invalid"),
            ))
        }
    }

    const fn method_name(self) -> &'static str {
        match self {
            Self::Noadjust => "noadjust",
            Self::Bonferroni => "bonferroni",
            Self::Sidak => "sidak",
            Self::Scheffe => "scheffe",
            Self::Tukey => "tukey",
            Self::Snk => "snk",
            Self::Duncan => "duncan",
            Self::Dunnett => "dunnett",
        }
    }

    const fn title(self) -> &'static str {
        match self {
            Self::Noadjust => "Unadjusted",
            Self::Bonferroni => "Bonferroni",
            Self::Sidak => "Sidak",
            Self::Scheffe => "Scheffe",
            Self::Tukey => "Tukey",
            Self::Snk => "SNK",
            Self::Duncan => "Duncan",
            Self::Dunnett => "Dunnett",
        }
    }
}

fn format_level_int(v: f64) -> String {
    if (v - v.round()).abs() < 1e-12 {
        format!("{}", v.round() as i64)
    } else {
        crate::session::format_macro_number(v)
    }
}

/// `pwmean varname [if] [in] [aw|fw|iw], over(varlist) [mcompare(...) cimeans effects cieffects
/// pveffects groups sort level(#) ...]`.
fn exec_pwmean(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut over_raw: Option<String> = None;
    let mut method = PwmeanMethod::Noadjust;
    let mut level = crate::runtime::ado_spine::confidence_level(session);

    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if lower == "over" {
            let a = arg
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "option over() required"))?;
            over_raw = Some(a.to_string());
        } else if opt_matches(&lower, "mcompare", 4) {
            let a = arg.unwrap_or("").trim();
            method = PwmeanMethod::parse(a)?;
        } else if crate::estimation::result::is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(arg)?;
        } else if matches!(
            lower.as_str(),
            "cimeans"
                | "effects"
                | "cieffects"
                | "pveffects"
                | "groups"
                | "sort"
                | "nofvlabel"
                | "nolstretch"
                | "noheader"
                | "notable"
                | "all"
        ) || opt_matches(&lower, "fvwrap", 6)
            || opt_matches(&lower, "fvwrapon", 8)
            || opt_matches(&lower, "cformat", 4)
            || opt_matches(&lower, "pformat", 4)
            || opt_matches(&lower, "sformat", 4)
            || opt_matches(&lower, "vsquish", 4)
        {
            // Display / reporting options accepted cleanly.
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.name),
            ));
        }
    }

    let over_spec = over_raw.ok_or_else(|| SessionError::runtime(198, "option over() required"))?;

    // Black-box Stata 19.5: `pwmean` does not allow weights (returns r(101)).
    let (main_no_wt, weight_spec) = crate::estimation::sample::extract_weight_clause(main)?;
    if weight_spec.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let weight_kind: Option<String> = None;
    let weight_expr: Option<String> = None;
    let main_clean = main_no_wt;

    let (var_raw, if_expr, in_range) = extract_if_in(&main_clean)?;
    let vars = resolve_varlist(session.dataset(), var_raw.trim(), false)?;
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if vars.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let yvar = vars[0].clone();
    let over_vars = resolve_varlist(session.dataset(), &over_spec, false)?;
    if over_vars.is_empty() {
        return Err(SessionError::runtime(198, "option over() required"));
    }
    require_numeric(session, std::slice::from_ref(&yvar))?;
    require_numeric(session, &over_vars)?;

    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();
    let weight_ast = match &weight_expr {
        Some(expr_src) => Some(crate::runtime::expr::parse_expr(expr_src)?),
        None => None,
    };

    // Collect (over_key_bits, y, w) across selected rows.
    #[derive(Clone)]
    struct GroupAcc {
        levels: Vec<f64>,
        sum_w: f64,
        sum_wy: f64,
        count: usize,
    }

    let mut groups_map: std::collections::BTreeMap<Vec<u64>, GroupAcc> =
        std::collections::BTreeMap::new();
    let mut raw_obs: Vec<(Vec<u64>, f64, f64)> = Vec::new();
    let mut sum_w_all = 0.0_f64;
    let mut count_all = 0usize;

    for (row, &on) in mask.iter().enumerate().take(n_obs) {
        if !on {
            continue;
        }
        let Some(yv) = finite(session, &yvar, row) else {
            continue;
        };
        let mut levels = Vec::with_capacity(over_vars.len());
        let mut key = Vec::with_capacity(over_vars.len());
        let mut missing_over = false;
        for ov in &over_vars {
            let Some(lv) = finite(session, ov, row) else {
                missing_over = true;
                break;
            };
            let norm = if lv == 0.0 { 0.0 } else { lv };
            // Sortable IEEE-754 key: flip sign bit for positive, all bits for negative.
            let bits = norm.to_bits();
            let ord_bits = if (bits >> 63) == 0 {
                bits ^ (1u64 << 63)
            } else {
                !bits
            };
            levels.push(norm);
            key.push(ord_bits);
        }
        if missing_over {
            continue;
        }
        let w = match &weight_ast {
            Some(ast) => match crate::runtime::expr::eval_expr(ast, session, Some(row))? {
                StataValue::Numeric(StataNum::Finite(v)) if v > 0.0 => {
                    if weight_kind.as_deref() == Some("fweight") && v.fract() != 0.0 {
                        return Err(SessionError::runtime(
                            401,
                            "may not use noninteger frequency weights",
                        ));
                    }
                    v
                }
                _ => continue,
            },
            None => 1.0,
        };
        sum_w_all += w;
        count_all += 1;
        raw_obs.push((key.clone(), yv, w));
        groups_map
            .entry(key)
            .and_modify(|acc| {
                acc.sum_w += w;
                acc.sum_wy += w * yv;
                acc.count += 1;
            })
            .or_insert(GroupAcc {
                levels,
                sum_w: w,
                sum_wy: w * yv,
                count: 1,
            });
    }

    let g_count = groups_map.len();
    if g_count < 2 {
        return Err(SessionError::runtime(
            2001,
            "insufficient groups for pairwise comparisons",
        ));
    }

    // Effective sample size scaling for aweights (sum of normalized weights = N_obs).
    let w_scale = if weight_kind.as_deref() == Some("aweight") && sum_w_all > 0.0 {
        (count_all as f64) / sum_w_all
    } else {
        1.0
    };

    let groups: Vec<GroupAcc> = groups_map.into_values().collect();
    let mut n_eff_vec: Vec<f64> = Vec::with_capacity(g_count);
    let mut mean_vec: Vec<f64> = Vec::with_capacity(g_count);
    let mut rss = 0.0_f64;
    let mut total_n_eff = 0.0_f64;

    // Recompute centered RSS directly from raw_obs for full floating-point precision.
    let mut key_to_idx: std::collections::HashMap<Vec<u64>, usize> =
        std::collections::HashMap::new();
    for (idx, g) in groups.iter().enumerate() {
        let key: Vec<u64> = g
            .levels
            .iter()
            .map(|&v| {
                let bits = v.to_bits();
                if (bits >> 63) == 0 {
                    bits ^ (1u64 << 63)
                } else {
                    !bits
                }
            })
            .collect();
        key_to_idx.insert(key, idx);
        let n_eff = g.sum_w * w_scale;
        let mean = g.sum_wy / g.sum_w;
        n_eff_vec.push(n_eff);
        mean_vec.push(mean);
        total_n_eff += n_eff;
    }
    for (key, yv, w) in &raw_obs {
        let idx = key_to_idx[key];
        let diff = *yv - mean_vec[idx];
        rss += (*w * w_scale) * diff * diff;
    }

    let df = total_n_eff - (g_count as f64);
    if df <= 0.0 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let mse = rss / df;

    let alpha = 1.0 - level / 100.0;
    let t_crit_mean = crate::runtime::expr_ext::eval_inv_t_tail_pub(df, alpha / 2.0)
        .unwrap_or(1.959_963_984_540_054);

    // Base level (minimum value) of each over variable for Stata factor-style stripes.
    let base_levels: Vec<f64> = (0..over_vars.len())
        .map(|d| {
            groups
                .iter()
                .map(|g| g.levels[d])
                .fold(f64::INFINITY, f64::min)
        })
        .collect();

    // Build `r(table)` (9 x G): group means.
    let row_names = ["b", "se", "t", "pvalue", "ll", "ul", "df", "crit", "eform"];
    let row_stripes: Vec<(String, String)> = row_names
        .iter()
        .map(|r| (String::new(), (*r).to_string()))
        .collect();

    let mut mean_col_stripes: Vec<(String, String)> = Vec::with_capacity(g_count);
    let mut mean_vals = vec![MatrixCell::Missing(StataMissing::Dot); 9 * g_count];
    for (j, g) in groups.iter().enumerate() {
        let mut parts = Vec::with_capacity(over_vars.len());
        for (d, ov) in over_vars.iter().enumerate() {
            let lv = g.levels[d];
            let s = format_level_int(lv);
            let is_base = (lv - base_levels[d]).abs() == 0.0;
            if is_base && j == 0 {
                parts.push(format!("{s}bn.{ov}"));
            } else {
                parts.push(format!("{s}.{ov}"));
            }
        }
        mean_col_stripes.push((String::new(), parts.join("#")));
        let b = mean_vec[j];
        let se = (mse / n_eff_vec[j]).sqrt();
        let t = if se > 0.0 { b / se } else { f64::NAN };
        let p = if t.is_finite() {
            crate::estimation::result::two_sided_tail(t, Some(df))
        } else {
            f64::NAN
        };
        let ll = b - t_crit_mean * se;
        let ul = b + t_crit_mean * se;
        let col_vals = [b, se, t, p, ll, ul, df, t_crit_mean, 0.0];
        for (r_idx, &v) in col_vals.iter().enumerate() {
            mean_vals[r_idx * g_count + j] = if v.is_finite() {
                MatrixCell::Finite(v)
            } else {
                MatrixCell::Missing(StataMissing::Dot)
            };
        }
    }

    // Build list of pairwise comparisons `(j, i)` where `j > i` (for Dunnett, only `i == 0`).
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    if method == PwmeanMethod::Dunnett {
        for j in 1..g_count {
            pairs.push((j, 0));
        }
    } else {
        for i in 0..g_count {
            for j in (i + 1)..g_count {
                pairs.push((j, i));
            }
        }
    }
    let m_pairs = pairs.len();
    // Black-box Stata 19.5: `pwmean, mcompare(dunnett)` uses the balanced equal-correlation
    // Dunnett distribution (rho = 0.5) even when group sizes are unbalanced.
    let with_control = Compared::WithControl(g_count - 1);

    // Rank order of group means for SNK / Duncan step-down spans.
    let mut rank_order: Vec<usize> = (0..g_count).collect();
    rank_order.sort_by(|&a, &b| mean_vec[a].total_cmp(&mean_vec[b]));
    let mut rank_of = vec![0usize; g_count];
    for (r, &g_idx) in rank_order.iter().enumerate() {
        rank_of[g_idx] = r;
    }

    let threads = session.processors();
    let largest_difference = || LargestDifference::new(df, threads);
    let crit_vs_common: f64 = match method {
        PwmeanMethod::Noadjust => t_crit_mean,
        PwmeanMethod::Bonferroni => {
            crate::runtime::expr_ext::eval_inv_t_tail_pub(df, alpha / (2.0 * m_pairs as f64))
                .unwrap_or(t_crit_mean)
        }
        PwmeanMethod::Sidak => {
            let adj_alpha = 1.0 - (1.0 - alpha).powf(1.0 / (m_pairs as f64));
            crate::runtime::expr_ext::eval_inv_t_tail_pub(df, adj_alpha / 2.0)
                .unwrap_or(t_crit_mean)
        }
        PwmeanMethod::Scheffe => {
            let d1 = (g_count - 1) as f64;
            let f_crit =
                crate::runtime::expr_ext::eval_inv_f_tail_pub(d1, df, alpha).unwrap_or(1.0);
            (d1 * f_crit).sqrt()
        }
        PwmeanMethod::Tukey => {
            largest_difference().critical_value(Compared::Pairs(g_count), 1.0 - alpha)
        }
        PwmeanMethod::Dunnett => largest_difference().critical_value(with_control, 1.0 - alpha),
        PwmeanMethod::Snk | PwmeanMethod::Duncan => f64::NAN,
    };

    let difference = |&(j, i): &(usize, usize)| {
        let diff = mean_vec[j] - mean_vec[i];
        let se = (mse * (1.0 / n_eff_vec[j] + 1.0 / n_eff_vec[i])).sqrt();
        let t = if se > 0.0 { diff / se } else { f64::NAN };
        (diff, se, t)
    };
    let span_of = |&(j, i): &(usize, usize)| (rank_of[j].abs_diff(rank_of[i]) + 1).max(2);

    // The probabilities that are integrals, of all pairs with a finite `t`, and for SNK and Duncan
    // the critical value of each span.
    let is_by_span = matches!(method, PwmeanMethod::Snk | PwmeanMethod::Duncan);
    let compared_as = |pair: &(usize, usize)| match method {
        PwmeanMethod::Dunnett => with_control,
        _ if is_by_span => Compared::Pairs(span_of(pair)),
        _ => Compared::Pairs(g_count),
    };
    let mut integrals = Vec::new();
    let mut span_crits = std::collections::BTreeMap::new();
    if is_by_span || matches!(method, PwmeanMethod::Tukey | PwmeanMethod::Dunnett) {
        let tested = pairs.iter().map(|pair| (pair, difference(pair).2.abs()));
        let tested: Vec<_> = tested.filter(|(_, t)| t.is_finite()).collect();
        let asked: Vec<_> = tested.iter().map(|(p, t)| (compared_as(p), *t)).collect();
        integrals = largest_difference().probabilities(&asked);
        if is_by_span {
            let spans = tested.iter().map(|(pair, _)| span_of(pair));
            let spans: std::collections::BTreeSet<usize> = spans.collect();
            let level_of = |span: usize| match method {
                PwmeanMethod::Snk => 1.0 - alpha,
                _ => 1.0 - (1.0 - (1.0 - alpha).powi((span - 1) as i32)),
            };
            let asked = spans.iter().map(|&k| (Compared::Pairs(k), level_of(k)));
            let crits = largest_difference().critical_values(&asked.collect::<Vec<_>>());
            span_crits = spans.into_iter().zip(crits).collect();
        }
    }
    let mut integrals = integrals.into_iter();

    let mut vs_col_stripes: Vec<(String, String)> = Vec::with_capacity(m_pairs);
    let mut vs_vals = vec![MatrixCell::Missing(StataMissing::Dot); 9 * m_pairs];
    let mut seen_base_vs = vec![false; over_vars.len()];

    for (col_idx, &(j, i)) in pairs.iter().enumerate() {
        let mut parts = Vec::with_capacity(over_vars.len());
        for (d, ov) in over_vars.iter().enumerate() {
            let lj = groups[j].levels[d];
            let li = groups[i].levels[d];
            let sj = format_level_int(lj);
            let si = format_level_int(li);
            let is_base = (li - base_levels[d]).abs() == 0.0;
            if is_base && !seen_base_vs[d] {
                seen_base_vs[d] = true;
                parts.push(format!("{sj}vs{si}bn.{ov}"));
            } else {
                parts.push(format!("{sj}vs{si}.{ov}"));
            }
        }
        vs_col_stripes.push((String::new(), parts.join("#")));

        let (diff, se, t) = difference(&(j, i));
        let mut integral = || integrals.next().expect("one for each finite t");

        let (p, crit) = if !t.is_finite() {
            (f64::NAN, crit_vs_common)
        } else {
            match method {
                PwmeanMethod::Noadjust => (
                    crate::estimation::result::two_sided_tail(t, Some(df)),
                    crit_vs_common,
                ),
                PwmeanMethod::Bonferroni => {
                    let p0 = crate::estimation::result::two_sided_tail(t, Some(df));
                    ((p0 * (m_pairs as f64)).min(1.0), crit_vs_common)
                }
                PwmeanMethod::Sidak => {
                    let p0 = crate::estimation::result::two_sided_tail(t, Some(df));
                    let ps = 1.0 - (1.0 - p0).powi(m_pairs as i32);
                    (ps.clamp(0.0, 1.0), crit_vs_common)
                }
                PwmeanMethod::Scheffe => {
                    let d1 = (g_count - 1) as f64;
                    let f_stat = (t * t) / d1;
                    let ps = crate::estimation::ml_common::f_tail(d1, df, f_stat);
                    (ps.clamp(0.0, 1.0), crit_vs_common)
                }
                PwmeanMethod::Tukey => {
                    let pt = 1.0 - integral();
                    (pt.clamp(0.0, 1.0), crit_vs_common)
                }
                PwmeanMethod::Dunnett => {
                    let pd = 1.0 - integral();
                    (pd.clamp(0.0, 1.0), crit_vs_common)
                }
                PwmeanMethod::Snk => {
                    let ps = 1.0 - integral();
                    (ps.clamp(0.0, 1.0), span_crits[&span_of(&(j, i))])
                }
                PwmeanMethod::Duncan => {
                    let span = span_of(&(j, i));
                    let p0 = 1.0 - integral();
                    let pd = 1.0 - (1.0 - p0).powf(1.0 / ((span - 1) as f64));
                    (pd.clamp(0.0, 1.0), span_crits[&span])
                }
            }
        };
        let ll = diff - crit * se;
        let ul = diff + crit * se;
        let col_vals = [diff, se, t, p, ll, ul, df, crit, 0.0];
        for (r_idx, &v) in col_vals.iter().enumerate() {
            vs_vals[r_idx * m_pairs + col_idx] = if v.is_finite() {
                MatrixCell::Finite(v)
            } else {
                MatrixCell::Missing(StataMissing::Dot)
            };
        }
    }

    let table_vs = StataMatrix::new(9, m_pairs, row_stripes.clone(), vs_col_stripes, vs_vals);
    let table_means = StataMatrix::new(9, g_count, row_stripes, mean_col_stripes, mean_vals);
    let k_groups = StataMatrix::new(
        1,
        1,
        vec![(String::new(), "r1".to_string())],
        vec![(String::new(), over_vars.join("#"))],
        vec![MatrixCell::Finite(g_count as f64)],
    );

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("level", StataScalar::from_f64(level));
    r.set_scalar("k_eform", StataScalar::Float(0.0));
    r.set_macro("mcmethod_vs", method.method_name());
    r.set_macro("mctitle_vs", method.title());
    r.set_macro("mcmethod", "noadjust");
    r.set_macro("mctitle", "Unadjusted");
    r.set_macro("citype", "normal");
    r.set_macro("isloco", "0");
    r.set_matrix("table_vs", table_vs);
    r.set_matrix("table", table_means);
    r.set_matrix("k_groups", k_groups);

    session.write_output_line(&format!(
        "Pairwise comparisons of means with equal variances ({}, over({}), {})",
        yvar,
        over_vars.join(" "),
        method.title()
    ));
    Ok(())
}

// =============================================================================================
// Robvar, tabi, ztesti, sktest
// =============================================================================================

/// `robvar varname [if] [in], by(groupvar)`: Levene's robust test statistic (`W0` mean, `W50`
/// Brown-Forsythe median, `W10` 10% trimmed mean) for equality of variances.
fn exec_robvar(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_var_raw: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "by" {
            let a = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("by() requires a group variable"))?;
            by_var_raw = Some(a.to_string());
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.name),
            ));
        }
    }
    let by_raw = by_var_raw.ok_or_else(|| SessionError::syntax("option by() required"))?;
    let (var_raw, if_expr, in_range) = extract_if_in(main)?;
    let yvars = resolve_varlist(session.dataset(), &var_raw, false)?;
    if yvars.len() != 1 {
        return Err(SessionError::runtime(
            if yvars.is_empty() { 100 } else { 103 },
            "robvar requires a single numeric variable",
        ));
    }
    let yvar = &yvars[0];
    require_numeric(session, &yvars)?;
    let by_vars = resolve_varlist(session.dataset(), &by_raw, false)?;
    if by_vars.len() != 1 {
        return Err(SessionError::runtime(
            103,
            "by() requires a single group variable",
        ));
    }
    let byvar = &by_vars[0];
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;

    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    enum GroupKey {
        Num(u64),
        Str(String),
    }
    let mut groups: std::collections::BTreeMap<GroupKey, Vec<f64>> =
        std::collections::BTreeMap::new();
    for (row, &on) in mask.iter().enumerate() {
        if !on {
            continue;
        }
        let Some(yv) = finite(session, yvar, row) else {
            continue;
        };
        let key = match session
            .dataset()
            .variable(byvar)
            .and_then(|v| v.data().get(row))
        {
            Some(StataValue::Numeric(StataNum::Finite(g))) => {
                let norm = if g == 0.0 { 0.0 } else { g };
                let bits = norm.to_bits();
                let ord = if (bits & (1u64 << 63)) != 0 {
                    !bits
                } else {
                    bits ^ (1u64 << 63)
                };
                GroupKey::Num(ord)
            }
            Some(StataValue::Str(s)) if !s.is_empty() => GroupKey::Str(s),
            Some(StataValue::StrBytes(b)) if !b.is_empty() => {
                GroupKey::Str(crate::byte_text::bytes_to_text(&b).into_owned())
            }
            Some(StataValue::StrL(l)) if !l.as_bytes().is_empty() => {
                GroupKey::Str(crate::byte_text::bytes_to_text(l.as_bytes()).into_owned())
            }
            _ => continue,
        };
        groups.entry(key).or_default().push(yv);
    }
    let k = groups.len();
    let n_total: usize = groups.values().map(Vec::len).sum();
    if n_total == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let levene_w = |groups: &std::collections::BTreeMap<GroupKey, Vec<f64>>,
                    center_fn: fn(&[f64]) -> f64|
     -> (Option<f64>, Option<f64>) {
        if k < 2 || n_total <= k {
            return (None, None);
        }
        let mut z_groups: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut z_sum_all = 0.0;
        for vals in groups.values() {
            let mut sorted = vals.clone();
            sorted.sort_by(f64::total_cmp);
            let c = center_fn(&sorted);
            let zs: Vec<f64> = sorted.iter().map(|&v| (v - c).abs()).collect();
            z_sum_all += zs.iter().sum::<f64>();
            z_groups.push(zs);
        }
        let z_bar = z_sum_all / n_total as f64;
        let mut num = 0.0;
        let mut den = 0.0;
        for zs in &z_groups {
            let ni = zs.len() as f64;
            let zi_bar = zs.iter().sum::<f64>() / ni;
            num += ni * (zi_bar - z_bar).powi(2);
            den += zs.iter().map(|&z| (z - zi_bar).powi(2)).sum::<f64>();
        }
        let df1 = (k - 1) as f64;
        let df2 = (n_total - k) as f64;
        if den <= 0.0 {
            return (None, None);
        }
        let w = (df2 / df1) * (num / den);
        let p = crate::estimation::ml_common::f_tail(df1, df2, w);
        (Some(w), Some(p))
    };

    fn mean_sorted(s: &[f64]) -> f64 {
        s.iter().sum::<f64>() / s.len() as f64
    }
    fn median_sorted(s: &[f64]) -> f64 {
        let n = s.len();
        if n % 2 == 1 {
            s[n / 2]
        } else {
            0.5 * (s[n / 2 - 1] + s[n / 2])
        }
    }
    fn trim10_sorted(s: &[f64]) -> f64 {
        let n = s.len();
        if n == 0 {
            return f64::NAN;
        }
        let detail_pct = |p: f64| -> f64 {
            let pos = n as f64 * p / 100.0;
            let i = pos.floor();
            let idx = i as usize;
            if idx == 0 {
                s[0]
            } else if idx >= n {
                s[n - 1]
            } else if pos > i {
                s[idx]
            } else {
                0.5 * (s[idx - 1] + s[idx])
            }
        };
        let p10 = detail_pct(10.0);
        let p90 = detail_pct(90.0);
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &v in s {
            if v >= p10 && v <= p90 {
                sum += v;
                cnt += 1;
            }
        }
        if cnt == 0 {
            mean_sorted(s)
        } else {
            sum / cnt as f64
        }
    }

    let (w0, p0) = levene_w(&groups, mean_sorted);
    let (w50, p50) = levene_w(&groups, median_sorted);
    let (w10, p10) = levene_w(&groups, trim10_sorted);

    let to_scalar = |val: Option<f64>| match val {
        Some(v) if v.is_finite() => StataScalar::from_f64(v),
        _ => StataScalar::Missing(StataMissing::Dot),
    };
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(n_total as f64));
    r.set_scalar("df_1", StataScalar::from_f64((k.saturating_sub(1)) as f64));
    r.set_scalar(
        "df_2",
        StataScalar::from_f64((n_total.saturating_sub(k)) as f64),
    );
    r.set_scalar("w0", to_scalar(w0));
    r.set_scalar("p_w0", to_scalar(p0));
    r.set_scalar("w50", to_scalar(w50));
    r.set_scalar("p_w50", to_scalar(p50));
    r.set_scalar("w10", to_scalar(w10));
    r.set_scalar("p_w10", to_scalar(p10));
    session.write_output_line(&format!(
        "Levene's robust test (robvar {yvar}, by({byvar})): N={n_total} df=({}, {})",
        k.saturating_sub(1),
        n_total.saturating_sub(k)
    ));
    Ok(())
}

/// `ztesti`: one-sample (`#obs #mean #sd #val`) and two-sample (`#obs1 #mean1 #sd1 #obs2 #mean2 #sd2`)
/// immediate z-test.
fn exec_ztesti(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if crate::estimation::result::is_level_option(&l) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if l == "xname" || l == "yname" {
            // Label display options.
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    let nums: Vec<f64> = main
        .split_whitespace()
        .map(|t| {
            t.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| SessionError::syntax(format!("ztesti: invalid number `{t}`")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if nums.len() != 4 && nums.len() != 6 {
        return Err(SessionError::runtime(
            198,
            "ztesti requires 4 (one-sample) or 6 (two-sample) numeric arguments",
        ));
    }
    let n1 = nums[0];
    let m1 = nums[1];
    let sd1 = nums[2];
    if n1 <= 0.0 || sd1 <= 0.0 {
        return Err(SessionError::runtime(
            198,
            "ztesti: n and sd must be positive",
        ));
    }
    let std_norm = statrs::distribution::Normal::standard();
    let z_crit = statrs::distribution::ContinuousCDF::inverse_cdf(&std_norm, 0.5 + level / 200.0);
    let se1 = sd1 / n1.sqrt();
    let lb1 = m1 - z_crit * se1;
    let ub1 = m1 + z_crit * se1;

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("level", StataScalar::from_f64(level));
    r.set_scalar("N_1", StataScalar::from_f64(n1));
    r.set_scalar("mu_1", StataScalar::from_f64(m1));
    r.set_scalar("sd_1", StataScalar::from_f64(sd1));

    let (se, z) = if nums.len() == 4 {
        let val = nums[3];
        let z = (m1 - val) / se1;
        r.set_scalar("N", StataScalar::from_f64(n1));
        r.set_scalar("mu", StataScalar::from_f64(m1));
        r.set_scalar("sd", StataScalar::from_f64(sd1));
        r.set_scalar("lb", StataScalar::from_f64(lb1));
        r.set_scalar("ub", StataScalar::from_f64(ub1));
        (se1, z)
    } else {
        let n2 = nums[3];
        let m2 = nums[4];
        let sd2 = nums[5];
        if n2 <= 0.0 || sd2 <= 0.0 {
            return Err(SessionError::runtime(
                198,
                "ztesti: n and sd must be positive",
            ));
        }
        let se2 = sd2 / n2.sqrt();
        let lb2 = m2 - z_crit * se2;
        let ub2 = m2 + z_crit * se2;
        let mu_diff = m1 - m2;
        let se_diff = (sd1 * sd1 / n1 + sd2 * sd2 / n2).sqrt();
        let lb_diff = mu_diff - z_crit * se_diff;
        let ub_diff = mu_diff + z_crit * se_diff;
        let z = mu_diff / se_diff;

        r.set_scalar("N_2", StataScalar::from_f64(n2));
        r.set_scalar("mu_2", StataScalar::from_f64(m2));
        r.set_scalar("sd_2", StataScalar::from_f64(sd2));
        r.set_scalar("N1", StataScalar::from_f64(n1));
        r.set_scalar("N2", StataScalar::from_f64(n2));
        r.set_scalar("mu1", StataScalar::from_f64(m1));
        r.set_scalar("mu2", StataScalar::from_f64(m2));
        r.set_scalar("sd1", StataScalar::from_f64(sd1));
        r.set_scalar("sd2", StataScalar::from_f64(sd2));
        r.set_scalar("se1", StataScalar::from_f64(se1));
        r.set_scalar("se2", StataScalar::from_f64(se2));
        r.set_scalar("lb1", StataScalar::from_f64(lb1));
        r.set_scalar("ub1", StataScalar::from_f64(ub1));
        r.set_scalar("lb2", StataScalar::from_f64(lb2));
        r.set_scalar("ub2", StataScalar::from_f64(ub2));
        r.set_scalar("mu_diff", StataScalar::from_f64(mu_diff));
        r.set_scalar("se_diff", StataScalar::from_f64(se_diff));
        r.set_scalar("lb_diff", StataScalar::from_f64(lb_diff));
        r.set_scalar("ub_diff", StataScalar::from_f64(ub_diff));
        (se_diff, z)
    };
    let p_l = statrs::distribution::ContinuousCDF::cdf(&std_norm, z);
    let p_u = statrs::distribution::ContinuousCDF::cdf(&std_norm, -z);
    let p = (2.0 * statrs::distribution::ContinuousCDF::cdf(&std_norm, -z.abs())).min(1.0);
    r.set_scalar("se", StataScalar::from_f64(se));
    r.set_scalar("z", StataScalar::from_f64(z));
    r.set_scalar("p", StataScalar::from_f64(p));
    r.set_scalar("p_l", StataScalar::from_f64(p_l));
    r.set_scalar("p_u", StataScalar::from_f64(p_u));
    session.write_output_line(&format!("z = {z:.4}, Pr(|Z| > |z|) = {p:.4}"));
    Ok(())
}

/// `sktest varlist [if] [in] [aw|fw] [, noadjust]`: D'Agostino-Belanger-D'Agostino (1990)
/// skewness & kurtosis normality test with Royston (1991) finite-sample adjustment.
fn exec_sktest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use crate::commands::data_glue::weight_values;
    use crate::estimation::sample::{WeightKind, extract_weight_clause};
    use statrs::distribution::{ContinuousCDF, Normal};
    let std_norm = Normal::standard();
    let normal_cdf = |x: f64| -> f64 { std_norm.cdf(x) };
    let inv_normal_cdf = |p: f64| -> f64 { std_norm.inverse_cdf(p) };

    let (main, opts_raw) = split_options(rest);
    let mut noadjust = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_matches(&l, "noadjust", 5) && opt.arg.is_none() {
            noadjust = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    let (body, weight_spec) = extract_weight_clause(main)?;
    if let Some(ref ws) = weight_spec
        && matches!(ws.kind, WeightKind::Probability | WeightKind::Importance)
    {
        return Err(SessionError::runtime(
            101,
            "weight type not allowed on sktest",
        ));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = resolve_varlist_as_listed(session.dataset(), &varlist_raw, false)?;
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = weight_values(
        session,
        weight_spec.as_ref(),
        &[WeightKind::Frequency, WeightKind::Analytic],
    )?;
    let is_fw = weight_spec
        .as_ref()
        .is_some_and(|w| matches!(w.kind, WeightKind::Frequency));

    // Per-variable row: (name, N, p_skew, p_kurt, chi2, p_chi2).
    struct SktestRow {
        name: String,
        n: f64,
        p_skew: Option<f64>,
        p_kurt: Option<f64>,
        chi2: Option<f64>,
        p_chi2: Option<f64>,
    }
    let mut rows_out: Vec<SktestRow> = Vec::with_capacity(vars.len());
    for vname in &vars {
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for row in selection.rows() {
            let Some(xv) = finite(session, vname, row) else {
                continue;
            };
            let w = match &weights {
                Some(wv) => match wv[row] {
                    Some(w) if w > 0.0 => w,
                    _ => continue,
                },
                None => 1.0,
            };
            pts.push((xv, w));
        }
        let w_sum: f64 = pts.iter().map(|(_, w)| *w).sum();
        let n = if is_fw { w_sum } else { pts.len() as f64 };
        let (p_skew_opt, p_kurt_opt, chi2_opt, p_chi2_opt) = if n >= 8.0 && w_sum > 0.0 {
            let mean = pts.iter().map(|(x, w)| x * w).sum::<f64>() / w_sum;
            let m2 = pts.iter().map(|(x, w)| w * (x - mean).powi(2)).sum::<f64>() / w_sum;
            if m2 > 0.0 {
                let m3 = pts.iter().map(|(x, w)| w * (x - mean).powi(3)).sum::<f64>() / w_sum;
                let m4 = pts.iter().map(|(x, w)| w * (x - mean).powi(4)).sum::<f64>() / w_sum;
                let g1 = m3 / m2.powf(1.5);
                let b2 = m4 / (m2 * m2);

                // D'Agostino (1970) skewness normal variate Z1.
                let y = g1 * (((n + 1.0) * (n + 3.0)) / (6.0 * (n - 2.0))).sqrt();
                let beta2 = (3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0))
                    / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
                let w2 = -1.0 + (2.0 * (beta2 - 1.0)).sqrt();
                let delta = 1.0 / (0.5 * w2.ln()).sqrt();
                let alpha = (2.0 / (w2 - 1.0)).sqrt();
                let ya = y / alpha;
                let z1 = delta * (ya + (ya * ya + 1.0).sqrt()).ln();
                let p_skew = (2.0 * normal_cdf(-z1.abs())).clamp(0.0, 1.0);

                // Anscombe-Glynn (1983) kurtosis normal variate Z2.
                // Black-box Stata 19.5: when `inner <= 0` (strongly platykurtic / flat data),
                // the cube root in Stata's real-power formula is undefined -> missing `p_kurt`,
                // `chi2`, and `p_chi2` while `p_skew` remains finite.
                let eb2 = 3.0 * (n - 1.0) / (n + 1.0);
                let vb2 = (24.0 * n * (n - 2.0) * (n - 3.0))
                    / ((n + 1.0).powi(2) * (n + 3.0) * (n + 5.0));
                let xk = (b2 - eb2) / vb2.sqrt();
                let sb1 = (6.0 * (n * n - 5.0 * n + 2.0)) / ((n + 7.0) * (n + 9.0))
                    * ((6.0 * (n + 3.0) * (n + 5.0)) / (n * (n - 2.0) * (n - 3.0))).sqrt();
                let a = 6.0 + (8.0 / sb1) * (2.0 / sb1 + (1.0 + 4.0 / (sb1 * sb1)).sqrt());
                let denom = 1.0 + xk * (2.0 / (a - 4.0)).sqrt();
                let inner = (1.0 - 2.0 / a) / denom;
                if denom > 0.0 && inner > 0.0 && inner.is_finite() {
                    let cbrt = inner.cbrt();
                    let z2 = ((1.0 - 2.0 / (9.0 * a)) - cbrt) / (2.0 / (9.0 * a)).sqrt();
                    let p_kurt = (2.0 * normal_cdf(-z2.abs())).clamp(0.0, 1.0);
                    let k2 = z1 * z1 + z2 * z2;
                    let p_unadj = (-0.5 * k2).exp().clamp(0.0, 1.0);
                    let (chi2_v, p_chi2_v) = if noadjust {
                        (Some(k2), Some(p_unadj))
                    } else if p_unadj < f64::MIN_POSITIVE {
                        // Black-box Stata 19.5: `invnormal(exp(-k2/2))` returns missing for
                        // subnormal/underflowed `p_unadj < 2.225e-308`.
                        (None, None)
                    } else {
                        let zc = -inv_normal_cdf(p_unadj);
                        // Royston (1991) adjustment applies only for `zc >= -1` (`p_unadj <= normal(1)`).
                        if zc < -1.0 {
                            (Some(k2), Some(p_unadj))
                        } else {
                            let ln_n = n.ln();
                            let zt = 0.55 * n.powf(0.2) - 0.21;
                            let a1 = (-5.0 + 3.46 * ln_n) * (-1.37 * ln_n).exp();
                            let b1 = 1.0 + (0.854 - 0.148 * ln_n) * (-0.55 * ln_n).exp();
                            let b2_r = 2.13 / (1.0 - 2.37 * ln_n);
                            let a2 = a1 - b2_r * zt;
                            let b2_c = b2_r + b1;
                            let z_adj = if zc < zt {
                                a1 + b1 * zc
                            } else {
                                a2 + b2_c * zc
                            };
                            let p_adj = normal_cdf(-z_adj);
                            if p_adj <= 0.0 || !p_adj.is_finite() {
                                (None, None)
                            } else {
                                let chi2_adj = (-2.0 * p_adj.ln()).max(0.0);
                                (Some(chi2_adj), Some(p_adj.clamp(0.0, 1.0)))
                            }
                        }
                    };
                    (Some(p_skew), Some(p_kurt), chi2_v, p_chi2_v)
                } else {
                    (Some(p_skew), None, None, None)
                }
            } else {
                (None, None, None, None)
            }
        } else {
            (None, None, None, None)
        };
        let fmt_opt = |v: Option<f64>, dec: usize| match v {
            Some(x) if x.is_finite() => format!("{x:.dec$}"),
            _ => ".".to_string(),
        };
        session.write_output_line(&format!(
            "{:>12} | {:>6.0}  Pr(skew)={}  Pr(kurt)={}  chi2={}  Pr>chi2={}",
            abbrev(vname, 12),
            n,
            fmt_opt(p_skew_opt, 4),
            fmt_opt(p_kurt_opt, 4),
            fmt_opt(chi2_opt, 2),
            fmt_opt(p_chi2_opt, 4),
        ));
        rows_out.push(SktestRow {
            name: vname.clone(),
            n,
            p_skew: p_skew_opt,
            p_kurt: p_kurt_opt,
            chi2: chi2_opt,
            p_chi2: p_chi2_opt,
        });
    }

    let n_vars = rows_out.len();
    let row_stripes: Vec<(String, String)> = rows_out
        .iter()
        .map(|row| (String::new(), row.name.clone()))
        .collect();
    let table_cols: Vec<(String, String)> = ["N", "p_skew", "p_kurt", "chi2", "p_chi2"]
        .into_iter()
        .map(|s| (String::new(), s.to_string()))
        .collect();
    let utest_cols: Vec<(String, String)> = ["P_skew", "P_kurt", "chi2", "P_chi2"]
        .into_iter()
        .map(|s| (String::new(), s.to_string()))
        .collect();
    let cell_of = |v: Option<f64>| match v {
        Some(x) if x.is_finite() => MatrixCell::Finite(x),
        _ => MatrixCell::Missing(StataMissing::Dot),
    };
    let mut table_vals = Vec::with_capacity(n_vars * 5);
    let mut utest_vals = Vec::with_capacity(n_vars * 4);
    for row in &rows_out {
        table_vals.push(MatrixCell::Finite(row.n));
        for v in [row.p_skew, row.p_kurt, row.chi2, row.p_chi2] {
            table_vals.push(cell_of(v));
            utest_vals.push(cell_of(v));
        }
    }
    let table_mat = StataMatrix::new(n_vars, 5, row_stripes.clone(), table_cols, table_vals);
    let utest_mat = StataMatrix::new(n_vars, 4, row_stripes, utest_cols, utest_vals);

    let sc_of = |v: Option<f64>| match v {
        Some(x) if x.is_finite() => StataScalar::from_f64(x),
        _ => StataScalar::Missing(StataMissing::Dot),
    };
    let r = session.r_returns_mut();
    r.clear();
    if let Some(row) = rows_out.last() {
        r.set_scalar("N", StataScalar::from_f64(row.n));
        r.set_scalar("P_skew", sc_of(row.p_skew));
        r.set_scalar("p_skew", sc_of(row.p_skew));
        r.set_scalar("P_kurt", sc_of(row.p_kurt));
        r.set_scalar("p_kurt", sc_of(row.p_kurt));
        r.set_scalar("chi2", sc_of(row.chi2));
        r.set_scalar("P_chi2", sc_of(row.p_chi2));
        r.set_scalar("p_chi2", sc_of(row.p_chi2));
    }
    r.set_matrix("table", table_mat);
    r.set_matrix("Utest", utest_mat);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Epidemiologic 2x2 tables: cci, csi, cc, cs
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpiOrCi {
    Exact,
    Cornfield,
    Woolf,
    TestBased,
}

fn parse_epi_immediate_counts(main: &str) -> Result<(f64, f64, f64, f64), SessionError> {
    let toks: Vec<&str> = main.split_whitespace().collect();
    if toks.len() < 4 {
        return Err(SessionError::runtime(
            102,
            "too few arguments; 4 nonnegative integers required",
        ));
    }
    if toks.len() > 4 {
        return Err(SessionError::runtime(
            103,
            "too many arguments; 4 nonnegative integers required",
        ));
    }
    let mut vals = [0.0_f64; 4];
    for (idx, &tok) in toks.iter().enumerate() {
        // Black-box StataNow/SE 19.5: `cci`/`csi` require nonnegative decimal integer literals;
        // scientific notation / decimals return `r(7)`, negatives return `r(498)`, and `> i32::MAX`
        // is rejected with `r(19)` only by exact-CI `cci` (not `csi` or non-exact `cci`).
        let (neg, digits) = if let Some(rest) = tok.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = tok.strip_prefix('+') {
            (false, rest)
        } else {
            (false, tok)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(SessionError::runtime(
                7,
                format!("'{tok}' found where integer expected"),
            ));
        }
        if neg && digits.bytes().any(|b| b != b'0') {
            return Err(SessionError::runtime(
                498,
                "negative numbers not allowed in epidemiologic table",
            ));
        }
        let v: f64 = digits
            .parse()
            .map_err(|_| SessionError::runtime(19, format!("'{tok}' too large")))?;
        if !v.is_finite() {
            return Err(SessionError::runtime(19, format!("'{tok}' too large")));
        }
        vals[idx] = v;
    }
    Ok((vals[0], vals[1], vals[2], vals[3]))
}

/// Exact Fisher 2-sided and 1-sided p-values for a 2x2 table `(a, b, c, d)` in O(1) memory,
/// walking outward from the hypergeometric mode via exact multiplicative recurrences to avoid
/// `ln_gamma` cancellation on large counts.
fn fisher_exact_p(a: f64, b: f64, c: f64, d: f64) -> (Option<f64>, Option<f64>) {
    const MAX_EXACT_INT: f64 = (1u64 << 52) as f64;
    if [a, b, c, d]
        .iter()
        .any(|&v| !(0.0..=MAX_EXACT_INT).contains(&v))
    {
        return (None, None);
    }
    let (au, bu, cu, du) = (a as u128, b as u128, c as u128, d as u128);
    let m1 = au + bu;
    let m0 = cu + du;
    let n1 = au + cu;
    let n0 = bu + du;
    let n_tot = m1 + m0;
    if m1 == 0 || m0 == 0 || n1 == 0 || n0 == 0 {
        return (None, None);
    }
    let lo_k = n1.saturating_sub(m0);
    let hi_k = m1.min(n1);
    if hi_k - lo_k > 200_000 {
        return (None, None);
    }
    let k_mode = (((m1 + 1) * (n1 + 1)) / (n_tot + 2)).clamp(lo_k, hi_k);
    let upper = au * du >= bu * cu;

    // Pass 1: total probability weight, observed weight, and 1-sided tail weight.
    let mut total = 1.0_f64;
    let mut r_obs = if au == k_mode { 1.0 } else { 0.0 };
    let mut p1_num = if (upper && k_mode >= au) || (!upper && k_mode <= au) {
        1.0
    } else {
        0.0
    };
    let mut r = 1.0_f64;
    for k in (k_mode + 1)..=hi_k {
        let num = ((m1 - k + 1) as f64) * ((n1 - k + 1) as f64);
        let den = (k as f64) * ((m0 + k - n1) as f64);
        r *= num / den;
        if k == au {
            r_obs = r;
        }
        total += r;
        if (upper && k >= au) || (!upper && k <= au) {
            p1_num += r;
        }
        if r == 0.0 {
            break;
        }
    }
    let mut r = 1.0_f64;
    for k in (lo_k..k_mode).rev() {
        let num = ((k + 1) as f64) * ((m0 + k + 1 - n1) as f64);
        let den = ((m1 - k) as f64) * ((n1 - k) as f64);
        r *= num / den;
        if k == au {
            r_obs = r;
        }
        total += r;
        if (upper && k >= au) || (!upper && k <= au) {
            p1_num += r;
        }
        if r == 0.0 {
            break;
        }
    }

    // Pass 2: 2-sided tail summing all outcomes with `P(X = k) <= P(X = a) * (1 + 1e-12)`.
    let thresh = r_obs * (1.0 + 1e-12);
    let mut p2_num = if 1.0 <= thresh { 1.0 } else { 0.0 };
    let mut r = 1.0_f64;
    for k in (k_mode + 1)..=hi_k {
        let num = ((m1 - k + 1) as f64) * ((n1 - k + 1) as f64);
        let den = (k as f64) * ((m0 + k - n1) as f64);
        r *= num / den;
        if r <= thresh {
            p2_num += r;
        }
        if r == 0.0 {
            break;
        }
    }
    let mut r = 1.0_f64;
    for k in (lo_k..k_mode).rev() {
        let num = ((k + 1) as f64) * ((m0 + k + 1 - n1) as f64);
        let den = ((m1 - k) as f64) * ((n1 - k) as f64);
        r *= num / den;
        if r <= thresh {
            p2_num += r;
        }
        if r == 0.0 {
            break;
        }
    }

    (
        Some((p2_num / total).min(1.0)),
        Some((p1_num / total).min(1.0)),
    )
}

/// Cornfield odds-ratio confidence interval (without continuity correction, matching StataNow/SE 19.5).
///
/// Solved in shifted coordinates `t = x - a` on `(-min(a, d), min(b, c))` so `b - t`, `c - t`,
/// and `d + t` never suffer catastrophic cancellation when one cell is `> 2^53` while others are
/// moderate (e.g. `cci 10 999999999999999999999 20 30, cornfield`). Note: on rare small-cell
/// tables where Cornfield's 1956 Picard iteration oscillates (`|g'(x*)| >= 1`), exact bisection
/// returns the true Cornfield root.
fn cornfield_or_ci(a: f64, b: f64, c: f64, d: f64, z: f64) -> (Option<f64>, Option<f64>) {
    let m1 = a + b;
    let m0 = c + d;
    let n1 = a + c;
    let n0 = b + d;
    if m1 <= 0.0 || m0 <= 0.0 || n1 <= 0.0 || n0 <= 0.0 {
        return (None, None);
    }
    // Match StataNow/SE 19.5: when `a` itself absorbs `b` or `c` in IEEE-754 f64 (`a + b == a`
    // or `a + c == a` with `b > 0` / `c > 0`), the Cornfield interval is undefined `(., .)`.
    if (b > 0.0 && m1 == a) || (c > 0.0 && n1 == a) {
        return (None, None);
    }
    let lo_t = -a.min(d);
    let hi_t = b.min(c);
    if lo_t >= hi_t {
        return (None, None);
    }
    let z2 = z * z;
    let score =
        |t: f64| -> f64 { t * t * (1.0 / (a + t) + 1.0 / (b - t) + 1.0 / (c - t) + 1.0 / (d + t)) };
    let or_of = |t: f64| -> f64 { ((a + t) * (d + t)) / ((b - t) * (c - t)) };

    // Lower bound: bisect strictly decreasing `score(t) = z^2` on `(lo_t, min(0, hi_t))`.
    let lb = if lo_t >= 0.0 {
        Some(0.0)
    } else {
        let mut lo = lo_t;
        let mut hi = 0.0_f64.min(hi_t);
        for _ in 0..1200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if score(mid) > z2 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let v = or_of(0.5 * (lo + hi));
        v.is_finite().then_some(v)
    };

    // Upper bound: bisect strictly increasing `score(t) = z^2` on `(max(0, lo_t), hi_t)`.
    let ub = if hi_t <= 0.0 {
        None
    } else {
        let mut lo = 0.0_f64.max(lo_t);
        let mut hi = hi_t;
        for _ in 0..1200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if score(mid) < z2 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let v = or_of(0.5 * (lo + hi));
        v.is_finite().then_some(v)
    };

    (lb, ub)
}

/// The tails of the noncentral hypergeometric distribution at `observed`, whose counts from `low` to
/// `high` have the weights `exp(log_weight(k) + k log(psi))`.
struct OddsTails<W> {
    low: u128,
    high: u128,
    observed: u128,
    log_weight: W,
    /// Whether every sum takes all counts.
    whole: bool,
    /// The logarithms of the counts from `first` on, as far as they were needed.
    known: Vec<f64>,
    first: u128,
    /// The count with the largest weight of the last sum.
    top: u128,
    weights: Vec<f64>,
}

impl<W: Fn(u128) -> f64> OddsTails<W> {
    /// `total`: the sum of the four cells.
    fn new(low: u128, high: u128, observed: u128, total: u128, log_weight: W) -> Self {
        Self {
            low,
            high,
            observed,
            log_weight,
            // Looking for the ends does not pay for a short list, and the logarithms of huge cells
            // are too rough for it.
            whole: high - low < 256 || total > 1_000_000_000_000,
            known: Vec::new(),
            first: low,
            top: observed,
            weights: Vec::new(),
        }
    }

    /// The first and the last count that can change a sum. The weights rise to one top and fall
    /// behind it.
    fn ends(&self, log_psi: f64, upper: bool) -> (u128, u128) {
        /// `exp(-ZERO)` is zero, with some room for the rounding of the logarithms.
        const ZERO: f64 = 760.0;
        /// Adding `x * exp(-NOTHING)` to a sum that holds `x` does not change it.
        const NOTHING: f64 = 40.0;
        if self.whole {
            return (self.low, self.high);
        }
        let at = |k: u128| {
            let known = k.checked_sub(self.first);
            let known = known.and_then(|place| self.known.get(place as usize));
            known.copied().unwrap_or_else(|| (self.log_weight)(k)) + (k as f64) * log_psi
        };
        let top = at(self.top);
        let down = last_step(self.top - self.low, |n| at(self.top - n) >= top - ZERO);
        // The sum of an upper tail may begin behind the top.
        let least = if upper && self.observed > self.top {
            top.min(at(self.observed))
        } else {
            top
        };
        let up = last_step(self.high - self.top, |n| {
            at(self.top + n) >= least - NOTHING
        });
        (self.top - down, self.top + up)
    }

    /// `P(X >= observed)`, or `P(X <= observed)`, for the odds ratio `exp(log_psi)`.
    fn probability(&mut self, log_psi: f64, upper: bool) -> f64 {
        let (first, last) = self.ends(log_psi, upper);
        if self.known.is_empty() {
            self.first = first;
        }
        if first < self.first {
            let mut known: Vec<f64> = (first..self.first).map(&self.log_weight).collect();
            known.append(&mut self.known);
            self.known = known;
            self.first = first;
        }
        let end = self.first + self.known.len() as u128;
        self.known.extend((end..=last).map(&self.log_weight));

        let known = &self.known[(first - self.first) as usize..=(last - self.first) as usize];
        let low = first as f64;
        self.weights.clear();
        self.weights.extend(
            (0_u32..)
                .zip(known)
                .map(|(i, v)| v + (low + f64::from(i)) * log_psi),
        );
        let mut most = [f64::NEG_INFINITY; 8];
        for eight in self.weights.chunks(8) {
            for (most, &v) in most.iter_mut().zip(eight) {
                *most = if v > *most { v } else { *most };
            }
        }
        let most = most.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let top = self.weights.iter().position(|&v| v == most);
        self.top = first + top.unwrap_or(0) as u128;
        for v in &mut self.weights {
            *v -= most;
        }
        rustata_mata::vmath::exp(&mut self.weights);

        let add = |(all, part): (f64, f64), w: &f64| (all + w, part + w);
        let before = self.observed + u128::from(!upper);
        let before = before.clamp(first, last + 1) - first;
        let (lower, higher) = self.weights.split_at(before as usize);
        let (all, part) = if upper {
            higher
                .iter()
                .fold((lower.iter().fold(0.0, |all, w| all + w), 0.0), add)
        } else {
            let (all, part) = lower.iter().fold((0.0, 0.0), add);
            (higher.iter().fold(all, |all, w| all + w), part)
        };
        part / all
    }
}

/// The largest step up to `limit` for which `holds` is true. It is true up to some step and false
/// behind it.
fn last_step(limit: u128, holds: impl Fn(u128) -> bool) -> u128 {
    let (mut yes, mut no) = (0, 1);
    while no <= limit && holds(no) {
        yes = no;
        no *= 2;
    }
    no = no.min(limit + 1);
    while no - yes > 1 {
        let step = yes + (no - yes) / 2;
        if holds(step) {
            yes = step;
        } else {
            no = step;
        }
    }
    yes
}

/// Exact Fisher noncentral hypergeometric odds-ratio confidence interval (when all 4 cells > 0);
/// falls back to Cornfield when any cell is 0 (matching black-box StataNow/SE 19.5 `cci`).
fn exact_or_ci(a: f64, b: f64, c: f64, d: f64, alpha: f64, z: f64) -> (Option<f64>, Option<f64>) {
    const MAX_EXACT_INT: f64 = (1u64 << 52) as f64;
    if a <= 0.0
        || b <= 0.0
        || c <= 0.0
        || d <= 0.0
        || [a, b, c, d]
            .iter()
            .any(|&v| !v.is_finite() || v > MAX_EXACT_INT)
    {
        return cornfield_or_ci(a, b, c, d, z);
    }
    let (au, bu, cu, du) = (a as u128, b as u128, c as u128, d as u128);
    let m1 = au + bu;
    let m0 = cu + du;
    let n1 = au + cu;
    let lo_k = n1.saturating_sub(m0);
    let hi_k = m1.min(n1);
    if hi_k - lo_k > 200_000 {
        return cornfield_or_ci(a, b, c, d, z);
    }
    let log_m1 = ln_gamma_lanczos((m1 + 1) as f64);
    let log_m0 = ln_gamma_lanczos((m0 + 1) as f64);
    let log_weight = |k: u128| {
        let d_k = (m0 + k - n1) as f64;
        (log_m1 - ln_gamma_lanczos((k + 1) as f64) - ln_gamma_lanczos((m1 - k + 1) as f64))
            + (log_m0 - ln_gamma_lanczos((n1 - k + 1) as f64) - ln_gamma_lanczos(d_k + 1.0))
    };
    let mut tails = OddsTails::new(lo_k, hi_k, au, m1 + m0, log_weight);
    let mut tail_prob = |log_psi: f64, upper: bool| tails.probability(log_psi, upper);
    let target = 0.5 * alpha;
    let log_or = ((a * d) / (b * c)).ln();

    // Lower bound: solve P(X >= a | log_psi) = alpha / 2 (increasing in log_psi).
    let mut lo = log_or - 1.0;
    while tail_prob(lo, true) > target && lo > -60.0 {
        lo -= 4.0;
    }
    let mut hi = log_or;
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        let end = if tail_prob(mid, true) < target {
            &mut lo
        } else {
            &mut hi
        };
        // Every further step would be the same one.
        if std::mem::replace(end, mid) == mid {
            break;
        }
    }
    let lb = (0.5 * (lo + hi)).exp();

    // Upper bound: solve P(X <= a | log_psi) = alpha / 2 (decreasing in log_psi).
    let mut lo_u = log_or;
    let mut hi_u = log_or + 1.0;
    while tail_prob(hi_u, false) > target && hi_u < 60.0 {
        hi_u += 4.0;
    }
    for _ in 0..90 {
        let mid = 0.5 * (lo_u + hi_u);
        let end = if tail_prob(mid, false) > target {
            &mut lo_u
        } else {
            &mut hi_u
        };
        if std::mem::replace(end, mid) == mid {
            break;
        }
    }
    let ub = (0.5 * (lo_u + hi_u)).exp();
    (lb.is_finite().then_some(lb), ub.is_finite().then_some(ub))
}

#[allow(clippy::too_many_arguments)]
fn compute_or_ci(
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    chi2: Option<f64>,
    method: EpiOrCi,
    alpha: f64,
    z: f64,
) -> (Option<f64>, Option<f64>) {
    let m1 = a + b;
    let m0 = c + d;
    let n1 = a + c;
    let n0 = b + d;
    if m1 <= 0.0 || m0 <= 0.0 || n1 <= 0.0 || n0 <= 0.0 {
        // Black-box StataNow/SE 19.5: only Exact and Cornfield set `lb_or = 0` when
        // `a > 0` and `m0 == 0 || n0 == 0`; Woolf and TestBased return `(., .)`.
        return match method {
            EpiOrCi::Exact | EpiOrCi::Cornfield => {
                let lb = (a > 0.0 && (m0 <= 0.0 || n0 <= 0.0)).then_some(0.0);
                (lb, None)
            }
            EpiOrCi::Woolf | EpiOrCi::TestBased => (None, None),
        };
    }
    match method {
        EpiOrCi::Exact => exact_or_ci(a, b, c, d, alpha, z),
        EpiOrCi::Cornfield => cornfield_or_ci(a, b, c, d, z),
        EpiOrCi::Woolf => {
            if a <= 0.0 || b <= 0.0 || c <= 0.0 || d <= 0.0 {
                (None, None)
            } else {
                let or = (a * d) / (b * c);
                let se = (1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d).sqrt();
                (Some(or * (-z * se).exp()), Some(or * (z * se).exp()))
            }
        }
        EpiOrCi::TestBased => {
            if a <= 0.0 || b <= 0.0 || c <= 0.0 || d <= 0.0 {
                (None, None)
            } else if let Some(c2) = chi2
                && c2 > 0.0
            {
                let n_tot = a + b + c + d;
                // Black-box StataNow/SE 19.5: Miettinen test-based CIs use the Mantel-Haenszel
                // 1-stratum chi2 `(N - 1) / N * chi2`.
                let c2_mh = if n_tot > 1.0 {
                    c2 * (n_tot - 1.0) / n_tot
                } else {
                    c2
                };
                if c2_mh <= 0.0 {
                    return (None, None);
                }
                let or = (a * d) / (b * c);
                let e = z / c2_mh.sqrt();
                let lo = or.powf(1.0 - e);
                let hi = or.powf(1.0 + e);
                (Some(lo.min(hi)), Some(lo.max(hi)))
            } else {
                (None, None)
            }
        }
    }
}

fn epi_set_opt(r: &mut crate::session::ReturnStore, key: &str, val: Option<f64>) {
    match val {
        Some(v) if v.is_finite() => r.set_scalar(key, StataScalar::Float(v)),
        _ => r.set_scalar(key, StataScalar::Missing(StataMissing::Dot)),
    }
}

/// Core unstratified case-control (`cci` / `cc`) computation & `r()` posting.
#[allow(clippy::too_many_arguments)]
fn post_unstrat_cc(
    session: &mut StataSession,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    ci_method: EpiOrCi,
    want_exact_p: bool,
    level: f64,
) {
    let (af, bf, cf, df) = (a, b, c, d);
    let m1 = af + bf;
    let m0 = cf + df;
    let n1 = af + cf;
    let n0 = bf + df;
    let n_tot = m1 + m0;
    let alpha = 1.0 - level / 100.0;
    let z = inv_std_normal(1.0 - 0.5 * alpha);

    let (chi2, p) = if m1 > 0.0 && m0 > 0.0 && n1 > 0.0 && n0 > 0.0 {
        let num = af * df - bf * cf;
        let c2 = n_tot * num * num / (m1 * m0 * n1 * n0);
        let pv = crate::estimation::ml_common::chi2_tail(1.0, c2);
        (Some(c2), Some(pv))
    } else {
        (None, None)
    };
    let or = if m1 > 0.0 && m0 > 0.0 && n1 > 0.0 && n0 > 0.0 && bf > 0.0 && cf > 0.0 {
        Some((af * df) / (bf * cf))
    } else {
        None
    };
    let (lb_or, ub_or) = compute_or_ci(af, bf, cf, df, chi2, ci_method, alpha, z);

    let (afe, lb_afe, ub_afe, afp) = if m1 <= 0.0 || m0 <= 0.0 || n1 <= 0.0 || n0 <= 0.0 {
        (None, None, None, None)
    } else if let Some(or_v) = or {
        if or_v >= 1.0 {
            let afe_v = (or_v - 1.0) / or_v;
            let la = lb_or.filter(|&l| l > 0.0).map(|l| (l - 1.0) / l);
            let ua = ub_or.filter(|&u| u > 0.0).map(|u| (u - 1.0) / u);
            (Some(afe_v), la, ua, Some((af / m1) * afe_v))
        } else {
            let afe_v = 1.0 - or_v;
            let la = ub_or.map(|u| 1.0 - u);
            let ua = lb_or.map(|l| 1.0 - l);
            let afp_v = if af <= 0.0 {
                None
            } else {
                Some((cf / m0) * (1.0 - or_v))
            };
            (Some(afe_v), la, ua, afp_v)
        }
    } else {
        // Infinite OR (`b == 0` or `c == 0`) with all four margins positive.
        let la = lb_or.filter(|&l| l > 0.0).map(|l| (l - 1.0) / l);
        if bf > 0.0 && cf == 0.0 {
            (Some(1.0), la, None, Some(af / m1))
        } else {
            (None, la, None, None)
        }
    };

    let (p_exact, p1_exact) = if want_exact_p {
        fisher_exact_p(af, bf, cf, df)
    } else {
        (None, None)
    };

    let r = session.r_returns_mut();
    r.clear();
    if !want_exact_p {
        epi_set_opt(r, "p", p);
        epi_set_opt(r, "chi2", chi2);
    }
    epi_set_opt(r, "or", or);
    epi_set_opt(r, "lb_or", lb_or);
    epi_set_opt(r, "ub_or", ub_or);
    epi_set_opt(r, "afe", afe);
    epi_set_opt(r, "lb_afe", lb_afe);
    epi_set_opt(r, "ub_afe", ub_afe);
    epi_set_opt(r, "afp", afp);
    if want_exact_p {
        epi_set_opt(r, "p_exact", p_exact);
        epi_set_opt(r, "p1_exact", p1_exact);
    }
    if session.output_enabled() {
        let fmt_o = |o: Option<f64>| o.map_or_else(|| ".".to_string(), |v| format!("{v:.6}"));
        session.write_output_line(&format!(
            "Odds ratio = {}  [{}% CI: {}, {}]  chi2(1) = {}  Pr>chi2 = {}",
            fmt_o(or),
            level,
            fmt_o(lb_or),
            fmt_o(ub_or),
            fmt_o(chi2),
            fmt_o(p),
        ));
    }
}

/// Core unstratified cohort (`csi` / `cs`) computation & `r()` posting.
#[allow(clippy::too_many_arguments)]
fn post_unstrat_cs(
    session: &mut StataSession,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    want_or: bool,
    or_ci_method: EpiOrCi,
    tb: bool,
    want_exact_p: bool,
    level: f64,
) {
    let (af, bf, cf, df) = (a, b, c, d);
    let m1 = af + bf;
    let m0 = cf + df;
    let n1 = af + cf;
    let n0 = bf + df;
    let n_tot = m1 + m0;
    let alpha = 1.0 - level / 100.0;
    let z = inv_std_normal(1.0 - 0.5 * alpha);

    let (chi2, p) = if m1 > 0.0 && m0 > 0.0 && n1 > 0.0 && n0 > 0.0 {
        let num = af * df - bf * cf;
        let c2 = n_tot * num * num / (m1 * m0 * n1 * n0);
        let pv = crate::estimation::ml_common::chi2_tail(1.0, c2);
        (Some(c2), Some(pv))
    } else {
        (None, None)
    };

    let chi2_mh = chi2.and_then(|c2| {
        let v = if n_tot > 1.0 {
            c2 * (n_tot - 1.0) / n_tot
        } else {
            c2
        };
        (v > 0.0).then_some(v)
    });

    let (rd, lb_rd, ub_rd) = if n1 > 0.0 && n0 > 0.0 {
        let p1 = af / n1;
        let p0 = bf / n0;
        let rd_v = p1 - p0;
        if tb {
            if let Some(c2) = chi2_mh {
                let e = z / c2.sqrt();
                let lo = rd_v * (1.0 - e);
                let hi = rd_v * (1.0 + e);
                (Some(rd_v), Some(lo.min(hi)), Some(lo.max(hi)))
            } else {
                (Some(rd_v), None, None)
            }
        } else {
            let se = (p1 * (1.0 - p1) / n1 + p0 * (1.0 - p0) / n0).sqrt();
            (Some(rd_v), Some(rd_v - z * se), Some(rd_v + z * se))
        }
    } else {
        (None, None, None)
    };

    let (rr, lb_rr, ub_rr) = if n1 > 0.0 && n0 > 0.0 && bf > 0.0 {
        let p1 = af / n1;
        let p0 = bf / n0;
        let rr_v = p1 / p0;
        if af <= 0.0 {
            (Some(0.0), None, None)
        } else if tb {
            if let Some(c2) = chi2_mh {
                let e = z / c2.sqrt();
                let lo = rr_v.powf(1.0 - e);
                let hi = rr_v.powf(1.0 + e);
                (Some(rr_v), Some(lo.min(hi)), Some(lo.max(hi)))
            } else {
                (Some(rr_v), None, None)
            }
        } else {
            let se = (cf / (af * n1) + df / (bf * n0)).sqrt();
            (
                Some(rr_v),
                Some(rr_v * (-z * se).exp()),
                Some(rr_v * (z * se).exp()),
            )
        }
    } else {
        (None, None, None)
    };

    let (afe, lb_afe, ub_afe, afp) = if af > 0.0 && bf <= 0.0 {
        (Some(1.0), None, None, Some(1.0))
    } else if let Some(rr_v) = rr {
        let p0 = bf / n0;
        let p_tot = m1 / n_tot;
        if rr_v >= 1.0 {
            let afe_v = (rr_v - 1.0) / rr_v;
            let la = lb_rr.filter(|&l| l > 0.0).map(|l| (l - 1.0) / l);
            let ua = ub_rr.filter(|&u| u > 0.0).map(|u| (u - 1.0) / u);
            let afp_v = (p_tot > 0.0).then_some((p_tot - p0) / p_tot);
            (Some(afe_v), la, ua, afp_v)
        } else {
            let afe_v = 1.0 - rr_v;
            let la = ub_rr.map(|u| 1.0 - u);
            let ua = lb_rr.map(|l| 1.0 - l);
            let afp_v = Some((n1 / n_tot) * (1.0 - rr_v));
            (Some(afe_v), la, ua, afp_v)
        }
    } else {
        (None, None, None, None)
    };

    let (or_opt, lb_or, ub_or) = if want_or {
        let or = if m1 > 0.0 && m0 > 0.0 && n1 > 0.0 && n0 > 0.0 && bf > 0.0 && cf > 0.0 {
            Some((af * df) / (bf * cf))
        } else {
            None
        };
        let (lo, hi) = compute_or_ci(af, bf, cf, df, chi2, or_ci_method, alpha, z);
        (or, lo, hi)
    } else {
        (None, None, None)
    };

    let (p_exact, p1_exact) = if want_exact_p {
        fisher_exact_p(af, bf, cf, df)
    } else {
        (None, None)
    };

    let r = session.r_returns_mut();
    r.clear();
    if !want_exact_p {
        epi_set_opt(r, "chi2", chi2);
        epi_set_opt(r, "p", p);
    }
    epi_set_opt(r, "rd", rd);
    epi_set_opt(r, "lb_rd", lb_rd);
    epi_set_opt(r, "ub_rd", ub_rd);
    epi_set_opt(r, "rr", rr);
    epi_set_opt(r, "lb_rr", lb_rr);
    epi_set_opt(r, "ub_rr", ub_rr);
    if want_or {
        epi_set_opt(r, "or", or_opt);
        epi_set_opt(r, "lb_or", lb_or);
        epi_set_opt(r, "ub_or", ub_or);
    }
    epi_set_opt(r, "afe", afe);
    epi_set_opt(r, "lb_afe", lb_afe);
    epi_set_opt(r, "ub_afe", ub_afe);
    epi_set_opt(r, "afp", afp);
    if want_exact_p {
        epi_set_opt(r, "p_exact", p_exact);
        epi_set_opt(r, "p1_exact", p1_exact);
    }
    if session.output_enabled() {
        let fmt_o = |o: Option<f64>| o.map_or_else(|| ".".to_string(), |v| format!("{v:.6}"));
        session.write_output_line(&format!(
            "Risk diff = {}  Risk ratio = {}  chi2(1) = {}  Pr>chi2 = {}",
            fmt_o(rd),
            fmt_o(rr),
            fmt_o(chi2),
            fmt_o(p),
        ));
    }
}

/// `cci #a #b #c #d [, exact cornfield woolf tb level(#)]`.
fn exec_cci(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (a, b, c, d) = parse_epi_immediate_counts(main)?;
    let mut want_woolf = false;
    let mut want_tb = false;
    let mut want_cornfield = false;
    let mut want_exact_p = false;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_matches(&l, "exact", 1) {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(198, "exact takes no argument"));
            }
            want_exact_p = true;
        } else if opt_matches(&l, "cornfield", 2) {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(198, "cornfield takes no argument"));
            }
            want_cornfield = true;
        } else if opt_matches(&l, "woolf", 1) {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(198, "woolf takes no argument"));
            }
            want_woolf = true;
        } else if l == "tb" {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(198, "tb takes no argument"));
            }
            want_tb = true;
        } else if opt_matches(&l, "chi2", 1)
            || opt_matches(&l, "crude", 2)
            || opt_matches(&l, "nocrude", 2)
            || opt_matches(&l, "nohom", 3)
            || opt_matches(&l, "bd", 1)
            || opt_matches(&l, "tarone", 1)
        {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(
                    198,
                    format!("{} takes no argument", opt.raw_name),
                ));
            }
        } else if opt_matches(&l, "level", 1) {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid level({raw})")))?;
            if !(10.0..=99.99).contains(&v) {
                return Err(SessionError::runtime(
                    198,
                    "level() must be between 10 and 99.99 inclusive",
                ));
            }
            level = v;
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.raw_name),
            ));
        }
    }
    // Black-box StataNow/SE 19.5: fixed OR CI precedence `woolf > tb > cornfield > exact`.
    let ci_method = if want_woolf {
        EpiOrCi::Woolf
    } else if want_tb {
        EpiOrCi::TestBased
    } else if want_cornfield {
        EpiOrCi::Cornfield
    } else {
        EpiOrCi::Exact
    };
    // Exact noncentral hypergeometric OR CI only runs when all 4 cells > 0 (zero cells fall
    // back to Cornfield and succeed at rc = 0 even for counts > i32::MAX).
    if ci_method == EpiOrCi::Exact
        && [a, b, c, d].iter().all(|&v| v > 0.0)
        && [a, b, c, d].iter().any(|&v| v > i32::MAX as f64)
    {
        return Err(SessionError::runtime(
            19,
            "count too large for exact odds-ratio confidence interval",
        ));
    }
    post_unstrat_cc(session, a, b, c, d, ci_method, want_exact_p, level);
    Ok(())
}

/// `csi #a #b #c #d [, or exact woolf tb level(#)]`.
fn exec_csi(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (a, b, c, d) = parse_epi_immediate_counts(main)?;
    let mut want_or = false;
    let mut want_woolf = false;
    let mut want_tb = false;
    let mut want_exact_p = false;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    for opt in parse_options(opts_raw)? {
        let l = opt.raw_name.as_str();
        if l == "or" {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(198, "or takes no argument"));
            }
            want_or = true;
        } else if opt_matches(l, "exact", 1) {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(198, "exact takes no argument"));
            }
            want_exact_p = true;
        } else if opt_matches(l, "woolf", 1) {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(198, "woolf takes no argument"));
            }
            want_woolf = true;
        } else if l == "tb" {
            if opt.arg.is_some() {
                return Err(SessionError::runtime(198, "tb takes no argument"));
            }
            want_tb = true;
        } else if opt_matches(l, "level", 1) {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid level({raw})")))?;
            if !(10.0..=99.99).contains(&v) {
                return Err(SessionError::runtime(
                    198,
                    "level() must be between 10 and 99.99 inclusive",
                ));
            }
            level = v;
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.raw_name),
            ));
        }
    }
    // Black-box StataNow/SE 19.5: OR CI precedence `woolf > tb > cornfield`; `tb` independently
    // controls cohort RD/RR CIs.
    let or_ci_method = if want_woolf {
        EpiOrCi::Woolf
    } else if want_tb {
        EpiOrCi::TestBased
    } else {
        EpiOrCi::Cornfield
    };
    post_unstrat_cs(
        session,
        a,
        b,
        c,
        d,
        want_or,
        or_ci_method,
        want_tb,
        want_exact_p,
        level,
    );
    Ok(())
}

/// Parse `by(varname [, missing])` for `cc` / `cs`.
fn parse_epi_by_opt(arg: &str) -> Result<(String, bool), SessionError> {
    let (var_part, sub_opts) = split_options(arg);
    let var_trimmed = var_part.trim();
    if var_trimmed.is_empty() {
        return Err(SessionError::runtime(198, "by() requires a variable name"));
    }
    let mut by_missing = false;
    for sub in parse_options(sub_opts)? {
        let l = sub.name.to_ascii_lowercase();
        if opt_matches(&l, "missing", 3) && sub.arg.is_none() {
            by_missing = true;
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed in by()", sub.raw_name),
            ));
        }
    }
    Ok((var_trimmed.to_string(), by_missing))
}

/// Extract `(strata, unstrat_all_totals)` for `cc` / `cs` (`var_case var_exp [if] [in] [fw]`).
///
/// Black-box StataNow/SE 19.5: `cc, by()` drops observations with missing `by()` from both
/// stratified and crude calculations (unless `by(var, missing)`), whereas `cs, by()` computes
/// MH stratified statistics over nonmissing `by()` strata while computing `r(crude)` / `r(afp)`
/// over all `if`/`in` rows.
#[allow(clippy::type_complexity)]
fn collect_epi_strata(
    session: &StataSession,
    main: &str,
    by_spec: Option<(&str, bool)>,
) -> Result<(Vec<(u64, u64, u64, u64)>, (u64, u64, u64, u64)), SessionError> {
    use crate::estimation::sample::{WeightKind, extract_weight_clause};
    use crate::runtime::expr::{eval_expr, parse_expr};

    let (main_now, w_clause) = extract_weight_clause(main)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&main_now)?;
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    if vars.len() < 2 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if vars.len() > 2 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    require_numeric(session, &vars)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;

    let w_expr = match w_clause {
        None => None,
        Some(wc) => {
            if wc.kind != WeightKind::Frequency {
                return Err(SessionError::runtime(
                    101,
                    format!("{}s not allowed", wc.kind.stata_name()),
                ));
            }
            Some(parse_expr(&wc.expr)?)
        }
    };

    let by_resolved = match by_spec {
        Some((bv, by_missing)) => {
            let bvs = resolve_varlist(session.dataset(), bv.trim(), false)?;
            if bvs.is_empty() {
                return Err(SessionError::runtime(102, "too few variables specified"));
            }
            if bvs.len() > 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            Some((bvs[0].clone(), by_missing))
        }
        None => None,
    };

    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    enum StratumKey {
        All,
        Num(u64),
        NumMissing(StataMissing),
        Str(String),
        StrMissing,
    }

    let add_cell = |slot: &mut u64, w: u64| -> Result<(), SessionError> {
        *slot = slot
            .checked_add(w)
            .ok_or_else(|| SessionError::runtime(19, "frequency weight sum overflow"))?;
        Ok(())
    };

    let mut strata_map: std::collections::BTreeMap<StratumKey, (u64, u64, u64, u64)> =
        std::collections::BTreeMap::new();
    let mut all_totals = (0u64, 0u64, 0u64, 0u64);
    let case_var = &vars[0];
    let exp_var = &vars[1];
    for (row, &on) in mask.iter().enumerate() {
        if !on {
            continue;
        }
        let (Some(cv), Some(ev)) = (
            finite(session, case_var, row),
            finite(session, exp_var, row),
        ) else {
            continue;
        };
        let w: u64 = if let Some(ref expr) = w_expr {
            match eval_expr(expr, session, Some(row))? {
                StataValue::Numeric(StataNum::Finite(v)) => {
                    if v < 0.0 {
                        return Err(SessionError::runtime(402, "negative weights encountered"));
                    }
                    if v.fract() != 0.0 {
                        return Err(SessionError::runtime(
                            401,
                            "may not use noninteger frequency weights",
                        ));
                    }
                    if v == 0.0 {
                        continue;
                    }
                    if v > (u64::MAX / 4) as f64 {
                        return Err(SessionError::runtime(19, "frequency weight too large"));
                    }
                    v as u64
                }
                StataValue::Numeric(StataNum::Missing(_)) => continue,
                StataValue::Str(_) | StataValue::StrBytes(_) | StataValue::StrL(_) => {
                    return Err(SessionError::runtime(109, "type mismatch"));
                }
            }
        } else {
            1
        };

        let is_case = cv != 0.0;
        let is_exp = ev != 0.0;
        match (is_case, is_exp) {
            (true, true) => add_cell(&mut all_totals.0, w)?,
            (true, false) => add_cell(&mut all_totals.1, w)?,
            (false, true) => add_cell(&mut all_totals.2, w)?,
            (false, false) => add_cell(&mut all_totals.3, w)?,
        }

        let key = if let Some((ref bv, by_missing)) = by_resolved {
            match session
                .dataset()
                .variable(bv)
                .and_then(|v| v.data().get(row))
            {
                Some(StataValue::Numeric(StataNum::Finite(v))) => {
                    let bits = if v == 0.0 {
                        0.0_f64.to_bits()
                    } else {
                        v.to_bits()
                    };
                    // Order IEEE floats monotonically.
                    let ord = if (bits >> 63) != 0 {
                        !bits
                    } else {
                        bits ^ (1u64 << 63)
                    };
                    StratumKey::Num(ord)
                }
                Some(StataValue::Numeric(StataNum::Missing(m))) => {
                    if by_missing {
                        StratumKey::NumMissing(m)
                    } else {
                        continue;
                    }
                }
                Some(StataValue::Str(s)) if !s.is_empty() => StratumKey::Str(s),
                Some(StataValue::StrL(sl)) => {
                    let s = String::from_utf8_lossy(sl.as_bytes()).into_owned();
                    if s.is_empty() {
                        if by_missing {
                            StratumKey::StrMissing
                        } else {
                            continue;
                        }
                    } else {
                        StratumKey::Str(s)
                    }
                }
                Some(StataValue::StrBytes(b)) if !b.is_empty() => {
                    StratumKey::Str(String::from_utf8_lossy(&b).into_owned())
                }
                _ => {
                    if by_missing {
                        StratumKey::StrMissing
                    } else {
                        continue;
                    }
                }
            }
        } else {
            StratumKey::All
        };

        let entry = strata_map.entry(key).or_insert((0, 0, 0, 0));
        match (is_case, is_exp) {
            (true, true) => add_cell(&mut entry.0, w)?,
            (true, false) => add_cell(&mut entry.1, w)?,
            (false, true) => add_cell(&mut entry.2, w)?,
            (false, false) => add_cell(&mut entry.3, w)?,
        }
    }

    if strata_map.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    Ok((strata_map.into_values().collect(), all_totals))
}

/// Solve `A * (m0 - n1 + A) / ((m1 - A) * (n1 - A)) = or_mh` on `(max(0, n1 - m0), min(m1, n1))`
/// for Breslow-Day / Tarone homogeneity tests.
fn breslow_day_expected_a(m1: f64, m0: f64, n1: f64, or_mh: f64) -> Option<f64> {
    let lo = (n1 - m0).max(0.0);
    let hi = m1.min(n1);
    // Black-box StataNow/SE 19.5: `cc, by() bd/tarone` solves the quadratic with `qa = or_mh - 1`,
    // yielding missing stratum expectations (`chi2_t = .`, `chi2_bd = 0`) when `or_mh == 1`.
    if hi <= lo || !or_mh.is_finite() || or_mh <= 0.0 || (or_mh - 1.0).abs() <= 1e-14 {
        return None;
    }
    let qa = or_mh - 1.0;
    let qb = -((m0 - n1) + or_mh * (m1 + n1));
    let qc = or_mh * m1 * n1;
    let disc = (qb * qb - 4.0 * qa * qc).max(0.0).sqrt();
    let r1 = (-qb - disc) / (2.0 * qa);
    let r2 = (-qb + disc) / (2.0 * qa);
    if r1 > lo && r1 < hi {
        Some(r1)
    } else if r2 > lo && r2 < hi {
        Some(r2)
    } else {
        None
    }
}

/// `cc var_case var_exp [if] [in] [fweight] [, by(varname) exact cornfield woolf tb bd tarone
/// level(#) ...]`.
#[allow(clippy::too_many_lines)]
fn exec_cc(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_spec: Option<(String, bool)> = None;
    let mut want_woolf = false;
    let mut want_tb = false;
    let mut want_cornfield = false;
    let mut want_exact_p = false;
    let mut want_bd = false;
    let mut want_tarone = false;
    let mut want_nohom = false;
    let mut want_nocrude = false;
    let mut level = crate::runtime::ado_spine::confidence_level(session);

    for opt in parse_options(opts_raw)? {
        let l = opt.raw_name.as_str();
        if l == "by" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "by() requires a variable name"))?;
            by_spec = Some(parse_epi_by_opt(arg)?);
        } else if opt_matches(l, "exact", 1) {
            want_exact_p = true;
        } else if opt_matches(l, "cornfield", 2) {
            want_cornfield = true;
        } else if opt_matches(l, "woolf", 1) {
            want_woolf = true;
        } else if l == "tb" {
            want_tb = true;
        } else if l == "bd" {
            want_bd = true;
        } else if opt_matches(l, "tarone", 1) {
            want_tarone = true;
        } else if opt_matches(l, "nohom", 3) {
            want_nohom = true;
        } else if opt_matches(l, "nocrude", 3) {
            want_nocrude = true;
        } else if opt_matches(l, "level", 1) {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid level({raw})")))?;
            if !(10.0..=99.99).contains(&v) {
                return Err(SessionError::runtime(
                    198,
                    "level() must be between 10 and 99.99 inclusive",
                ));
            }
            level = v;
        } else if opt_matches(l, "crude", 1) {
            // Accepted display flag.
        } else if opt_matches(l, "binomial", 3)
            || l == "pool"
            || opt_matches(l, "standard", 3)
            || opt_matches(l, "istandard", 4)
            || opt_matches(l, "estandard", 4)
        {
            return Err(SessionError::not_implemented(format!(
                "cc option {}",
                opt.raw_name
            )));
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.raw_name),
            ));
        }
    }
    let ci_method = if want_woolf {
        EpiOrCi::Woolf
    } else if want_tb {
        EpiOrCi::TestBased
    } else if want_cornfield {
        EpiOrCi::Cornfield
    } else {
        EpiOrCi::Exact
    };

    let (strata, _) = collect_epi_strata(
        session,
        main,
        by_spec.as_ref().map(|(v, m)| (v.as_str(), *m)),
    )?;
    if by_spec.is_none() {
        let (a, b, c, d) = strata[0];
        post_unstrat_cc(
            session,
            a as f64,
            b as f64,
            c as f64,
            d as f64,
            ci_method,
            want_exact_p,
            level,
        );
        return Ok(());
    }

    // Stratified Mantel-Haenszel case-control analysis.
    let alpha = 1.0 - level / 100.0;
    let z = inv_std_normal(1.0 - 0.5 * alpha);

    let (mut tot_a, mut tot_b, mut tot_c, mut tot_d) = (0u64, 0u64, 0u64, 0u64);
    let (mut r_sum, mut s_sum) = (0.0_f64, 0.0_f64);
    let (mut pr_sum, mut ps_qr_sum, mut qs_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut mh_num, mut mh_den) = (0.0_f64, 0.0_f64);

    for &(a, b, c, d) in &strata {
        tot_a = tot_a.saturating_add(a);
        tot_b = tot_b.saturating_add(b);
        tot_c = tot_c.saturating_add(c);
        tot_d = tot_d.saturating_add(d);
        let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
        let n_i = af + bf + cf + df;
        if n_i <= 0.0 {
            continue;
        }
        let m1_i = af + bf;
        let m0_i = cf + df;
        let n1_i = af + cf;
        let n0_i = bf + df;
        let r_i = af * df / n_i;
        let s_i = bf * cf / n_i;
        let p_i = (af + df) / n_i;
        let q_i = (bf + cf) / n_i;
        r_sum += r_i;
        s_sum += s_i;
        pr_sum += p_i * r_i;
        ps_qr_sum += p_i * s_i + q_i * r_i;
        qs_sum += q_i * s_i;
        if n_i > 1.0 {
            mh_num += af - (m1_i * n1_i) / n_i;
            mh_den += (m1_i * m0_i * n1_i * n0_i) / (n_i * n_i * (n_i - 1.0));
        }
    }

    let or_mh = (s_sum > 0.0).then_some(r_sum / s_sum);
    let chi2_mh = (mh_den > 0.0).then_some((mh_num * mh_num) / mh_den);
    let (lb_or, ub_or) = if want_tb {
        if let (Some(or_v), Some(c2)) = (or_mh, chi2_mh)
            && or_v > 0.0
            && c2 > 0.0
        {
            let e = z / c2.sqrt();
            let lo = or_v.powf(1.0 - e);
            let hi = or_v.powf(1.0 + e);
            (Some(lo.min(hi)), Some(lo.max(hi)))
        } else {
            (None, None)
        }
    } else if let Some(or_v) = or_mh
        && r_sum > 0.0
        && s_sum > 0.0
    {
        let var = pr_sum / (2.0 * r_sum * r_sum)
            + ps_qr_sum / (2.0 * r_sum * s_sum)
            + qs_sum / (2.0 * s_sum * s_sum);
        if var.is_finite() && var >= 0.0 {
            let se = var.sqrt();
            (Some(or_v * (-z * se).exp()), Some(or_v * (z * se).exp()))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    // Black-box StataNow/SE 19.5: `cc, by()` uses Woolf homogeneity when all strata have all
    // 4 cells > 0, and automatically falls back to Tarone homogeneity (`r(chi2_t)`, `r(df_t)`)
    // when any stratum has a zero cell (unless `nohom` is specified, which suppresses all
    // homogeneity tests).
    let all_pos = strata
        .iter()
        .all(|&(a, b, c, d)| a > 0 && b > 0 && c > 0 && d > 0);
    let (df_hom, chi2_p) = if !want_nohom
        && strata.len() >= 2
        && all_pos
        && let Some(or_v) = or_mh
        && or_v > 0.0
    {
        let ln_mh = or_v.ln();
        let mut q_val = 0.0_f64;
        for &(a, b, c, d) in &strata {
            let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
            let w = 1.0 / (1.0 / af + 1.0 / bf + 1.0 / cf + 1.0 / df);
            let ln_or_i = ((af * df) / (bf * cf)).ln();
            q_val += w * (ln_or_i - ln_mh).powi(2);
        }
        (Some((strata.len() - 1) as f64), Some(q_val))
    } else {
        (None, None)
    };

    // Breslow-Day and Tarone homogeneity tests (including automatic Tarone fallback on zero cells).
    let post_bd = !want_nohom && want_bd && strata.len() >= 2;
    let post_tarone = !want_nohom && strata.len() >= 2 && (want_tarone || !all_pos);
    let (chi2_bd, df_bd, chi2_t, df_t) = if post_bd || post_tarone {
        let mut bd_sum = 0.0_f64;
        let mut diff_sum = 0.0_f64;
        let mut var_sum = 0.0_f64;
        if let Some(or_v) = or_mh
            && or_v > 0.0
        {
            for &(a, b, c, d) in &strata {
                let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
                let m1_i = af + bf;
                let m0_i = cf + df;
                let n1_i = af + cf;
                let n0_i = bf + df;
                if m1_i > 0.0
                    && m0_i > 0.0
                    && n1_i > 0.0
                    && n0_i > 0.0
                    && let Some(e_a) = breslow_day_expected_a(m1_i, m0_i, n1_i, or_v)
                {
                    let v_i = 1.0
                        / (1.0 / e_a
                            + 1.0 / (m1_i - e_a)
                            + 1.0 / (n1_i - e_a)
                            + 1.0 / (m0_i - n1_i + e_a));
                    if v_i.is_finite() && v_i > 0.0 {
                        bd_sum += (af - e_a).powi(2) / v_i;
                        diff_sum += af - e_a;
                        var_sum += v_i;
                    }
                }
            }
        }
        let df_v = (strata.len() - 1) as f64;
        let tar = (var_sum > 0.0).then(|| (bd_sum - (diff_sum * diff_sum) / var_sum).max(0.0));
        (Some(bd_sum), Some(df_v), tar, Some(df_v))
    } else {
        (None, None, None, None)
    };

    // Crude pooled OR, CI, and AFP.
    let (taf, tbf, tcf, tdf) = (tot_a as f64, tot_b as f64, tot_c as f64, tot_d as f64);
    let tm1 = taf + tbf;
    let tm0 = tcf + tdf;
    let tn1 = taf + tcf;
    let tn0 = tbf + tdf;
    let tn_tot = tm1 + tm0;
    let crude_chi2 = if tm1 > 0.0 && tm0 > 0.0 && tn1 > 0.0 && tn0 > 0.0 {
        let num = taf * tdf - tbf * tcf;
        Some(tn_tot * num * num / (tm1 * tm0 * tn1 * tn0))
    } else {
        None
    };
    let crude = if tm1 > 0.0 && tm0 > 0.0 && tn1 > 0.0 && tn0 > 0.0 && tbf > 0.0 && tcf > 0.0 {
        Some((taf * tdf) / (tbf * tcf))
    } else {
        None
    };
    let (lb_crude, ub_crude) = compute_or_ci(taf, tbf, tcf, tdf, crude_chi2, ci_method, alpha, z);
    let afp = if let Some(or_v) = crude {
        if or_v >= 1.0 {
            Some((taf / tm1) * ((or_v - 1.0) / or_v))
        } else if tot_a == 0 {
            None
        } else {
            Some((tcf / tm0) * (1.0 - or_v))
        }
    } else {
        None
    };

    let p1_exact = if want_exact_p {
        fisher_exact_p(taf, tbf, tcf, tdf).1
    } else {
        None
    };

    let r = session.r_returns_mut();
    r.clear();
    if !want_nocrude {
        epi_set_opt(r, "crude", crude);
        epi_set_opt(r, "lb_crude", lb_crude);
        epi_set_opt(r, "ub_crude", ub_crude);
        epi_set_opt(r, "afp", afp);
    }
    epi_set_opt(r, "chi2", chi2_mh);
    if df_hom.is_some() {
        epi_set_opt(r, "df", df_hom);
        epi_set_opt(r, "chi2_p", chi2_p);
    }
    epi_set_opt(r, "or", or_mh);
    epi_set_opt(r, "lb_or", lb_or);
    epi_set_opt(r, "ub_or", ub_or);
    if want_exact_p {
        epi_set_opt(r, "p1_exact", p1_exact);
    }
    if post_bd {
        epi_set_opt(r, "chi2_bd", chi2_bd);
        epi_set_opt(r, "df_bd", df_bd);
    }
    if post_tarone {
        epi_set_opt(r, "chi2_t", chi2_t);
        epi_set_opt(r, "df_t", df_t);
    }
    Ok(())
}

/// `cs var_case var_exp [if] [in] [fweight] [, by(varname) or exact woolf tb level(#) ...]`.
#[allow(clippy::too_many_lines)]
fn exec_cs(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_spec: Option<(String, bool)> = None;
    let mut want_or = false;
    let mut want_woolf = false;
    let mut want_tb = false;
    let mut want_exact_p = false;
    let mut want_nohom = false;
    let mut want_nocrude = false;
    let mut level = crate::runtime::ado_spine::confidence_level(session);

    for opt in parse_options(opts_raw)? {
        let l = opt.raw_name.as_str();
        if l == "by" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "by() requires a variable name"))?;
            by_spec = Some(parse_epi_by_opt(arg)?);
        } else if l == "or" {
            want_or = true;
        } else if opt_matches(l, "exact", 1) {
            want_exact_p = true;
        } else if opt_matches(l, "woolf", 1) {
            want_woolf = true;
        } else if l == "tb" {
            want_tb = true;
        } else if opt_matches(l, "nohom", 3) {
            want_nohom = true;
        } else if opt_matches(l, "nocrude", 3) {
            want_nocrude = true;
        } else if opt_matches(l, "level", 1) {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid level({raw})")))?;
            if !(10.0..=99.99).contains(&v) {
                return Err(SessionError::runtime(
                    198,
                    "level() must be between 10 and 99.99 inclusive",
                ));
            }
            level = v;
        } else if opt_matches(l, "crude", 1) {
            // Accepted display flag.
        } else if opt_matches(l, "binomial", 3)
            || l == "pool"
            || opt_matches(l, "standard", 3)
            || opt_matches(l, "istandard", 4)
            || opt_matches(l, "estandard", 4)
        {
            return Err(SessionError::not_implemented(format!(
                "cs option {}",
                opt.raw_name
            )));
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.raw_name),
            ));
        }
    }
    if want_woolf && !want_or {
        return Err(SessionError::runtime(
            198,
            "option woolf not allowed without or",
        ));
    }
    let or_ci_method = if want_woolf {
        EpiOrCi::Woolf
    } else if want_tb {
        EpiOrCi::TestBased
    } else {
        EpiOrCi::Cornfield
    };
    let tb = want_tb;

    let (strata, all_totals) = collect_epi_strata(
        session,
        main,
        by_spec.as_ref().map(|(v, m)| (v.as_str(), *m)),
    )?;
    if by_spec.is_none() {
        let (a, b, c, d) = strata[0];
        post_unstrat_cs(
            session,
            a as f64,
            b as f64,
            c as f64,
            d as f64,
            want_or,
            or_ci_method,
            tb,
            want_exact_p,
            level,
        );
        return Ok(());
    }

    // Stratified Mantel-Haenszel cohort analysis.
    let alpha = 1.0 - level / 100.0;
    let z = inv_std_normal(1.0 - 0.5 * alpha);
    // Black-box StataNow/SE 19.5: `cs, by()` computes crude RR/OR and AFP over all `if`/`in`
    // rows (including missing `by()` values), while MH stratified terms use nonmissing `by()`.
    let (tot_a, tot_b, tot_c, tot_d) = all_totals;
    let (taf, tbf, tcf, tdf) = (tot_a as f64, tot_b as f64, tot_c as f64, tot_d as f64);
    let tm1 = taf + tbf;
    let tm0 = tcf + tdf;
    let tn1 = taf + tcf;
    let tn0 = tbf + tdf;
    let tn_tot = tm1 + tm0;

    // Crude cohort AFP (posted by both `cs, by()` and `cs, by() or`).
    let crude_rr = if tn1 > 0.0 && tn0 > 0.0 && tbf > 0.0 {
        Some((taf / tn1) / (tbf / tn0))
    } else {
        None
    };
    let afp = crude_rr.and_then(|rr_v| {
        let p0 = tbf / tn0;
        let p_tot = tm1 / tn_tot;
        if rr_v >= 1.0 {
            (p_tot > 0.0).then_some((p_tot - p0) / p_tot)
        } else {
            Some((tn1 / tn_tot) * (1.0 - rr_v))
        }
    });

    if want_or {
        let (mut r_sum, mut s_sum) = (0.0_f64, 0.0_f64);
        let (mut pr_sum, mut ps_qr_sum, mut qs_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut mh_num, mut mh_den) = (0.0_f64, 0.0_f64);
        for &(a, b, c, d) in &strata {
            let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
            let n_i = af + bf + cf + df;
            if n_i <= 0.0 {
                continue;
            }
            let (m1_i, m0_i, n1_i, n0_i) = (af + bf, cf + df, af + cf, bf + df);
            let r_i = af * df / n_i;
            let s_i = bf * cf / n_i;
            let p_i = (af + df) / n_i;
            let q_i = (bf + cf) / n_i;
            r_sum += r_i;
            s_sum += s_i;
            pr_sum += p_i * r_i;
            ps_qr_sum += p_i * s_i + q_i * r_i;
            qs_sum += q_i * s_i;
            if n_i > 1.0 {
                mh_num += af - (m1_i * n1_i) / n_i;
                mh_den += (m1_i * m0_i * n1_i * n0_i) / (n_i * n_i * (n_i - 1.0));
            }
        }
        let or_mh = (s_sum > 0.0).then_some(r_sum / s_sum);
        let chi2 = (mh_den > 0.0).then_some((mh_num * mh_num) / mh_den);
        let (lb_or, ub_or) = if tb {
            if let (Some(or_v), Some(c2)) = (or_mh, chi2)
                && or_v > 0.0
                && c2 > 0.0
            {
                let e = z / c2.sqrt();
                let lo = or_v.powf(1.0 - e);
                let hi = or_v.powf(1.0 + e);
                (Some(lo.min(hi)), Some(lo.max(hi)))
            } else {
                (None, None)
            }
        } else if let Some(or_v) = or_mh
            && r_sum > 0.0
            && s_sum > 0.0
        {
            let var = pr_sum / (2.0 * r_sum * r_sum)
                + ps_qr_sum / (2.0 * r_sum * s_sum)
                + qs_sum / (2.0 * s_sum * s_sum);
            if var.is_finite() && var >= 0.0 {
                let se = var.sqrt();
                (Some(or_v * (-z * se).exp()), Some(or_v * (z * se).exp()))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        // Black-box StataNow/SE 19.5: `cs, by() or` sets `r(df) = k_est - 1` where `k_est`
        // counts strata with a finite stratum OR (`b > 0 && c > 0`, including `OR_i = 0` when
        // `a == 0` or `d == 0`), while `r(chi2_mh)` sums Woolf weights over all-positive strata.
        let (df_hom, chi2_mh) = if !want_nohom && let Some(or_v) = or_mh {
            let ln_mh = (or_v > 0.0).then(|| or_v.ln());
            let mut k_est = 0usize;
            let mut q_val = 0.0_f64;
            for &(a, b, c, d) in &strata {
                if b > 0 && c > 0 {
                    k_est += 1;
                    if let Some(lmh) = ln_mh
                        && a > 0
                        && d > 0
                    {
                        let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
                        let w = 1.0 / (1.0 / af + 1.0 / bf + 1.0 / cf + 1.0 / df);
                        let ln_or_i = ((af * df) / (bf * cf)).ln();
                        q_val += w * (ln_or_i - lmh).powi(2);
                    }
                }
            }
            if k_est >= 2 {
                (Some((k_est - 1) as f64), Some(q_val))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let crude_chi2 = if tm1 > 0.0 && tm0 > 0.0 && tn1 > 0.0 && tn0 > 0.0 {
            let num = taf * tdf - tbf * tcf;
            Some(tn_tot * num * num / (tm1 * tm0 * tn1 * tn0))
        } else {
            None
        };
        let crude = if tm1 > 0.0 && tm0 > 0.0 && tn1 > 0.0 && tn0 > 0.0 && tbf > 0.0 && tcf > 0.0 {
            Some((taf * tdf) / (tbf * tcf))
        } else {
            None
        };
        let (lb_crude, ub_crude) =
            compute_or_ci(taf, tbf, tcf, tdf, crude_chi2, or_ci_method, alpha, z);
        let r = session.r_returns_mut();
        r.clear();
        if !want_nocrude {
            epi_set_opt(r, "crude", crude);
            epi_set_opt(r, "lb_crude", lb_crude);
            epi_set_opt(r, "ub_crude", ub_crude);
            epi_set_opt(r, "afp", afp);
        }
        epi_set_opt(r, "chi2", chi2);
        epi_set_opt(r, "or", or_mh);
        epi_set_opt(r, "lb_or", lb_or);
        epi_set_opt(r, "ub_or", ub_or);
        if !want_nohom {
            epi_set_opt(r, "df", df_hom);
            epi_set_opt(r, "chi2_mh", chi2_mh);
        }
        return Ok(());
    }

    // Stratified Mantel-Haenszel risk ratio (Greenland-Robins CI & homogeneity test).
    let (mut r_rr, mut s_rr, mut p_rr) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &(a, b, c, d) in &strata {
        let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
        let n_i = af + bf + cf + df;
        if n_i <= 0.0 {
            continue;
        }
        let (m1_i, n1_i, n0_i) = (af + bf, af + cf, bf + df);
        r_rr += af * n0_i / n_i;
        s_rr += bf * n1_i / n_i;
        p_rr += (m1_i * n1_i * n0_i - af * bf * n_i) / (n_i * n_i);
    }
    let rr_mh = (s_rr > 0.0).then_some(r_rr / s_rr);
    let (lb_rr, ub_rr) = if let Some(rr_v) = rr_mh
        && r_rr > 0.0
        && s_rr > 0.0
    {
        let var = p_rr / (r_rr * s_rr);
        if var.is_finite() && var >= 0.0 {
            let se = var.sqrt();
            (Some(rr_v * (-z * se).exp()), Some(rr_v * (z * se).exp()))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    // Black-box StataNow/SE 19.5: `cs, by()` sets `r(df) = k_est - 1` where `k_est` counts
    // strata with a finite stratum RR (`b > 0 && a + c > 0 && b + d > 0`, including `a == 0`
    // where `RR_i = 0` and `c == 0 && d == 0` where `RR_i = 1`), while `r(chi2_mh)` sums
    // inverse-variance terms over strata with `a > 0 && b > 0 && var_i > 0`.
    let (df_hom, chi2_mh) = if !want_nohom && let Some(rr_v) = rr_mh {
        let ln_mh = (rr_v > 0.0).then(|| rr_v.ln());
        let mut k_est = 0usize;
        let mut q_val = 0.0_f64;
        for &(a, b, c, d) in &strata {
            if b > 0 && a + c > 0 && b + d > 0 {
                k_est += 1;
                if let Some(lmh) = ln_mh
                    && a > 0
                {
                    let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
                    let (n1_i, n0_i) = (af + cf, bf + df);
                    let var_i = cf / (af * n1_i) + df / (bf * n0_i);
                    if var_i > 0.0 {
                        let ln_rr_i = ((af / n1_i) / (bf / n0_i)).ln();
                        q_val += (ln_rr_i - lmh).powi(2) / var_i;
                    }
                }
            }
        }
        if k_est >= 2 {
            (Some((k_est - 1) as f64), Some(q_val))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    let (lb_crude, ub_crude) = if let Some(rr_v) = crude_rr
        && tot_a > 0
        && tot_b > 0
    {
        if tb {
            let crude_chi2_mh = if tm1 > 0.0 && tm0 > 0.0 && tn1 > 0.0 && tn0 > 0.0 && tn_tot > 1.0
            {
                let num = taf * tdf - tbf * tcf;
                let v = (tn_tot - 1.0) * num * num / (tm1 * tm0 * tn1 * tn0);
                (v > 0.0).then_some(v)
            } else {
                None
            };
            if let Some(c2) = crude_chi2_mh {
                let e = z / c2.sqrt();
                let lo = rr_v.powf(1.0 - e);
                let hi = rr_v.powf(1.0 + e);
                (Some(lo.min(hi)), Some(lo.max(hi)))
            } else {
                (None, None)
            }
        } else {
            let se = (tcf / (taf * tn1) + tdf / (tbf * tn0)).sqrt();
            (Some(rr_v * (-z * se).exp()), Some(rr_v * (z * se).exp()))
        }
    } else {
        (None, None)
    };

    let r = session.r_returns_mut();
    r.clear();
    if !want_nocrude {
        epi_set_opt(r, "crude", crude_rr);
        epi_set_opt(r, "lb_crude", lb_crude);
        epi_set_opt(r, "ub_crude", ub_crude);
        epi_set_opt(r, "afp", afp);
    }
    epi_set_opt(r, "rr", rr_mh);
    epi_set_opt(r, "lb_rr", lb_rr);
    epi_set_opt(r, "ub_rr", ub_rr);
    if !want_nohom {
        epi_set_opt(r, "df", df_hom);
        epi_set_opt(r, "chi2_mh", chi2_mh);
    }
    Ok(())
}

// =============================================================================================
// Immediate confidence intervals: `cii means` / `cii proportions` / `cii variances`
// =============================================================================================

/// Black-box StataNow/SE 19.5 integer count bound for `cii`: counts `< 1e16` are accepted
/// (`9007199254740992` / `9007199254740994` -> `rc = 0`), while `>= 1e16` returns `r(7)`.
const CII_MAX_INT: f64 = 1e16;
/// Stata's `invchi2` degrees-of-freedom upper limit (`2^54 = 18_014_398_509_481_984`).
const CII_MAX_CHI2_DF: f64 = 18_014_398_509_481_984.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CiiPropMethod {
    Exact,
    Wald,
    Wilson,
    Agresti,
    Jeffreys,
}

fn parse_cii_level(raw: Option<&str>) -> Result<f64, SessionError> {
    let s = raw.unwrap_or("").trim();
    let v: f64 = s
        .parse()
        .map_err(|_| SessionError::runtime(198, format!("invalid level({s})")))?;
    if !(10.0..=99.99).contains(&v) {
        return Err(SessionError::runtime(
            198,
            "level() must be between 10 and 99.99 inclusive",
        ));
    }
    Ok(v)
}

fn parse_cii_f64(
    session: &StataSession,
    tok: &str,
    propagate_111: bool,
    str_scalar_111: bool,
    reject_bare_var: bool,
) -> Result<f64, SessionError> {
    let stripped = tok
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(tok)
        .trim();
    if let Ok(v) = stripped.parse::<f64>()
        && v.is_finite()
    {
        return Ok(v);
    }
    // From version 14.1 on, reject bare dataset variable names (exact or unambiguous abbreviations,
    // even when shadowed by a scalar of the same name) as `r(198)` — excluding the varlist
    // keyword `_all` (which Stata treats as an unknown identifier `r(111)`). Under legacy
    // syntax, bare variable names evaluate as `var[1]`.
    let is_bare_ident = !stripped.is_empty()
        && stripped != "_all"
        && stripped
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && stripped
            .as_bytes()
            .first()
            .is_some_and(|&b| b.is_ascii_alphabetic() || b == b'_');
    if reject_bare_var
        && is_bare_ident
        && resolve_varlist(session.dataset(), stripped, false).is_ok()
    {
        return Err(SessionError::runtime(
            198,
            format!("variable '{tok}' not allowed in immediate command cii"),
        ));
    }
    match crate::runtime::expr::eval_scalar_expr(session, stripped) {
        Ok(StataScalar::Float(v)) if v.is_finite() => Ok(v),
        Ok(StataScalar::String(s)) => {
            let t = s.trim();
            if let Ok(v) = t.parse::<f64>()
                && v.is_finite()
            {
                return Ok(v);
            }
            if str_scalar_111 {
                if t.is_empty() {
                    return Err(SessionError::runtime(198, "invalid syntax"));
                }
                let is_missing_lit = t == "."
                    || (t.len() == 2 && t.starts_with('.') && t.as_bytes()[1].is_ascii_lowercase());
                if t.starts_with('.') && !is_missing_lit {
                    return Err(SessionError::runtime(198, "invalid syntax"));
                }
                let starts_numeric_tok = t
                    .split_whitespace()
                    .next()
                    .and_then(|first| first.parse::<f64>().ok())
                    .is_some_and(f64::is_finite);
                if !is_missing_lit && !starts_numeric_tok {
                    return Err(SessionError::runtime(111, format!("'{tok}' not found")));
                }
            }
            Err(SessionError::runtime(
                7,
                format!("'{tok}' found where number expected"),
            ))
        }
        Err(e) if propagate_111 && e.rc() == 111 => Err(e),
        _ => Err(SessionError::runtime(
            7,
            format!("'{tok}' found where number expected"),
        )),
    }
}

fn parse_cii_int(
    session: &StataSession,
    tok: &str,
    propagate_111: bool,
    reject_bare_var: bool,
) -> Result<f64, SessionError> {
    let v = parse_cii_f64(session, tok, propagate_111, false, reject_bare_var)?;
    if v.fract() != 0.0 || v.abs() >= CII_MAX_INT {
        return Err(SessionError::runtime(
            7,
            format!("'{tok}' found where integer expected"),
        ));
    }
    Ok(v)
}

/// Hang-free, panic-free Cornish-Fisher `chi2(df)` quantile for `df >= 1e5` (error `< 1e-13`).
fn cii_chi2_cornish_fisher(df: f64, z: f64) -> Option<f64> {
    let s = (2.0 * df).sqrt();
    let z2 = z * z;
    let val = df + s * z + (2.0 / 3.0) * (z2 - 1.0) + (z * z2 - 7.0 * z) / (9.0 * s)
        - (6.0 * z2 * z2 + 14.0 * z2 - 32.0) / (405.0 * df);
    (val.is_finite() && val >= 0.0).then_some(val)
}

/// Hang-free `invchi2(df, p_lower)` across the full valid Stata `df <= 2^54` domain.
fn cii_inv_chi2_lower(df: f64, p_lower: f64) -> Option<f64> {
    use statrs::distribution::{ChiSquared, ContinuousCDF};
    if !(df > 0.0 && df <= CII_MAX_CHI2_DF && p_lower > 0.0 && p_lower < 1.0) {
        return None;
    }
    if df >= 1e5 {
        let z = -inv_std_normal(1.0 - p_lower);
        return cii_chi2_cornish_fisher(df, z);
    }
    ChiSquared::new(df)
        .ok()
        .map(|d| d.inverse_cdf(p_lower))
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Hang-free `invchi2tail(df, p_upper)` across the full valid Stata `df <= 2^54` domain.
fn cii_inv_chi2_upper(df: f64, p_upper: f64) -> Option<f64> {
    use statrs::distribution::{ChiSquared, ContinuousCDF};
    if !(df > 0.0 && df <= CII_MAX_CHI2_DF && p_upper > 0.0 && p_upper < 1.0) {
        return None;
    }
    if df >= 1e5 {
        let z = inv_std_normal(1.0 - p_upper);
        return cii_chi2_cornish_fisher(df, z);
    }
    ChiSquared::new(df)
        .ok()
        .map(|d| d.inverse_cdf(1.0 - p_upper))
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Hang-free `invibeta(a, b, p_lower)`: uses the 2nd-order Gamma/chi2 limit when one shape
/// dominates by `>= 1e6` (avoiding `ln_gamma(a + b)` cancellation at `b = 2^53`), and the exact
/// Beta/F identity `a / (a + b * F^-1_{2b, 2a}(p_lower))` via `eval_inv_f_tail_pub` otherwise.
fn cii_inv_beta_lower(a: f64, b: f64, p_lower: f64) -> Option<f64> {
    if b >= 1e6 * a {
        let g = 0.5 * cii_inv_chi2_lower(2.0 * a, p_lower)?;
        let val = g / (b + 0.5 * (a - 1.0) + 0.5 * g);
        return val.is_finite().then(|| val.clamp(0.0, 1.0));
    }
    if a >= 1e6 * b {
        let g = 0.5 * cii_inv_chi2_upper(2.0 * b, p_lower)?;
        let val = 1.0 - g / (a + 0.5 * (b - 1.0) + 0.5 * g);
        return val.is_finite().then(|| val.clamp(0.0, 1.0));
    }
    let f = crate::runtime::expr_ext::eval_inv_f_tail_pub(2.0 * b, 2.0 * a, p_lower)?;
    let val = a / (a + b * f);
    val.is_finite().then(|| val.clamp(0.0, 1.0))
}

/// Hang-free `invibeta(a, b, 1 - p_upper)`: uses the 2nd-order Gamma/chi2 limit when one shape
/// dominates by `>= 1e6`, and the cancellation-free upper-tail Beta/F identity
/// `(a * F^-1_{2a, 2b}(p_upper)) / (b + a * F^-1_{2a, 2b}(p_upper))` otherwise.
fn cii_inv_beta_upper(a: f64, b: f64, p_upper: f64) -> Option<f64> {
    if b >= 1e6 * a {
        let g = 0.5 * cii_inv_chi2_upper(2.0 * a, p_upper)?;
        let val = g / (b + 0.5 * (a - 1.0) + 0.5 * g);
        return val.is_finite().then(|| val.clamp(0.0, 1.0));
    }
    if a >= 1e6 * b {
        let g = 0.5 * cii_inv_chi2_lower(2.0 * b, p_upper)?;
        let val = 1.0 - g / (a + 0.5 * (b - 1.0) + 0.5 * g);
        return val.is_finite().then(|| val.clamp(0.0, 1.0));
    }
    let f = crate::runtime::expr_ext::eval_inv_f_tail_pub(2.0 * a, 2.0 * b, p_upper)?;
    let af = a * f;
    let val = af / (b + af);
    val.is_finite().then(|| val.clamp(0.0, 1.0))
}

/// Whether `ci` and `cii` have the syntax without `means`, `proportions` and `variances`.
///
/// Black-box Stata 19.5: the version in force decides, also in a program after `version 15, user`.
/// The new syntax came with 14.1, and at 14 it is an error.
pub(crate) fn has_old_ci_syntax(session: &StataSession) -> bool {
    session.version_num() < 14.1
}

/// Exact limits of the mean of a Poisson variable with `events` in `exposure`.
pub(crate) fn poisson_limits(events: f64, exposure: f64, alpha: f64) -> [Option<f64>; 2] {
    let lb = if events == 0.0 {
        Some(0.0)
    } else {
        cii_inv_chi2_lower(2.0 * events, 0.5 * alpha).map(|c| 0.5 * c / exposure)
    };
    // Guard `events + 1` against `2^53 + 1 == 2^53` f64 absorption so `events = 2^53` yields
    // `df_hi = 2^54 + 2 > CII_MAX_CHI2_DF` (`ub = .`), matching live StataNow/SE 19.5.
    let ub = if events >= 9_007_199_254_740_992.0 {
        None
    } else {
        cii_inv_chi2_upper(2.0 * (events + 1.0), 0.5 * alpha).map(|c| 0.5 * c / exposure)
    };
    [lb, ub]
}

fn run_cii_means(
    session: &mut StataSession,
    args: &[&str],
    poisson: bool,
    level: f64,
    post_level: bool,
    legacy: bool,
) -> Result<(), SessionError> {
    let alpha = 1.0 - level / 100.0;
    let reject_var = !legacy;

    if poisson {
        if args.len() != 2 {
            return Err(SessionError::runtime(
                198,
                "cii means, poisson requires 2 arguments (#exposure #events)",
            ));
        }
        let exp_v = parse_cii_f64(session, args[0], true, !legacy, reject_var)?;
        if exp_v <= 0.0 {
            return Err(SessionError::runtime(198, "exposure must be positive"));
        }
        // Check `events < 0` (`r(198)`) before the integer/rate check (`r(7)`), matching live
        // StataNow/SE 19.5 (`cii means 100 -1.5, poisson` and `-1e16` -> `r(198)`). Just like
        // `cii proportions`, `0 < #events < 1` is treated as an incidence rate rounded to the
        // nearest integer count `round(#exposure * #rate)`.
        let raw_events = parse_cii_f64(session, args[1], legacy, false, reject_var)?;
        if raw_events < 0.0 {
            return Err(SessionError::runtime(
                198,
                "number of events must be nonnegative",
            ));
        }
        let events = if raw_events > 0.0 && raw_events < 1.0 {
            (exp_v * raw_events).round()
        } else if raw_events.fract() != 0.0 || raw_events.abs() >= CII_MAX_INT {
            return Err(SessionError::runtime(
                7,
                format!("'{}' found where integer expected", args[1]),
            ));
        } else {
            raw_events
        };
        let mean = events / exp_v;
        let se = events.sqrt() / exp_v;
        let [lb, ub] = poisson_limits(events, exp_v, alpha);

        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("N", StataScalar::Float(exp_v));
        r.set_scalar("mean", StataScalar::Float(mean));
        r.set_scalar("se", StataScalar::Float(se));
        epi_set_opt(r, "lb", lb);
        epi_set_opt(r, "ub", ub);
        if post_level {
            r.set_scalar("level", StataScalar::Float(level));
        }
        session.write_output_line(&interval(&Interval {
            method: Some((60, "Poisson exact")),
            count: ("Exposure", exp_v),
            estimate: ("Mean", mean),
            se: Some(se),
            bounds: [lb, ub].map(|bound| bound.unwrap_or(f64::NAN)),
            level,
            one_sided: (events == 0.0).then_some((100.0 + level) / 2.0),
            notes: Vec::new(),
        }));
        return Ok(());
    }

    if args.len() != 3 {
        return Err(SessionError::runtime(
            198,
            "cii means requires 3 arguments (#obs #mean #sd)",
        ));
    }
    // From version 14.1 on, check `n < 1` (`r(198)`) before the integer check (`r(7)`); under
    // the older syntax, check integer (`r(7)`) before `n < 1`.
    let n = if legacy {
        let v = parse_cii_int(session, args[0], true, false)?;
        if v < 1.0 {
            return Err(SessionError::runtime(
                198,
                "number of observations must be at least 1",
            ));
        }
        v
    } else {
        let v = parse_cii_f64(session, args[0], true, true, true)?;
        if v < 1.0 {
            return Err(SessionError::runtime(
                198,
                "number of observations must be at least 1",
            ));
        }
        if v.fract() != 0.0 || v.abs() >= CII_MAX_INT {
            return Err(SessionError::runtime(
                7,
                format!("'{}' found where integer expected", args[0]),
            ));
        }
        v
    };
    let mean = parse_cii_f64(session, args[1], true, false, reject_var)?;
    let sd = parse_cii_f64(session, args[2], true, false, reject_var)?;
    if sd <= 0.0 {
        return Err(SessionError::runtime(
            198,
            "standard deviation must be positive",
        ));
    }
    let se = sd / n.sqrt();
    let (lb, ub) = if n == 1.0 {
        (None, None)
    } else {
        let t_crit = crate::runtime::expr_ext::eval_inv_t_tail_pub(n - 1.0, 0.5 * alpha)
            .ok_or_else(|| SessionError::runtime(198, "invalid degrees of freedom"))?;
        (Some(mean - t_crit * se), Some(mean + t_crit * se))
    };

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::Float(n));
    r.set_scalar("mean", StataScalar::Float(mean));
    r.set_scalar("se", StataScalar::Float(se));
    epi_set_opt(r, "lb", lb);
    epi_set_opt(r, "ub", ub);
    if post_level {
        r.set_scalar("level", StataScalar::Float(level));
    }
    session.write_output_line(&interval(&Interval {
        method: None,
        count: ("Obs", n),
        estimate: ("Mean", mean),
        se: Some(se),
        bounds: [lb, ub].map(|bound| bound.unwrap_or(f64::NAN)),
        level,
        one_sided: None,
        notes: Vec::new(),
    }));
    Ok(())
}

fn run_cii_proportions(
    session: &mut StataSession,
    args: &[&str],
    method: CiiPropMethod,
    level: f64,
    post_proportion: bool,
    post_level: bool,
    legacy: bool,
) -> Result<(), SessionError> {
    if args.len() != 2 {
        return Err(SessionError::runtime(
            198,
            "cii proportions requires 2 arguments (#obs #succ)",
        ));
    }
    let reject_var = !legacy;
    let n = parse_cii_int(session, args[0], true, reject_var)?;
    if n < 1.0 {
        return Err(SessionError::runtime(
            198,
            "number of observations must be at least 1",
        ));
    }
    let raw_succ = parse_cii_f64(session, args[1], legacy, false, reject_var)?;
    if raw_succ < 0.0 {
        return Err(SessionError::runtime(
            198,
            "success count must be nonnegative",
        ));
    }
    // Black-box StataNow/SE 19.5: `0 < #succ < 1` is treated as a proportion rounded to the
    // nearest integer count `round(n * p)`; non-integer or `>= 1e16` values `>= 1` return `r(7)`
    // before the `> #obs` (`r(198)`) check (e.g. `cii proportions 100 100.5` -> `r(7)`).
    let k = if raw_succ > 0.0 && raw_succ < 1.0 {
        (n * raw_succ).round()
    } else if raw_succ.fract() != 0.0 || raw_succ >= CII_MAX_INT {
        return Err(SessionError::runtime(
            7,
            format!("'{}' found where integer expected", args[1]),
        ));
    } else if raw_succ > n {
        return Err(SessionError::runtime(
            198,
            "success count must not exceed #obs",
        ));
    } else {
        raw_succ
    };

    let alpha = 1.0 - level / 100.0;
    let p = k / n;
    let se = (p * (1.0 - p) / n).sqrt();
    let z = inv_std_normal(1.0 - 0.5 * alpha);
    let mut truncated = [false; 2];
    let mut inside = |lo: f64, hi: f64| {
        truncated = [lo < 0.0, hi > 1.0];
        (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0))
    };
    let (lb, ub) = match method {
        CiiPropMethod::Exact => {
            let lo = if k == 0.0 {
                0.0
            } else {
                cii_inv_beta_lower(k, n - k + 1.0, 0.5 * alpha)
                    .ok_or_else(|| SessionError::runtime(198, "invalid beta parameters"))?
            };
            let hi = if k == n {
                1.0
            } else {
                cii_inv_beta_upper(k + 1.0, n - k, 0.5 * alpha)
                    .ok_or_else(|| SessionError::runtime(198, "invalid beta parameters"))?
            };
            (lo, hi)
        }
        CiiPropMethod::Wald => inside(p - z * se, p + z * se),
        CiiPropMethod::Wilson => {
            let z2 = z * z;
            let den = 1.0 + z2 / n;
            let center = (p + z2 / (2.0 * n)) / den;
            let half = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt() / den;
            (
                (center - half).clamp(0.0, 1.0),
                (center + half).clamp(0.0, 1.0),
            )
        }
        CiiPropMethod::Agresti => {
            let z2 = z * z;
            let n_t = n + z2;
            let p_t = (k + 0.5 * z2) / n_t;
            let half = z * (p_t * (1.0 - p_t) / n_t).sqrt();
            inside(p_t - half, p_t + half)
        }
        CiiPropMethod::Jeffreys => {
            let lo = if k == 0.0 {
                0.0
            } else {
                cii_inv_beta_lower(k + 0.5, n - k + 0.5, 0.5 * alpha)
                    .ok_or_else(|| SessionError::runtime(198, "invalid beta parameters"))?
            };
            let hi = if k == n {
                1.0
            } else {
                cii_inv_beta_upper(k + 0.5, n - k + 0.5, 0.5 * alpha)
                    .ok_or_else(|| SessionError::runtime(198, "invalid beta parameters"))?
            };
            (lo, hi)
        }
    };

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::Float(n));
    r.set_scalar("mean", StataScalar::Float(p));
    if post_proportion {
        r.set_scalar("proportion", StataScalar::Float(p));
    }
    r.set_scalar("se", StataScalar::Float(se));
    r.set_scalar("lb", StataScalar::Float(lb));
    r.set_scalar("ub", StataScalar::Float(ub));
    if post_level {
        r.set_scalar("level", StataScalar::Float(level));
    }
    let (start, title) = match method {
        CiiPropMethod::Exact => (60, "Binomial exact"),
        CiiPropMethod::Wald => (60, "Binomial Wald"),
        CiiPropMethod::Wilson => (64, "Wilson"),
        CiiPropMethod::Agresti => (60, "Agresti\u{2013}Coull"),
        CiiPropMethod::Jeffreys => (63, "Jeffreys"),
    };
    let name = title.rsplit(' ').next().unwrap_or(title);
    let notes = [
        (truncated[0], "0 at the lower"),
        (truncated[1], "1 at the upper"),
    ]
    .iter()
    .filter(|(cut, _)| *cut)
    .map(|(_, end)| format!("Note: The {name} CI was truncated at {end} endpoint."))
    .collect();
    let ends = matches!(method, CiiPropMethod::Exact) && (k == 0.0 || k == n);
    session.write_output_line(&interval(&Interval {
        method: Some((start, title)),
        count: ("Obs", n),
        estimate: (if legacy { "Mean" } else { "Proportion" }, p),
        se: Some(se),
        bounds: [lb, ub],
        level,
        one_sided: ends.then_some((100.0 + level) / 2.0),
        notes,
    }));
    Ok(())
}

fn run_cii_variances(
    session: &mut StataSession,
    args: &[&str],
    want_sd: bool,
    level: f64,
) -> Result<(), SessionError> {
    if args.len() != 2 {
        return Err(SessionError::runtime(
            198,
            "cii variances requires 2 arguments (#obs #var_or_sd)",
        ));
    }
    let n = parse_cii_int(session, args[0], false, true)?;
    if n < 2.0 {
        return Err(SessionError::runtime(
            198,
            "number of observations must be at least 2",
        ));
    }
    let val = parse_cii_f64(session, args[1], false, false, true)?;
    if val <= 0.0 {
        return Err(SessionError::runtime(
            198,
            "variance/standard deviation must be positive",
        ));
    }
    let alpha = 1.0 - level / 100.0;
    let df = n - 1.0;
    let var = if want_sd { val * val } else { val };
    let chi2_hi = cii_inv_chi2_upper(df, 0.5 * alpha)
        .ok_or_else(|| SessionError::runtime(198, "invalid degrees of freedom"))?;
    let chi2_lo = cii_inv_chi2_lower(df, 0.5 * alpha)
        .ok_or_else(|| SessionError::runtime(198, "invalid degrees of freedom"))?;
    let lb_v = df * var / chi2_hi;
    let ub_v = df * var / chi2_lo;

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::Float(n));
    if want_sd {
        r.set_scalar("sd", StataScalar::Float(val));
        r.set_scalar("Var", StataScalar::Float(var));
        r.set_scalar("lb", StataScalar::Float(lb_v.sqrt()));
        r.set_scalar("ub", StataScalar::Float(ub_v.sqrt()));
    } else {
        r.set_scalar("Var", StataScalar::Float(var));
        r.set_scalar("lb", StataScalar::Float(lb_v));
        r.set_scalar("ub", StataScalar::Float(ub_v));
    }
    r.set_scalar("level", StataScalar::Float(level));
    let shown = |x: f64| if want_sd { x.sqrt() } else { x };
    session.write_output_line(&interval(&Interval {
        method: None,
        count: ("Obs", n),
        estimate: (if want_sd { "Std. dev." } else { "Variance" }, val),
        se: None,
        bounds: [lb_v, ub_v].map(shown),
        level,
        one_sided: None,
        notes: Vec::new(),
    }));
    Ok(())
}

/// `[R] ci` immediate form: `cii means|proportions|variances ...`, and below version 14.1 the older
/// syntax.
#[allow(clippy::too_many_lines)]
fn exec_cii(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // Stata's `cii` clears `r()` before validation so failed invocations leave empty `r()`.
    session.r_returns_mut().clear();
    let (main_raw, opts_raw) = split_options(rest);
    let toks: Vec<&str> = main_raw.split_whitespace().collect();
    if toks.is_empty() {
        return Err(SessionError::runtime(198, "cii requires a subcommand"));
    }
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut seen_level = false;

    if has_old_ci_syntax(session) {
        let mut poisson = false;
        let mut binomial = false;
        let mut prop_method: Option<CiiPropMethod> = None;
        for opt in parse_options(opts_raw)? {
            let l = opt.raw_name.as_str();
            if opt_matches(l, "poisson", 1) && opt.arg.is_none() {
                if poisson {
                    return Err(SessionError::runtime(198, "option poisson repeated"));
                }
                poisson = true;
            } else if opt_matches(l, "binomial", 1) && opt.arg.is_none() {
                if binomial {
                    return Err(SessionError::runtime(198, "option binomial repeated"));
                }
                binomial = true;
            } else if opt_matches(l, "exact", 1) && opt.arg.is_none() {
                if prop_method.replace(CiiPropMethod::Exact).is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one binomial CI method may be specified",
                    ));
                }
            } else if opt_matches(l, "wald", 2) && opt.arg.is_none() {
                if prop_method.replace(CiiPropMethod::Wald).is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one binomial CI method may be specified",
                    ));
                }
            } else if opt_matches(l, "wilson", 1) && opt.arg.is_none() {
                if prop_method.replace(CiiPropMethod::Wilson).is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one binomial CI method may be specified",
                    ));
                }
            } else if opt_matches(l, "agresti", 1) && opt.arg.is_none() {
                if prop_method.replace(CiiPropMethod::Agresti).is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one binomial CI method may be specified",
                    ));
                }
            } else if opt_matches(l, "jeffreys", 1) && opt.arg.is_none() {
                if prop_method.replace(CiiPropMethod::Jeffreys).is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one binomial CI method may be specified",
                    ));
                }
            } else if opt_matches(l, "level", 1) {
                if seen_level {
                    return Err(SessionError::runtime(198, "option level() repeated"));
                }
                seen_level = true;
                level = parse_cii_level(opt.arg.as_deref())?;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed", opt.raw_name),
                ));
            }
        }
        // `means` and the other words of the new syntax are unknown names, `r(111)`.
        parse_cii_f64(session, toks[0], true, false, false)?;
        if poisson {
            if prop_method.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "poisson may not be combined with binomial CI methods",
                ));
            }
            return run_cii_means(session, &toks, true, level, false, true);
        }
        if toks.len() == 3 && !binomial && prop_method.is_none() {
            return run_cii_means(session, &toks, false, level, false, true);
        }
        if toks.len() == 2 {
            return run_cii_proportions(
                session,
                &toks,
                prop_method.unwrap_or(CiiPropMethod::Exact),
                level,
                false,
                false,
                true,
            );
        }
        return Err(SessionError::runtime(
            198,
            "invalid legacy cii argument count",
        ));
    }

    let sub = toks[0];

    if sub.len() >= 4 && "means".starts_with(sub) {
        let mut poisson = false;
        let mut normal = false;
        for opt in parse_options(opts_raw)? {
            let l = opt.raw_name.as_str();
            if opt_matches(l, "poisson", 1) {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(198, "poisson takes no argument"));
                }
                if poisson {
                    return Err(SessionError::runtime(198, "option poisson repeated"));
                }
                poisson = true;
            } else if l == "normal" {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(198, "normal takes no argument"));
                }
                if normal {
                    return Err(SessionError::runtime(198, "option normal repeated"));
                }
                normal = true;
            } else if opt_matches(l, "level", 1) {
                if seen_level {
                    return Err(SessionError::runtime(198, "option level() repeated"));
                }
                seen_level = true;
                level = parse_cii_level(opt.arg.as_deref())?;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed", opt.raw_name),
                ));
            }
        }
        if poisson && normal {
            return Err(SessionError::runtime(
                198,
                "options normal and poisson may not be combined",
            ));
        }
        run_cii_means(session, &toks[1..], poisson, level, true, false)?;
        let citype = if poisson { "poisson" } else { "normal" };
        session.r_returns_mut().set_macro("citype", citype);
        return Ok(());
    }

    if sub.len() >= 4 && "proportions".starts_with(sub) {
        let mut method: Option<CiiPropMethod> = None;
        for opt in parse_options(opts_raw)? {
            let l = opt.raw_name.as_str();
            let chosen = if opt_matches(l, "exact", 3) {
                Some(CiiPropMethod::Exact)
            } else if l == "wald" {
                Some(CiiPropMethod::Wald)
            } else if l == "wilson" {
                Some(CiiPropMethod::Wilson)
            } else if opt_matches(l, "agresti", 1) {
                Some(CiiPropMethod::Agresti)
            } else if opt_matches(l, "jeffreys", 1) {
                Some(CiiPropMethod::Jeffreys)
            } else if opt_matches(l, "level", 1) {
                if seen_level {
                    return Err(SessionError::runtime(198, "option level() repeated"));
                }
                seen_level = true;
                level = parse_cii_level(opt.arg.as_deref())?;
                None
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed", opt.raw_name),
                ));
            };
            if let Some(m) = chosen {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        format!("{} takes no argument", opt.raw_name),
                    ));
                }
                if method.replace(m).is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one binomial CI method may be specified",
                    ));
                }
            }
        }
        let method = method.unwrap_or(CiiPropMethod::Exact);
        run_cii_proportions(session, &toks[1..], method, level, true, true, false)?;
        let citype = match method {
            CiiPropMethod::Exact => "exact",
            CiiPropMethod::Wald => "wald",
            CiiPropMethod::Wilson => "wilson",
            CiiPropMethod::Agresti => "agresti",
            CiiPropMethod::Jeffreys => "jeffreys",
        };
        session.r_returns_mut().set_macro("citype", citype);
        return Ok(());
    }

    if sub.len() >= 3 && "variances".starts_with(sub) {
        let mut want_sd = false;
        for opt in parse_options(opts_raw)? {
            let l = opt.raw_name.as_str();
            if l == "sd" {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(198, "sd takes no argument"));
                }
                if want_sd {
                    return Err(SessionError::runtime(198, "option sd repeated"));
                }
                want_sd = true;
            } else if opt_matches(l, "level", 1) {
                if seen_level {
                    return Err(SessionError::runtime(198, "option level() repeated"));
                }
                seen_level = true;
                level = parse_cii_level(opt.arg.as_deref())?;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed", opt.raw_name),
                ));
            }
        }
        run_cii_variances(session, &toks[1..], want_sd, level)?;
        session.r_returns_mut().set_macro("citype", "normal");
        return Ok(());
    }

    Err(SessionError::runtime(
        198,
        format!("invalid cii syntax near '{sub}'"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(mut state: u64) -> impl FnMut(usize) -> usize {
        move |n| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize % n
        }
    }

    fn long(name: &str, cells: impl Iterator<Item = Option<usize>>) -> StataVariable {
        let cell =
            |x: Option<usize>| x.map_or(PackedLong::MISSING_DOT, |x| PackedLong::finite(x as i32));
        StataVariable::new(
            name,
            ColumnData::Long(cells.map(cell).collect::<Vec<_>>().into()),
        )
    }

    /// Whether the groups are mixed enough or not, the numbers behind `sort` have to be those after
    /// a real sort by the groups and one of the values of each group.
    #[test]
    fn tabstat_counts_the_sorts_of_mixed_groups() {
        let mut below = random(5);
        let mut found_mixed = 0;
        for case in 0..400 {
            let rows = 1 + below(600);
            let (levels, values) = (1 + below(4), 1 + below(50));
            let rising = below(4) == 0;
            let by: Vec<usize> = (0..rows).map(|_| below(levels)).collect();
            let mut data = StataDataset::with_obs(rows);
            data.add_variable(long("g", by.iter().map(|&g| Some(g))))
                .unwrap();
            for name in ["x", "z"] {
                let cells: Vec<Option<usize>> = (0..rows)
                    .map(|row| match below(9) {
                        0 => None,
                        _ if rising => Some(row),
                        _ => Some(below(values)),
                    })
                    .collect();
                data.add_variable(long(name, cells.into_iter())).unwrap();
            }
            let mut session = StataSession::new(".");
            session.set_dataset(data);
            let data = session.dataset();
            let kept: Vec<usize> = (0..rows).filter(|_| below(10) > 0).collect();
            if kept.is_empty() {
                continue;
            }
            let groups = data.group_rows_sorted(&[0], &kept);
            let columns = vec![data.variables()[1].data(), data.variables()[2].data()];
            let start = session.sort_stream();

            let mut number = vec![None; rows];
            for (group, members) in groups.iter().enumerate() {
                members.iter().for_each(|&row| number[row] = Some(group));
            }
            let keys = sort_keys(rows, [long("group", number.into_iter())]);
            let order = session.sort_order_of(&keys, &[0], 0, rows, false);
            let order = order.unwrap_or_else(|| (0..rows).collect());
            let mut first = 0;
            for size in groups.iter().map(<[usize]>::len).chain([kept.len()]) {
                // The last part is all of them.
                let part = if first == kept.len() {
                    0..size
                } else {
                    first..first + size
                };
                first = part.end;
                for column in &columns {
                    let values = order[part.clone()]
                        .iter()
                        .filter_map(|&row| column.get_num(row));
                    session.inner_value_sort(values.filter_map(StataNum::finite));
                }
            }
            let expected = session.sort_stream();

            session.set_sort_stream(start);
            let by = "g".to_string();
            count_tabstat_sorts(
                &session,
                Some(&by),
                Some(&groups),
                &kept,
                Some(&columns),
                true,
            );
            assert_eq!(session.sort_stream(), expected, "case {case}");
            found_mixed += usize::from(counts_of_mixed_groups(groups.iter(), &columns).is_some());
        }
        assert!((40..360).contains(&found_mixed), "{found_mixed}");
    }

    #[test]
    fn a_look_at_some_rows_never_finds_too_many_values() {
        let mut below = random(6);
        let mut found = [0; 2];
        for _ in 0..200 {
            let (rows, levels) = (1 + below(5000), 1 + below(20));
            let cells: Vec<usize> = (0..rows).map(|_| below(levels)).collect();
            let kept: Vec<usize> = (0..rows).filter(|_| below(3) > 0).collect();
            let values: std::collections::BTreeSet<usize> =
                kept.iter().map(|&row| cells[row]).collect();
            let column = long("x", cells.into_iter().map(Some));
            let many = has_ten_values(column.data(), &kept);
            assert!(!many || values.len() >= 10);
            found[usize::from(many)] += 1;
        }
        assert!(found.iter().all(|&n| n > 40), "{found:?}");
    }
}

#[cfg(test)]
mod odds_tails {
    use super::{OddsTails, ln_gamma_lanczos};

    /// Leaving out what is zero gives the bits of a sum over all counts.
    #[test]
    fn tails_have_the_bits_of_all_counts() {
        let mut state = 88_172_645_463_325_252_u64;
        let mut draw = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 9) % n
        };
        let (mut left_out, mut zero) = (0, 0);
        for round in 0..200 {
            let size = [4, 60, 900, 5000][round % 4];
            let mut cell = || 1 + u128::from(draw(size));
            let (a, b, c, d) = (cell(), cell(), cell(), cell());
            let big = [0, 0, 0, 0, 1_000_000, 100_000_000_000, 4_000_000_000_000][draw(7) as usize];
            let (m1, m0, n1) = (a + b, c + d + big, a + c);
            let (low, high) = (n1.saturating_sub(m0), m1.min(n1));
            let log_weight = |k: u128| {
                -ln_gamma_lanczos((k + 1) as f64)
                    - ln_gamma_lanczos((m1 - k + 1) as f64)
                    - ln_gamma_lanczos((n1 - k + 1) as f64)
                    - ln_gamma_lanczos((m0 + k - n1) as f64 + 1.0)
            };
            let mut tails = OddsTails::new(low, high, a, m0 + m1, log_weight);
            let log_or = ((a * (d + big)) as f64 / (b * c) as f64).ln();
            for _ in 0..8 {
                let log_psi =
                    log_or + (draw(2000) as f64 - 1000.0) / [100.0, 1e3, 1e4][draw(3) as usize];
                let upper = draw(2) == 0;
                let at = |k: u128| log_weight(k) + (k as f64) * log_psi;
                let most = (low..=high).map(at).fold(f64::NEG_INFINITY, f64::max);
                let (mut all, mut part) = (0.0, 0.0);
                for k in low..=high {
                    let w = (at(k) - most).exp();
                    all += w;
                    if (upper && k >= a) || (!upper && k <= a) {
                        part += w;
                    }
                }
                let wanted: f64 = part / all;
                let found = tails.probability(log_psi, upper);
                assert_eq!(
                    found.to_bits(),
                    wanted.to_bits(),
                    "{a} {b} {c} {d} {big} {log_psi}"
                );
                left_out += usize::from((tails.weights.len() as u128) < high - low + 1);
                zero += usize::from(wanted == 0.0);
            }
        }
        assert!(left_out > 100 && zero > 0, "{left_out} {zero}");
    }
}

#[cfg(test)]
mod noncentral_t_tests {
    use super::{inv_central_t, ln_gamma_lanczos, reg_inc_beta, t_test_power};

    /// The numbers are those of Stata 19.5. The first two kinds of designs are those of sums that ended too early: far above
    /// their largest term, and at a term of zero between others.
    #[test]
    fn powers_are_those_of_stata() {
        let one_mean = |n: f64, delta: f64, alpha: f64, onesided: bool| {
            t_test_power(n - 1.0, delta * n.sqrt(), alpha, onesided, false)
        };
        for (n, delta, alpha, onesided, wanted) in [
            (125.0, 0.4, 0.38, true, 0.999_984_487_593_701),
            (137.0, 0.4, 0.38, true, 0.999_993_944_867_694),
            (138.0, 0.4, 0.38, true, 0.999_994_401_194_176),
            (2.0, 85.0, 0.005, false, 0.654_882_941_713_31),
        ] {
            let power = one_mean(n, delta, alpha, onesided);
            assert!((power - wanted).abs() < 1e-11, "{n} {delta}: {power}");
        }
        let two_means = |n: f64, delta: f64| {
            t_test_power(2.0 * n - 2.0, delta / (2.0 / n).sqrt(), 0.05, false, false)
        };
        let power = two_means(6.0, 1.279_397_349_422_684_5);
        assert!((power - 0.516_698_545_502).abs() < 1e-11, "{power}");
    }

    /// The power grows with the sample, also where the sum starts far above its largest term.
    #[test]
    fn the_power_of_a_larger_sample_is_larger() {
        for (delta, alpha, most) in [(0.4, 0.38, 160), (0.4, 0.49, 120), (0.9, 0.2, 45)] {
            let mut before = 0.0;
            for n in 2..most {
                let n = f64::from(n);
                let power = t_test_power(n - 1.0, delta * n.sqrt(), alpha, true, false);
                assert!(power > before, "{delta} {alpha} {n}: {before} {power}");
                before = power;
            }
        }
    }

    /// Where the terms of the series change their sign, one of them may be zero, which must not end it.
    #[test]
    fn a_zero_between_other_terms_does_not_end_the_series() {
        let mut crossings = 0;
        for df in [10.0, 20.0, 50.0, 98.0] {
            for k in [1.0, 2.0, 3.0, 7.0] {
                let at = inv_central_t(0.975, df);
                let x = at * at / (at * at + df);
                let share = reg_inc_beta(k + 0.5, 0.5 * df, x) / reg_inc_beta(k + 1.0, 0.5 * df, x);
                let root = (ln_gamma_lanczos(k + 1.5) - ln_gamma_lanczos(k + 1.0)).exp() * share;
                let zero = 2_f64.sqrt() * root;
                crossings += usize::from(0.5 * zero * zero >= k + 1.0);
                let power = |ncp: f64| t_test_power(df, ncp, 0.05, false, false);
                let (below, above) = (power(zero * (1.0 - 1e-6)), power(zero * (1.0 + 1e-6)));
                for step in -8..=8 {
                    let ncp = zero * (1.0 + f64::from(step) * 1e-14);
                    let p = power(ncp);
                    assert!(
                        below < p && p < above,
                        "{df} {k} {step}: {below} {p} {above}"
                    );
                }
            }
        }
        assert!(crossings >= 8, "{crossings}");
    }
}

#[cfg(test)]
mod sizes_of_mean_tests {
    use super::{halve, inv_std_normal, solve_continuous_sample_size, t_test_power};
    use std::cell::Cell;

    fn random(mut state: u64) -> impl FnMut() -> f64 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        }
    }

    /// Every halving, also those that change nothing.
    fn halve_to_the_end(
        mut lo: f64,
        mut hi: f64,
        steps: usize,
        is_below: impl Fn(f64) -> bool,
    ) -> f64 {
        for _ in 0..steps {
            let mid = 0.5 * (lo + hi);
            if is_below(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    #[test]
    fn halving_may_end_when_no_number_is_left_between() {
        let mut draw = random(88_172_645_463_325_252);
        let mut ended_early = 0;
        for case in 0..2_000 {
            let hi = 10_f64.powf(8.0 * draw() - 2.0);
            let (lo, at) = (
                if case % 2 == 0 { 0.0 } else { 0.3 * hi },
                1.1 * hi * draw(),
            );
            let looks = Cell::new(0);
            let is_below = |x: f64| {
                looks.set(looks.get() + 1);
                x < at
            };
            let found = halve(lo, hi, 90, is_below);
            ended_early += usize::from(looks.get() < 60);
            let judge = halve_to_the_end(lo, hi, 90, |x| x < at);
            assert_eq!(found.to_bits(), judge.to_bits(), "{lo} {hi} {at}");
            let other_way = halve_to_the_end(lo, hi, 90, |x| x >= at);
            assert_eq!(
                halve(lo, hi, 90, |x| x >= at).to_bits(),
                other_way.to_bits()
            );
        }
        assert!(ended_early > 1_500, "{ended_early}");
    }

    #[test]
    fn whole_sizes_are_those_of_the_full_search() {
        let mut draw = random(2_463_534_242);
        let (mut found, mut looks) = (0, 0);
        for case in 0..90 {
            let (is_one_sample, onesided) = (case % 3 == 0, case % 4 == 0);
            let alpha = [0.05, 0.01, 0.1, 1e-5][(4.0 * draw()) as usize];
            let target = 0.3 + 0.69 * draw();
            let ratio = if is_one_sample {
                0.0
            } else {
                [1.0, 2.0, 0.3, 1.7][(4.0 * draw()) as usize]
            };
            let delta = 10_f64.powf(1.8 * draw() - 1.6);
            let z = inv_std_normal(1.0 - if onesided { alpha } else { 0.5 * alpha })
                + inv_std_normal(target);
            let (min_n, guess) = if is_one_sample {
                (1.000_001, (z / delta).powi(2).max(2.0))
            } else {
                let least = 2.0 / (1.0 + ratio) + 1e-6;
                (
                    least,
                    ((z / delta).powi(2) * (1.0 + 1.0 / ratio)).max(least),
                )
            };
            let shape = |n: f64| {
                if is_one_sample {
                    (n - 1.0, delta * n.sqrt())
                } else {
                    (
                        n + n * ratio - 2.0,
                        delta / (1.0 / n + 1.0 / (n * ratio)).sqrt(),
                    )
                }
            };
            let calls = Cell::new(0);
            let power = |n: f64| {
                calls.set(calls.get() + 1);
                let (df, ncp) = shape(n);
                t_test_power(df, ncp, alpha, onesided, false)
            };
            let whole = super::whole_sample_size(min_n, guess, target, shape, power);
            let Some(whole) = whole else { continue };
            found += 1;
            looks += calls.get();
            let judge = solve_continuous_sample_size(min_n, guess, target, power);
            assert_eq!(
                whole,
                judge.ceil(),
                "{judge}: {alpha} {target} {ratio} {delta} {onesided}"
            );
        }
        assert!(found > 60, "{found}");
        assert!(looks < 4 * found, "{looks} powers for {found} answers");
    }

    /// At such a size a term of the noncentral t distribution is zero.
    #[test]
    fn sizes_at_such_a_zero_are_those_of_the_full_search() {
        let (delta, target) = (1.279_397_349_422_684_5, 0.516_681_560_297_863);
        let shape = |n: f64| (2.0 * n - 2.0, delta / (2.0 / n).sqrt());
        let power = |n: f64| {
            let (df, ncp) = shape(n);
            t_test_power(df, ncp, 0.05, false, false)
        };
        assert!(power(6.0) > target);
        let found = super::whole_sample_size(1.000_001, 5.0, target, shape, power);
        assert_eq!(found, Some(6.0));
        let judge = solve_continuous_sample_size(1.000_001, 5.0, target, power);
        assert_eq!(judge.ceil(), 6.0);
    }

    /// The sizes are those of Stata 19.5: usual designs, and some where a sum that starts far above its largest term
    /// ends too early.
    #[test]
    fn sizes_are_those_of_stata() {
        for (delta, alpha, onesided, target, is_one_sample, size) in [
            (0.5, 0.05, false, 0.8, true, 34.0),
            (0.5, 0.05, false, 0.8, false, 64.0),
            (0.21, 0.5, false, 0.984_393_134_856, true, 181.0),
            (0.4, 0.38, true, 0.999_995, true, 140.0),
            (0.6, 0.3, true, 0.999_999_1, false, 157.0),
            (0.9, 0.2, true, 0.999_999_985, true, 51.0),
        ] {
            let shape = |n: f64| {
                if is_one_sample {
                    (n - 1.0, delta * n.sqrt())
                } else {
                    (2.0 * n - 2.0, delta / (2.0 / n).sqrt())
                }
            };
            let power = |n: f64| {
                let (df, ncp) = shape(n);
                t_test_power(df, ncp, alpha, onesided, false)
            };
            let level = if onesided { alpha } else { 0.5 * alpha };
            let z = inv_std_normal(1.0 - level) + inv_std_normal(target);
            let guess = (z / delta).powi(2) * if is_one_sample { 1.0 } else { 2.0 };
            let judge = solve_continuous_sample_size(1.000_001, guess, target, power);
            assert_eq!(judge.ceil(), size, "{delta} {alpha}: {judge}");
            if let Some(found) = super::whole_sample_size(1.000_001, guess, target, shape, power) {
                assert_eq!(found, size, "{delta} {alpha}");
            }
        }
    }

    /// With nearly no degrees of freedom no critical value is large enough, and nothing exceeds it.
    #[test]
    fn a_test_without_degrees_of_freedom_has_no_power() {
        for (alpha, onesided) in [(0.05, false), (0.7, false), (0.05, true), (0.49, true)] {
            for ncp in [0.3, 3.0, 30.0] {
                let power = t_test_power(1e-6, ncp, alpha, onesided, false);
                assert_eq!(power, 0.0, "{alpha} {onesided} {ncp}");
            }
        }
    }

    /// Where a whole number has the target power itself, or nearly so, the full search decides.
    #[test]
    fn close_calls_are_left_to_the_full_search() {
        let shape = |n: f64| (2.0 * n - 2.0, 0.5 / (2.0 / n).sqrt());
        let power = |n: f64| {
            let (df, ncp) = shape(n);
            t_test_power(df, ncp, 0.05, false, false)
        };
        for n in [20.0, 64.0, 65.0, 120.0] {
            for shift in [0.0, 1e-15, -1e-12, 1e-9] {
                let target = power(n) + shift;
                let size = super::whole_sample_size(1.000_001, n - 1.0, target, shape, power);
                assert_eq!(size, None, "{n} {shift}");
            }
            for (shift, size) in [(-1e-6, n), (1e-6, n + 1.0)] {
                let target = power(n) + shift;
                let found = super::whole_sample_size(1.000_001, n - 1.0, target, shape, power);
                assert_eq!(found, Some(size), "{n} {shift}");
            }
        }
    }
}
