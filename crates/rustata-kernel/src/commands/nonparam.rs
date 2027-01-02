//! Pure-Rust nonparametric, proportion, binomial, normality, and confidence-interval commands:
//! `ranksum`, `kwallis`, `median`, `spearman`, `prtest`/`prtesti`, `bitest`/`bitesti`,
//! `ci` (`means`/`proportions`/`variances`), `ameans`/`gmeans`/`hmeans`, and `swilk`.
//!
//! All statistics, tie corrections, and `r()` return names are clean-room implementations
//! verified black-box against local StataNow/SE 19.5.

use std::cell::Cell;
use std::cmp::Ordering;

use statrs::distribution::{ChiSquared, ContinuousCDF, Normal};

use crate::byte_text::display_text;
use crate::commands::data_glue::{numeric_as_listed, significance_level, values_in_rows};
use crate::commands::inspect::{abbreviated_name, first_columns, fit_cell};
use crate::commands::rank_correlation::rank_correlations;
use crate::commands::result_tables::{self, OnewayRow};
use crate::commands::stats::{
    UsedRows, has_old_ci_syntax, poisson_limits, resolve_varlist_as_listed,
};
use crate::commands::vars_egen::{label_key, lookup_value_label};
use crate::commands::{
    ParsedOption, RowSelection, eval_row_selection, extract_if_in, parse_options, resolve_varlist,
    resolve_varlist_repeats, split_options,
};
use crate::dataset::types::stata_f64_sort_key;
use crate::dataset::{
    ColumnData, ColumnLevels, StataNum, StataStorageType, StataValue, StataVariable,
    sort_key_row_pairs_with_threads, sort_numbers,
};
use crate::estimation::ml_common::f_tail;
use crate::estimation::ols_direct::exec_regress;
use crate::estimation::sample::{WeightKind, extract_weight_clause};
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, Expr, eval_expr, eval_scalar_expr, parse_expr,
};
use crate::runtime::expr_ext::{format_display_padded, ln_dbinom_loader};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

#[derive(Debug, Clone, PartialEq)]
enum GroupVal {
    Num(f64),
    Str(String),
}

impl Eq for GroupVal {}

impl PartialOrd for GroupVal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GroupVal {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_key(other)
    }
}

impl GroupVal {
    fn cmp_key(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => a.total_cmp(b),
            (Self::Str(a), Self::Str(b)) => {
                crate::byte_text::text_to_bytes(a).cmp(&crate::byte_text::text_to_bytes(b))
            }
            (Self::Num(_), Self::Str(_)) => Ordering::Less,
            (Self::Str(_), Self::Num(_)) => Ordering::Greater,
        }
    }

    fn label(&self) -> String {
        match self {
            Self::Num(v) => StataScalar::Float(*v).to_macro_string(),
            Self::Str(s) => crate::byte_text::display_text(s).into_owned(),
        }
    }
}

fn read_group_val(
    session: &StataSession,
    var_name: &str,
    row: usize,
) -> Result<Option<GroupVal>, SessionError> {
    let var = session
        .dataset()
        .variable(var_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
    Ok(match var.data().get(row) {
        Some(StataValue::Numeric(StataNum::Finite(v))) => Some(GroupVal::Num(v)),
        Some(StataValue::Str(s)) if !s.is_empty() => Some(GroupVal::Str(s)),
        Some(StataValue::StrBytes(b)) if !b.is_empty() => Some(GroupVal::Str(
            crate::byte_text::bytes_to_text(&b).into_owned(),
        )),
        Some(StataValue::StrL(v)) if !v.as_bytes().is_empty() => Some(GroupVal::Str(
            crate::byte_text::bytes_to_text(v.as_bytes()).into_owned(),
        )),
        _ => None,
    })
}

/// The numbers of a variable at the places of `used`, NaN where there is none. A text variable is
/// refused once there is a row to read.
fn numbers_at(
    session: &StataSession,
    var_name: &str,
    used: &UsedRows,
) -> Result<Vec<f64>, SessionError> {
    if !used.any() {
        return Ok(Vec::new());
    }
    let var = session
        .dataset()
        .variable(var_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
    if !var.storage_type().is_numeric() {
        return Err(SessionError::type_mismatch(format!(
            "variable {var_name} is string; numeric variable required"
        )));
    }
    Ok(used.values_or_nan(var.data()))
}

/// The numbers of a variable in the rows of `used`, in the order of the rows.
fn numbers_in(
    session: &StataSession,
    var_name: &str,
    used: &UsedRows,
) -> Result<Vec<f64>, SessionError> {
    let mut numbers = numbers_at(session, var_name, used)?;
    numbers.retain(|x| !x.is_nan());
    Ok(numbers)
}

/// The numbers of a variable in the rows of `used`, and their weights. Rows whose weight is 0 or
/// missing do not count.
fn weighted_numbers(
    session: &StataSession,
    var_name: &str,
    used: &UsedRows,
    weight: Option<(WeightKind, &Expr)>,
) -> Result<(Vec<f64>, Vec<f64>), SessionError> {
    let Some((kind, weight)) = weight else {
        let numbers = numbers_in(session, var_name, used)?;
        let weights = vec![1.0; numbers.len()];
        return Ok((numbers, weights));
    };
    let numbers = numbers_at(session, var_name, used)?;
    let (mut xs, mut ws) = (Vec::new(), Vec::new());
    for (place, row) in used.places().filter(|(place, _)| !numbers[*place].is_nan()) {
        if let Some(w) = row_weight(session, kind, weight, row)? {
            xs.push(numbers[place]);
            ws.push(w);
        }
    }
    Ok((xs, ws))
}

/// The weight of a row, or `None` if it is 0 or missing.
fn row_weight(
    session: &StataSession,
    kind: WeightKind,
    weight: &Expr,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let w = match eval_expr(weight, session, Some(row))?.as_num()? {
        StataNum::Finite(w) if w > 0.0 => w,
        StataNum::Finite(w) if w < 0.0 => {
            return Err(SessionError::runtime(402, "negative weights encountered"));
        }
        _ => return Ok(None),
    };
    if kind == WeightKind::Frequency && (w - w.round()).abs() > 1e-12 {
        return Err(SessionError::runtime(
            401,
            "may not use noninteger frequency weights",
        ));
    }
    Ok(Some(w))
}

/// The numbers of a variable by the groups of another one.
struct GroupedNumbers {
    /// In ascending order.
    groups: Vec<GroupVal>,
    /// In the order of the rows.
    numbers: Vec<f64>,
    /// The place in `groups` of each of the `numbers`.
    codes: Vec<u32>,
}

impl GroupedNumbers {
    /// Of the rows in `sample` that have a number and a group. `check` sees every number, also those
    /// without a group.
    fn read(
        session: &StataSession,
        var_name: &str,
        by_name: &str,
        sample: RowSelection,
        check: impl Fn(f64) -> Result<(), SessionError>,
    ) -> Result<Self, SessionError> {
        let data = session.dataset();
        let mut used = UsedRows::new(sample, data.n_obs());
        let numbers = numbers_at(session, var_name, &used)?;
        (numbers.iter().filter(|x| !x.is_nan())).try_for_each(|&x| check(x))?;
        let by = data
            .variable_index(by_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {by_name} not found")))?;
        used.unselect_nan(&numbers);
        used.unselect_missing(data.variables()[by].data());
        let levels = used.levels(data, by, session.processors());
        let group = |&row: &usize| read_group_val(session, by_name, row).transpose();
        let groups = levels.first_rows.iter().filter_map(group);
        let with_group = levels.codes.iter().zip(&numbers);
        let (codes, numbers) = with_group
            .filter(|(code, _)| **code != ColumnLevels::NONE)
            .unzip();
        Ok(Self {
            groups: groups.collect::<Result<_, _>>()?,
            numbers,
            codes,
        })
    }

    /// The numbers of the group at `place`.
    fn of_group(&self, place: usize) -> Vec<f64> {
        let with_code = self.codes.iter().zip(&self.numbers);
        let of_group = with_code.filter(|(code, _)| **code as usize == place);
        of_group.map(|(_, x)| *x).collect()
    }
}

/// Assign 1-based midranks to `values` (average rank for ties) and return `(ranks, tie_cubed_sum)`
/// where `tie_cubed_sum = sum_t (t^3 - t)`.
pub(super) fn midranks(values: &[f64]) -> (Vec<f64>, f64) {
    let n = values.len();
    let keys = values.iter().map(|x| stata_f64_sort_key(*x));
    let mut order: Vec<(u64, u32)> = keys.zip(0..).collect();
    sort_key_row_pairs_with_threads(&mut order, false, 1);
    let mut ranks = vec![0.0; n];
    let mut tie_sum = 0.0;
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && order[j].0 == order[i].0 {
            j += 1;
        }
        let t = (j - i) as f64;
        if j - i > 1 {
            tie_sum += t * t * t - t;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for (_, place) in &order[i..j] {
            ranks[*place as usize] = avg_rank;
        }
        i = j;
    }
    (ranks, tie_sum)
}

fn std_normal_cdf(z: f64) -> f64 {
    Normal::new(0.0, 1.0).map_or(f64::NAN, |d| d.cdf(z))
}

fn std_normal_sf(z: f64) -> f64 {
    Normal::new(0.0, 1.0).map_or(f64::NAN, |d| d.sf(z))
}

fn chi2_sf(df: f64, x: f64) -> f64 {
    if !x.is_finite() || x < 0.0 || !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    ChiSquared::new(df).map_or(f64::NAN, |d| d.sf(x))
}

fn inv_normal_two_sided(level: f64) -> f64 {
    let alpha = (100.0 - level) / 100.0;
    Normal::new(0.0, 1.0).map_or(1.959_963_984_540_054, |d| d.inverse_cdf(1.0 - 0.5 * alpha))
}

fn inv_t_two_sided(df: f64, level: f64) -> f64 {
    let alpha = (100.0 - level) / 100.0;
    crate::runtime::expr_ext::eval_inv_t_tail_pub(df, 0.5 * alpha).unwrap_or(f64::NAN)
}

fn parse_level(raw: &str) -> Result<f64, SessionError> {
    let v: f64 = raw
        .trim()
        .parse()
        .map_err(|_| SessionError::syntax(format!("level({raw}) invalid")))?;
    if !v.is_finite() || !(10.0..=99.99).contains(&v) {
        return Err(SessionError::runtime(
            198,
            "level() must be between 10 and 99.99 inclusive",
        ));
    }
    Ok(v)
}

/// The value of `option` if it is `level()`, in any short form, and not given before (`seen`).
/// Black-box Stata 19.5: `level()` without a number stands for the usual level.
fn level_option(
    session: &StataSession,
    option: &ParsedOption,
    seen: &mut bool,
) -> Result<f64, SessionError> {
    let is_level = !option.raw_name.is_empty() && "level".starts_with(&option.raw_name);
    let text = option.arg.as_deref().filter(|_| is_level && !*seen);
    let text = text.ok_or_else(|| SessionError::option_not_allowed(&option.raw_name))?;
    *seen = true;
    match text.trim() {
        "" => Ok(crate::runtime::ado_spine::confidence_level(session)),
        text => parse_level(text),
    }
}

/// The p-value of both tails from the smaller one. Without a statistic there is none: NaN stays NaN,
/// which `f64::min` would turn into 1.
fn both_tails(smaller: f64) -> f64 {
    match smaller.is_nan() {
        true => smaller,
        false => (2.0 * smaller).min(1.0),
    }
}

fn set_r_num(session: &mut StataSession, name: &str, val: f64) {
    if val.is_finite() {
        session
            .r_returns_mut()
            .set_scalar(name, StataScalar::Float(val));
    } else {
        session
            .r_returns_mut()
            .set_scalar(name, StataScalar::Missing(StataMissing::Dot));
    }
}

// =============================================================================================
// ranksum — Two-sample Wilcoxon rank-sum (Mann-Whitney) test
// =============================================================================================

/// `P(T <= t)` and `P(T >= t)` for the rank sum `T` of the observations `counted` marks, when
/// every choice of as many observations is equally likely.
///
/// Counts the subsets of each size and rank sum, of the smaller group and of the tail with the
/// observed sum only. Ranks are taken from the lowest up, which bounds the sums that can still
/// end in this tail.
fn exact_rank_sum(
    session: &StataSession,
    ranks: &[f64],
    counted: &[bool],
) -> Result<(f64, f64), SessionError> {
    let n = ranks.len();
    let size = counted.iter().filter(|&&c| c).count();
    let smaller = 2 * size <= n;
    let m = size.min(n - size);
    // Midranks in halves, or whole when there are no halves.
    let mut ranks: Vec<usize> = ranks.iter().map(|r| (2.0 * r) as usize).collect();
    if ranks.iter().all(|r| r % 2 == 0) {
        ranks.iter_mut().for_each(|r| *r /= 2);
    }
    let sum = |ranks: &[usize]| -> usize {
        let chosen = ranks.iter().zip(counted).filter(|(_, c)| **c == smaller);
        chosen.map(|(r, _)| r).sum()
    };
    let lower = sum(&ranks) * n <= ranks.iter().sum::<usize>() * m;
    if !lower {
        let ends = ranks.iter().max().unwrap_or(&0) + ranks.iter().min().unwrap_or(&0);
        ranks.iter_mut().for_each(|r| *r = ends - *r);
    }
    let observed = sum(&ranks);
    ranks.sort_unstable();
    let mut below = vec![0];
    for r in &ranks {
        below.push(below[below.len() - 1] + r);
    }
    // `counts[j][k]`: subsets of size `j` with the sum `below[j] + k`.
    let mut counts = vec![Vec::new(); m + 1];
    counts[0].push(1.0);
    for (i, &rank) in ranks.iter().enumerate() {
        session.check_cancelled()?;
        for j in (1.max((m + i + 1).saturating_sub(n))..=m.min(i + 1)).rev() {
            let rest = below[i + 1 + m - j] - below[i + 1];
            let Some(room) = observed.checked_sub(rest + below[j]) else {
                continue;
            };
            let shift = rank - ranks[j - 1];
            let (fewer, more) = counts.split_at_mut(j);
            let (fewer, more) = (&fewer[j - 1], &mut more[0]);
            let end = (fewer.len() + shift).min(room + 1);
            if more.len() < end {
                more.resize(end, 0.0);
            }
            for (to, from) in more[shift.min(end)..end].iter_mut().zip(fewer) {
                *to += *from;
            }
        }
    }
    let last = &counts[m][..=observed - below[m]];
    let all: f64 = (1..=m).fold(1.0, |all, i| all * (n - m + i) as f64 / i as f64);
    let tail: f64 = last.iter().sum::<f64>() / all;
    let other = 1.0 - tail + last[last.len() - 1] / all;
    Ok(if lower == smaller {
        (tail, other)
    } else {
        (other, tail)
    })
}

/// The sort of all rows by `name`, with the rows out of the sample behind the others. It has work
/// unless the sample is the first rows and these are in order.
fn count_sort_in_sample(session: &StataSession, sample: &RowSelection, name: &str) {
    let variable = session.dataset().variable(name);
    let in_order = sample.rows().enumerate().all(|(place, row)| {
        let rises = |v: &StataVariable| v.data().cmp_rows(row - 1, row).is_le();
        place == row && (row == 0 || variable.is_none_or(rises))
    });
    if !in_order {
        session.skip_sort(session.dataset().n_obs());
    }
}

/// Execute `ranksum varname [if] [in], by(groupvar) [porder exact]`.
///
/// Black-box Stata 19.5: the exact p-values come without `exact` for up to 200 observations,
/// with it for up to 1,000 (r(459) beyond), never with `noexact`.
pub fn exec_ranksum(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut byvar: Option<String> = None;
    let mut porder = false;
    let mut exact: Option<bool> = None;
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg.as_deref()) {
            ("by", Some(name)) if byvar.is_none() => byvar = Some(name.to_string()),
            ("porder", None) if !porder => porder = true,
            ("exact" | "noexact", None) if exact.is_none() => exact = Some(opt.name == "exact"),
            _ => {
                let what = format!("option {} not allowed", opt.raw_name);
                return Err(SessionError::syntax(what));
            }
        }
    }
    let by_raw = byvar.filter(|name| !name.is_empty());
    let by_raw = by_raw.ok_or_else(|| SessionError::syntax("option by() required"))?;
    let (var_raw, if_expr, in_range) = extract_if_in(main)?;
    if var_raw.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let one = |varlist: &str| match resolve_varlist_repeats(session.dataset(), varlist)?.as_slice()
    {
        [name] => Ok(name.clone()),
        _ => Err(SessionError::runtime(103, "too many variables specified")),
    };
    let (var_name, by_name) = (one(&var_raw)?, one(&by_raw)?);
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;

    session.r_returns_mut().clear();
    let variable = session.dataset().variable(&var_name);
    if variable.is_some_and(|var| var.storage_type().is_string()) {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let GroupedNumbers {
        groups,
        numbers,
        codes,
    } = GroupedNumbers::read(session, &var_name, &by_name, sample.clone(), |_| Ok(()))?;
    let refused = match groups.len() {
        0 => return Err(SessionError::runtime(2000, "no observations")),
        1 => "1 group found, 2 required",
        2 => "",
        _ => "more than 2 groups found, only 2 allowed",
    };
    if !refused.is_empty() {
        return Err(SessionError::runtime(499, refused));
    }
    let n = numbers.len();
    if exact == Some(true) && n > 1000 {
        let what = "number of observations must be <= 1,000 for exact option";
        return Err(SessionError::runtime(459, what));
    }
    count_sort_in_sample(session, &sample, &var_name);
    let (ranks, ties) = midranks(&numbers);
    let first: Vec<bool> = codes.iter().map(|code| *code == 0).collect();
    let sum_obs: f64 = (ranks.iter().zip(&first))
        .filter_map(|(r, f)| f.then_some(r))
        .sum();
    let nf = n as f64;
    let n1f = first.iter().filter(|&&f| f).count() as f64;
    let n2f = nf - n1f;
    let mean_r = 0.5 * (nf + 1.0);
    let sum_exp = n1f * mean_r;
    let sum_sq_dev: f64 = ranks.iter().map(|&r| (r - mean_r).powi(2)).sum();
    let var_a = (n1f * n2f / (nf * (nf - 1.0))) * sum_sq_dev;
    let z = (sum_obs - sum_exp) / var_a.sqrt();
    let pord_val = (sum_obs - 0.5 * n1f * (n1f + 1.0)) / (n1f * n2f);

    if porder {
        set_r_num(session, "porder", pord_val);
    }
    set_r_num(session, "N", nf);
    set_r_num(session, "N_1", n1f);
    set_r_num(session, "N_2", n2f);
    // Stata numbers the groups of a string variable.
    let group1 = if let GroupVal::Num(value) = groups[0] {
        value
    } else {
        1.0
    };
    set_r_num(session, "group1", group1);
    set_r_num(session, "sum_obs", sum_obs);
    set_r_num(session, "sum_exp", sum_exp);
    set_r_num(session, "Var_a", var_a);
    set_r_num(session, "z", z);
    // Without a variance there is no `z`.
    let [p, p_l, p_u] = match z.is_nan() {
        true => [z; 3],
        false => [
            (2.0 * std_normal_sf(z.abs())).min(1.0),
            std_normal_cdf(z),
            std_normal_sf(z),
        ],
    };
    set_r_num(session, "p", p);
    set_r_num(session, "p_l", p_l);
    set_r_num(session, "p_u", p_u);
    let mut p_exact = None;
    if exact.unwrap_or(n <= 200) {
        let (p_l, p_u) = exact_rank_sum(session, &ranks, &first)?;
        let both = (2.0 * p_l.min(p_u)).min(1.0);
        p_exact = Some(both);
        set_r_num(session, "p_exact", both);
        set_r_num(session, "p_l_exact", p_l);
        set_r_num(session, "p_u_exact", p_u);
    }

    let show = |x: f64, format: &str| {
        let number = if x.is_finite() {
            StataNum::Finite(x)
        } else {
            StataNum::Missing(StataMissing::Dot)
        };
        format_display_padded(number, format).unwrap_or_default()
    };
    let dataset = session.dataset();
    let labels = (dataset
        .variable(&by_name)
        .and_then(|v| v.value_label_name.as_ref()))
    .and_then(|name| dataset.value_labels().get(name));
    let label = |g: &GroupVal| match g {
        GroupVal::Num(x) => (labels.and_then(|l| l.get(&label_key(StataNum::Finite(*x))?)))
            .map_or_else(|| g.label(), |l| display_text(l).into_owned()),
        GroupVal::Str(_) => g.label(),
    };
    let texts = [label(&groups[0]), label(&groups[1])];
    let total = nf * mean_r;
    let rule = format!("{:-<13}+{:-<33}", "", "");
    let mut out = format!(
        "\nTwo-sample Wilcoxon rank-sum (Mann\u{2013}Whitney) test\n\n\
         {} |      Obs    Rank sum    Expected\n{rule}\n",
        fit_cell(&abbreviated_name(&display_text(&by_name), 12), 12, false)
    );
    for (name, count, sum, expected) in [
        (texts[0].as_str(), n1f, sum_obs, sum_exp),
        (&texts[1], n2f, total - sum_obs, total - sum_exp),
        ("Combined", nf, total, total),
    ] {
        if name == "Combined" && count == nf {
            out += &format!("{rule}\n");
        }
        let (sum, expected) = (show(sum, "%12.0g"), show(expected, "%12.0g"));
        // Twelve bytes, as in Stata, not twelve columns.
        let name = fit_cell(&name[..name.floor_char_boundary(12)], 12, false);
        out += &format!("{name} |{count:>9}{sum}{expected}\n");
    }
    let unadjusted = n1f * n2f * (nf + 1.0) / 12.0;
    let two = if unadjusted < 1e7 { "%10.2f" } else { "%10.0g" };
    out += &format!(
        "\nUnadjusted variance  {}\nAdjustment for ties  {}\n{:21}----------\nAdjusted variance    {}\n",
        show(unadjusted, two),
        show(if ties > 0.0 { var_a - unadjusted } else { 0.0 }, two),
        "",
        show(var_a, two)
    );
    let name = |name: &str| abbreviated_name(&display_text(name), 8);
    let (y, by) = (name(&var_name), name(&by_name));
    let [a, b] = [0, 1].map(|g| format!("{y}({by}=={})", texts[g]));
    out += &format!("\nH0: {a} = {b}\n         z = {}\n", show(z, "%6.3f"));
    out += &format!("Prob > |z| = {}\n", show(p, "%6.4f"));
    if let Some(p_exact) = p_exact {
        out += &format!("Exact prob = {}\n", show(p_exact, "%6.4f"));
    }
    if porder {
        out += &format!("\nP{{{a} > {b}}} = {}\n", show(pord_val, "%5.3f"));
    }
    if exact.is_none() && (201..=1000).contains(&n) {
        out += "\nNote: Exact p-value is not computed by default for sample sizes > 200.\n      \
                Use option exact to compute it.\n";
    }
    session.write_output_line(out.trim_end_matches('\n'));
    Ok(())
}

// =============================================================================================
// kwallis — Kruskal-Wallis equality-of-populations rank test
// =============================================================================================

/// The variable that `by(name)` means, by its name or a short one.
fn group_variable(session: &StataSession, name: &str) -> Result<String, SessionError> {
    let unknown = || SessionError::runtime(111, format!("variable {name} not found"));
    if name == "_all" || !crate::commands::is_confirmed_name(name) {
        return Err(unknown());
    }
    let found = resolve_varlist(session.dataset(), name, false)?;
    let [variable]: [String; 1] = found.try_into().map_err(|_| unknown())?;
    Ok(variable)
}

/// Execute `kwallis varname [if] [in], by(groupvar)`.
pub fn exec_kwallis(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut byvar: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        if opt.name.eq_ignore_ascii_case("by") {
            let a = opt.arg.as_deref().unwrap_or("").trim();
            if a.is_empty() {
                return Err(SessionError::syntax("by() requires a group variable"));
            }
            byvar = Some(a.to_string());
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on kwallis",
                opt.name
            )));
        }
    }
    let by_name = byvar.ok_or_else(|| SessionError::syntax("option by() required"))?;
    let (var_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), var_raw.trim(), false)?;
    let [var_name] = vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let by_name = group_variable(session, &by_name)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;

    let GroupedNumbers {
        groups,
        numbers,
        codes,
    } = GroupedNumbers::read(session, var_name, &by_name, sample, |_| Ok(()))?;
    if groups.len() < 2 {
        return Err(SessionError::runtime(2000, "insufficient groups"));
    }
    let nf = numbers.len() as f64;
    let (ranks, tie_sum) = midranks(&numbers);

    let mut rank_sums = vec![0.0; groups.len()];
    let mut counts = vec![0usize; groups.len()];
    for (&code, rank) in codes.iter().zip(&ranks) {
        rank_sums[code as usize] += rank;
        counts[code as usize] += 1;
    }
    let sum_sq_over_n: f64 = rank_sums
        .iter()
        .zip(&counts)
        .map(|(&s, &c)| s * s / (c as f64))
        .sum();
    let chi2 = (12.0 / (nf * (nf + 1.0))) * sum_sq_over_n - 3.0 * (nf + 1.0);
    let denom = 1.0 - tie_sum / (nf * nf * nf - nf);
    let chi2_adj = if denom > 0.0 { chi2 / denom } else { f64::NAN };
    let df = (groups.len() - 1) as f64;
    // Rounding can leave a statistic just below 0. With all values equal there is no adjusted one.
    let tail = |stat: f64| match stat.is_nan() {
        true => stat,
        false => chi2_sf(df, stat.max(0.0)),
    };
    let (p, p_adj) = (tail(chi2), tail(chi2_adj));

    session.r_returns_mut().clear();
    set_r_num(session, "df", df);
    set_r_num(session, "chi2", chi2);
    set_r_num(session, "chi2_adj", chi2_adj);
    set_r_num(session, "p", p);
    set_r_num(session, "p_adj", p_adj);

    session.write_output_line("Kruskal-Wallis equality-of-populations rank test");
    session.write_output_line(&format!(
        "  chi2 = {chi2:.3} with {df:.0} d.f. (probability = {p:.4})"
    ));
    session.write_output_line(&format!(
        "  chi2 with ties = {chi2_adj:.3} with {df:.0} d.f. (probability = {p_adj:.4})"
    ));
    Ok(())
}

// =============================================================================================
// median — Nonparametric k-sample test on the equality of medians
// =============================================================================================

/// Tables of [`exact_two_by_k`] for some of the groups, by their number of observations above the
/// median (which starts at the first field): each probability, up to a common factor, and the sum
/// over the tables that have it.
type PartialTables = (usize, Vec<Vec<(f64, f64)>>);

/// Add a group, whose probabilities are `group` (by its observations above the median, from
/// `start` on), to `tables`. Tables less likely than `least` are left out. `None` if there are too
/// many.
fn add_group(
    (from, tables): &PartialTables,
    (start, group): &(usize, Vec<f64>),
    least: f64,
) -> Option<PartialTables> {
    const MAX_TABLES: usize = 4_000_000;
    let n_tables: usize = tables.iter().map(Vec::len).sum();
    if n_tables.saturating_mul(group.len()) > MAX_TABLES {
        return None;
    }
    let mut next = vec![Vec::new(); tables.len() + group.len() - 1];
    for (i, list) in tables.iter().enumerate() {
        for (a, &p) in group.iter().enumerate() {
            let new = list.iter().map(|&(q, sum)| (q * p, sum * p));
            next[i + a].extend(new.filter(|&(q, _)| q >= least));
        }
    }
    for list in &mut next {
        list.sort_unstable_by(|x: &(f64, f64), y| x.0.total_cmp(&y.0));
        list.dedup_by(|x, kept| {
            let is_same = x.0 <= kept.0 * (1.0 + 1e-12);
            if is_same {
                kept.1 += x.1;
            }
            is_same
        });
    }
    Some((from + start, next))
}

/// Fisher's exact test for the counts `above` and `below` the median of each group: the two-sided
/// p-value (all tables with these margins that are not more likely than this one) and, for two
/// groups, the one-sided one. `None` if there are too many tables.
///
/// More than two groups are parted in two: each table of the first part meets those tables of the
/// second part that complete it, which are sorted by probability and have running sums.
fn exact_two_by_k(above: &[f64], below: &[f64]) -> Option<(f64, Option<f64>)> {
    const MAX_LOOKUPS: usize = 100_000_000;
    let n_above: f64 = above.iter().sum();
    let odds = n_above / below.iter().sum::<f64>();
    let n_above = n_above as usize;
    // Binomial probabilities, 1 for the most likely count. Their product is the probability of a
    // table up to a factor that all tables with these margins share.
    let groups: Vec<Vec<f64>> = (above.iter().zip(below))
        .map(|(&a, &b)| {
            let n = (a + b) as usize;
            let mode = (((a + b + 1.0) * odds / (1.0 + odds)) as usize).min(n);
            let mut p = vec![1.0; n + 1];
            for i in mode..n {
                p[i + 1] = p[i] * odds * (n - i) as f64 / (i + 1) as f64;
            }
            for i in (0..mode).rev() {
                p[i] = p[i + 1] * (i + 1) as f64 / (odds * (n - i) as f64);
            }
            p
        })
        .collect();
    let observed: f64 = (groups.iter().zip(above))
        .map(|(p, &a)| p[a as usize])
        .product();
    let limit = observed * (1.0 + 1e-7);
    let (mut unlikely, mut all) = (0.0, 0.0);

    if let [first, second] = groups.as_slice() {
        let (mut lower, mut upper) = (0.0, 0.0);
        let least = (n_above + 1).saturating_sub(second.len());
        for i in least..=n_above.min(first.len() - 1) {
            let p = first[i] * second[n_above - i];
            all += p;
            unlikely += if p <= limit { p } else { 0.0 };
            lower += if i as f64 <= above[0] { p } else { 0.0 };
            upper += if i as f64 >= above[0] { p } else { 0.0 };
        }
        // The tail on the side where the count deviates from the expected one. It need not be the
        // smaller one, which Stata takes only if the count is just as expected.
        let one_sided = match (above[0] * below[1]).total_cmp(&(above[1] * below[0])) {
            Ordering::Less => lower,
            Ordering::Greater => upper,
            Ordering::Equal => lower.min(upper),
        };
        return Some((unlikely / all, Some(one_sided / all)));
    }
    if observed == 0.0 {
        // Smaller than any number; Stata says 0, too.
        return Some((0.0, None));
    }

    // Only counts that are not too unlikely to matter, from the first one on.
    let least = (observed * 1e-25).max(f64::MIN_POSITIVE);
    let mut groups: Vec<(usize, Vec<f64>)> = (groups.iter())
        .map(|p| {
            let start = p.iter().take_while(|&&p| p < least).count();
            let kept = p[start..].iter().take_while(|&&p| p >= least);
            (start, kept.copied().collect())
        })
        .collect();
    groups.sort_by_key(|(_, p)| p.len());
    let (start, last) = groups.pop()?;
    let one_table = (0, vec![vec![(1.0, 1.0)]]);
    let (mut first, mut second) = (one_table.clone(), one_table);
    let (mut n_first, mut n_second) = (1, 1);
    for group in groups.iter().rev() {
        let (part, n_tables) = match n_second <= n_first {
            true => (&mut second, &mut n_second),
            false => (&mut first, &mut n_first),
        };
        *part = add_group(part, group, least)?;
        *n_tables = part.1.iter().map(Vec::len).sum();
    }
    if n_first.saturating_mul(last.len()) > MAX_LOOKUPS {
        return None;
    }
    for list in &mut second.1 {
        let mut sum = 0.0;
        for table in list {
            sum += table.1;
            table.1 = sum;
        }
    }
    let n_rest = n_above.checked_sub(start + first.0 + second.0)?;
    for (i, list) in first.1.iter().enumerate() {
        for (a, &p) in last.iter().enumerate().take((n_rest + 1).saturating_sub(i)) {
            let Some(rest) = second.1.get(n_rest - i - a) else {
                continue;
            };
            let Some(&(_, sum_rest)) = rest.last() else {
                continue;
            };
            let mut n = rest.len();
            for &(q, sum) in list {
                n = rest[..n].partition_point(|&(r, _)| q * p * r <= limit);
                unlikely += sum * p * n.checked_sub(1).map_or(0.0, |n| rest[n].1);
                all += sum * p * sum_rest;
            }
        }
    }
    Some((unlikely / all, None))
}

/// Execute `median varname [if] [in], by(groupvar) [medianties(below|above|drop|split) exact]`.
///
/// Black-box Stata 19.5: `r(p_exact)` and `r(p1_exact)` are always there, missing without `exact`
/// (the second one also with more than two groups).
pub fn exec_median(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut byvar: Option<String> = None;
    let mut ties_mode = "below".to_string();
    let mut exact = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        match l.as_str() {
            "by" => {
                let a = opt.arg.as_deref().unwrap_or("").trim();
                if a.is_empty() {
                    return Err(SessionError::syntax("by() requires a group variable"));
                }
                byvar = Some(a.to_string());
            }
            name if name.len() >= 3 && "medianties".starts_with(name) => {
                ties_mode = opt.arg.as_deref().unwrap_or("").trim().to_string();
                if !matches!(
                    ties_mode.as_str(),
                    "" | "below" | "above" | "drop" | "split"
                ) {
                    return Err(SessionError::syntax(format!(
                        "option medianties({ties_mode}) invalid"
                    )));
                }
            }
            name if "exact".starts_with(name) && opt.arg.is_none() => exact = true,
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed on median",
                    opt.name
                )));
            }
        }
    }
    let by_name = byvar.ok_or_else(|| SessionError::syntax("option by() required"))?;
    let (var_raw, if_expr, in_range) = extract_if_in(main)?;
    if var_raw.trim().is_empty() {
        return Err(SessionError::runtime(100, "varname required"));
    }
    let vars = resolve_varlist(session.dataset(), var_raw.trim(), false)?;
    let ([var_name], None) = (vars.as_slice(), by_name.split_once(' ')) else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let by_name = group_variable(session, &by_name)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;

    let GroupedNumbers {
        groups,
        numbers,
        codes,
    } = GroupedNumbers::read(session, var_name, &by_name, sample, |_| Ok(()))?;
    match groups.len() {
        0 => return Err(SessionError::runtime(2000, "no observations")),
        1 => {
            return Err(SessionError::runtime(
                499,
                "median needs at least two groups",
            ));
        }
        _ => {}
    }
    let mut sorted = numbers.clone();
    sort_numbers(&mut sorted);
    let m = sorted.len();
    let med = if m % 2 == 1 {
        sorted[m / 2]
    } else {
        0.5 * (sorted[m / 2 - 1] + sorted[m / 2])
    };

    let mut above = vec![0.0; groups.len()];
    let mut below = vec![0.0; groups.len()];
    let mut used_n = 0.0;
    for (&code, x) in codes.iter().zip(&numbers) {
        let gi = code as usize;
        match x.total_cmp(&med) {
            Ordering::Greater => {
                above[gi] += 1.0;
                used_n += 1.0;
            }
            Ordering::Less => {
                below[gi] += 1.0;
                used_n += 1.0;
            }
            Ordering::Equal => match ties_mode.as_str() {
                "above" => {
                    above[gi] += 1.0;
                    used_n += 1.0;
                }
                "drop" => {}
                "split" => {
                    above[gi] += 0.5;
                    below[gi] += 0.5;
                    used_n += 1.0;
                }
                _ => {
                    below[gi] += 1.0;
                    used_n += 1.0;
                }
            },
        }
    }
    // `medianties(drop)` can empty a group, which then does not count.
    (above, below) = (above.into_iter().zip(below))
        .filter(|(a, b)| a + b > 0.0)
        .unzip();
    let ng = above.len();
    let tot_above: f64 = above.iter().sum();
    let tot_below: f64 = below.iter().sum();
    let is_testable = ng > 1 && tot_above > 0.0 && tot_below > 0.0;
    let df = ng.saturating_sub(1) as f64;
    let (mut chi2, mut p) = (f64::NAN, f64::NAN);
    if is_testable {
        chi2 = 0.0;
        for (a, b) in above.iter().zip(&below) {
            let e_ab = (a + b) * tot_above / used_n;
            let e_be = (a + b) * tot_below / used_n;
            chi2 += (a - e_ab).powi(2) / e_ab + (b - e_be).powi(2) / e_be;
        }
        p = chi2_sf(df, chi2);
    }

    let (mut p_exact, mut p1_exact) = (f64::NAN, f64::NAN);
    if exact && is_testable {
        // Stata deals the ties out one by one, in an order that depends on its sort.
        if ties_mode == "split" && numbers.contains(&med) {
            return Err(SessionError::not_implemented(
                "median, exact medianties(split) with values at the median",
            ));
        }
        if ng > 80 {
            return Err(SessionError::runtime(134, "too many groups"));
        }
        let (two_sided, one_sided) = exact_two_by_k(&above, &below).ok_or_else(|| {
            SessionError::not_implemented("median, exact with so many groups and observations")
        })?;
        (p_exact, p1_exact) = (two_sided, one_sided.unwrap_or(f64::NAN));
    }

    let (mut chi2_cc, mut p_cc) = (f64::NAN, f64::NAN);
    if let (true, [a, b], [c, d]) = (is_testable, above.as_slice(), below.as_slice()) {
        // Stata corrects also where the difference is smaller than the correction.
        let num = (a * d - b * c).abs() - 0.5 * used_n;
        chi2_cc = used_n * num * num / ((a + b) * (c + d) * (a + c) * (b + d));
        p_cc = chi2_sf(1.0, chi2_cc);
    }

    session.r_returns_mut().clear();
    let or_missing = |n: f64| if n > 0.0 { n } else { f64::NAN };
    set_r_num(session, "N", or_missing(used_n));
    set_r_num(session, "groups", or_missing(ng as f64));
    set_r_num(session, "chi2", chi2);
    set_r_num(session, "p", p);
    if ng == 2 {
        set_r_num(session, "chi2_cc", chi2_cc);
        set_r_num(session, "p_cc", p_cc);
    }
    set_r_num(session, "p_exact", p_exact);
    set_r_num(session, "p1_exact", p1_exact);
    session.write_output_line("Median test");
    if is_testable {
        session.write_output_line(&format!(
            "  Pearson chi2({df:.0}) = {chi2:.4}   Pr = {p:.3}"
        ));
    }
    if p_exact.is_finite() {
        session.write_output_line(&format!("  Fisher's exact = {p_exact:.3}"));
    }
    if p1_exact.is_finite() {
        session.write_output_line(&format!("  1-sided Fisher's exact = {p1_exact:.3}"));
    }
    Ok(())
}

// =============================================================================================
// spearman — Spearman's rank correlation coefficients
// =============================================================================================

/// Execute `spearman varlist [if] [in] [, stats(...) pw print(...) star(...) bonferroni sidak]`.
pub fn exec_spearman(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut pairwise = false;
    let mut bonferroni = false;
    let mut sidak = false;
    let (mut star, mut print) = (None, None);
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        match l.as_str() {
            "pw" => pairwise = true,
            "bonferroni" | "bonf" | "bon" => bonferroni = true,
            "sidak" | "sid" => sidak = true,
            "star" => star = opt.arg.as_deref().and_then(significance_level),
            "print" => print = opt.arg.as_deref().and_then(significance_level),
            "stats" | "stat" | "matrix" => {}
            "exact" => {
                return Err(SessionError::not_implemented("spearman, exact"));
            }
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed on spearman",
                    opt.name
                )));
            }
        }
    }
    let (var_raw, if_expr, in_range) = extract_if_in(main)?;
    let (vars, strings) = numeric_as_listed(session, &var_raw)?;
    for v in strings {
        session.write_output_line(&format!("note: {v} ignored because string variable."));
    }
    if vars.len() < 2 {
        session.r_returns_mut().clear();
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let rows = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let mut used = UsedRows::new(rows, session.dataset().n_obs());
    let columns: Vec<&ColumnData> = (vars.iter())
        .filter_map(|v| Some(session.dataset().variable(v)?.data()))
        .collect();
    if !pairwise {
        for column in &columns {
            used.unselect_missing(column);
        }
    }
    let (mut pairs, counts) = rank_correlations(session.processors(), &columns, &used);
    // Black-box Stata 19.5: below version 18 the p-value is that of the t approximation, and the
    // results name no other.
    let is_old = session.version_num() < 18.0;
    if is_old {
        pairs.iter_mut().for_each(|pair| pair.p = pair.p_tdist);
    }

    let k = vars.len();
    let n_pairs = (k * (k - 1) / 2) as f64;
    let adjust_p = |p: f64| -> f64 {
        if !p.is_finite() {
            return p;
        }
        if bonferroni {
            (p * n_pairs).min(1.0)
        } else if sidak {
            (1.0 - (1.0 - p).powf(n_pairs)).min(1.0)
        } else {
            p
        }
    };

    let mut rho_mat = vec![1.0; k * k];
    let mut p_mat = vec![f64::NAN; k * k];
    let mut n_mat = vec![0.0; k * k];

    let mut last_pair = Vec::new();
    let mut in_order = pairs.iter();
    for i in 0..k {
        n_mat[i * k + i] = counts[i] as f64;
        for (j, pair) in ((i + 1)..k).zip(&mut in_order) {
            let p_adj = adjust_p(pair.p);
            for place in [i * k + j, j * k + i] {
                rho_mat[place] = pair.rho;
                p_mat[place] = p_adj;
                n_mat[place] = pair.rows as f64;
            }
            if (i, j) == (k - 2, k - 1) {
                last_pair = vec![
                    ("rho", pair.rho),
                    ("p", p_adj),
                    ("p_l", adjust_p(pair.p_l)),
                    ("p_u", adjust_p(pair.p_u)),
                    ("p_tdist", adjust_p(pair.p_tdist)),
                    ("skewness", pair.skewness),
                    ("kurtosis", pair.kurtosis),
                ];
                last_pair.truncate(if is_old { 2 } else { last_pair.len() });
            }
        }
    }

    let n_last = n_mat[k * k - 2];
    session.r_returns_mut().clear();
    if k == 2 && n_last < 2.0 {
        return Err(match n_last {
            0.0 => SessionError::runtime(2000, "no observations"),
            _ => SessionError::runtime(2001, "insufficient observations"),
        });
    }
    let cells = |values: &[f64]| -> Vec<MatrixCell> {
        let cell = |&v: &f64| match v.is_finite() {
            true => MatrixCell::Finite(v),
            false => MatrixCell::Missing(StataMissing::Dot),
        };
        values.iter().map(cell).collect()
    };
    let (rho, p, counts) = (cells(&rho_mat), cells(&p_mat), cells(&n_mat));
    set_r_num(session, "N", n_last);
    // Black-box Stata 19.5: the numbers of the last two variables, in a longer list too.
    if n_last > 0.0 {
        for (name, value) in &last_pair {
            set_r_num(session, name, *value);
        }
        if !is_old {
            session.r_returns_mut().set_macro("dist", "beta");
        }
    }
    if k == 2 {
        session.write_output_line(&format!("Number of obs = {n_last}"));
        session.write_output_line(&format!("Spearman's rho = {:.4}", last_pair[0].1));
        session.write_output_line(&format!("Prob > |t| = {:.4}", last_pair[1].1));
        return Ok(());
    }
    let table = result_tables::correlations(&result_tables::Correlations {
        names: &vars,
        corr: &rho,
        p: &p,
        counts: &counts,
        show_p: false,
        show_counts: false,
        star,
        print,
    });
    let stripes: Vec<(String, String)> = vars.iter().map(|v| (String::new(), v.clone())).collect();
    for (name, values) in [("Rho", rho), ("P", p), ("Nobs", counts)] {
        let matrix = StataMatrix::new(k, k, stripes.clone(), stripes.clone(), values);
        session.r_returns_mut().set_matrix(name, matrix);
    }
    session.write_output_line("Spearman's rank correlation matrix");
    session.write_output_line(&table);
    Ok(())
}

// =============================================================================================
// prtest / prtesti — Tests of proportions
// =============================================================================================

fn post_prtest_one(session: &mut StataSession, n: f64, p: f64, p0: f64, level: f64) {
    let z_crit = inv_normal_two_sided(level);
    let se = (p * (1.0 - p) / n).sqrt();
    let se0 = (p0 * (1.0 - p0) / n).sqrt();
    let z = if se0 > 0.0 { (p - p0) / se0 } else { f64::NAN };
    let lb = p - z_crit * se;
    let ub = p + z_crit * se;
    let p_l = std_normal_cdf(z);
    let p_u = std_normal_sf(z);
    let p_two = both_tails(std_normal_sf(z.abs()));

    session.r_returns_mut().clear();
    set_r_num(session, "N", n);
    set_r_num(session, "N_1", n);
    set_r_num(session, "P", p);
    set_r_num(session, "P_1", p);
    set_r_num(session, "se", se);
    set_r_num(session, "lb", lb);
    set_r_num(session, "ub", ub);
    set_r_num(session, "z", z);
    set_r_num(session, "p_l", p_l);
    set_r_num(session, "p", p_two);
    set_r_num(session, "p_u", p_u);
    set_r_num(session, "level", level);
    session.write_output_line(&format!(
        "One-sample test of proportion: N={n:.0}, P={p:.4}, z={z:.4}, Pr(|Z| > |z|)={p_two:.4}"
    ));
}

fn post_prtest_two(session: &mut StataSession, n1: f64, p1: f64, n2: f64, p2: f64, level: f64) {
    let z_crit = inv_normal_two_sided(level);
    let diff = p1 - p2;
    let se1 = (p1 * (1.0 - p1) / n1).sqrt();
    let se2 = (p2 * (1.0 - p2) / n2).sqrt();
    let se_diff = (se1 * se1 + se2 * se2).sqrt();
    let p_pool = (n1 * p1 + n2 * p2) / (n1 + n2);
    let se_diff0 = (p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)).sqrt();
    let z = if se_diff0 > 0.0 {
        diff / se_diff0
    } else {
        f64::NAN
    };
    let p_l = std_normal_cdf(z);
    let p_u = std_normal_sf(z);
    let p_two = both_tails(std_normal_sf(z.abs()));

    session.r_returns_mut().clear();
    set_r_num(session, "N_1", n1);
    set_r_num(session, "N_2", n2);
    set_r_num(session, "P_1", p1);
    set_r_num(session, "P_2", p2);
    set_r_num(session, "N1", n1);
    set_r_num(session, "N2", n2);
    set_r_num(session, "P1", p1);
    set_r_num(session, "P2", p2);
    set_r_num(session, "P_diff", diff);
    set_r_num(session, "se1", se1);
    set_r_num(session, "se2", se2);
    set_r_num(session, "se_diff", se_diff);
    set_r_num(session, "se_diff0", se_diff0);
    set_r_num(session, "lb1", p1 - z_crit * se1);
    set_r_num(session, "ub1", p1 + z_crit * se1);
    set_r_num(session, "lb2", p2 - z_crit * se2);
    set_r_num(session, "ub2", p2 + z_crit * se2);
    set_r_num(session, "lb_diff", diff - z_crit * se_diff);
    set_r_num(session, "ub_diff", diff + z_crit * se_diff);
    set_r_num(session, "z", z);
    set_r_num(session, "p_l", p_l);
    set_r_num(session, "p", p_two);
    set_r_num(session, "p_u", p_u);
    set_r_num(session, "level", level);
    session.write_output_line(&format!(
        "Two-sample test of proportions: P1={p1:.4} (N1={n1:.0}), P2={p2:.4} (N2={n2:.0}), z={z:.4}, p={p_two:.4}"
    ));
}

/// How many of the `numbers` are not NaN, and their sum.
fn count_and_sum(numbers: &[f64]) -> (f64, f64) {
    let given = numbers.iter().filter(|x| !x.is_nan());
    let (n, sum) = given.fold((0_usize, 0.0), |(n, sum), x| (n + 1, sum + x));
    (n as f64, sum)
}

/// Execute `prtest var == #p`, `prtest var, by(groupvar)`, or `prtest var1 == var2`.
pub fn exec_prtest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut byvar: Option<String> = None;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut seen_level = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        match l.as_str() {
            "by" => {
                let a = opt.arg.as_deref().unwrap_or("").trim();
                if a.is_empty() {
                    return Err(SessionError::syntax("by() requires a group variable"));
                }
                byvar = Some(a.to_string());
            }
            "cluster" | "rho" => {
                return Err(SessionError::not_implemented(format!(
                    "prtest, {}()",
                    opt.name
                )));
            }
            _ => level = level_option(session, &opt, &mut seen_level)?,
        }
    }
    let check_binary = |v: f64, name: &str| -> Result<(), SessionError> {
        if v != 0.0 && v != 1.0 {
            return Err(SessionError::runtime(
                450,
                format!("{name} is not a 0/1 variable"),
            ));
        }
        Ok(())
    };
    let (spec, if_expr, in_range) = extract_if_in(main)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;

    if let Some(by_name) = byvar {
        let vars = resolve_varlist(session.dataset(), spec.trim(), false)?;
        let [var_name] = vars.as_slice() else {
            return Err(SessionError::runtime(103, "too many variables specified"));
        };
        let by_name = group_variable(session, &by_name)?;
        // Black-box Stata 19.5: both 0 and 1 have to be there, also among rows without a group.
        let found = [false; 2].map(Cell::new);
        let check = |v: f64| {
            check_binary(v, var_name)?;
            found[usize::from(v == 1.0)].set(true);
            Ok(())
        };
        let grouped = GroupedNumbers::read(session, var_name, &by_name, sample, check)?;
        if !found.iter().all(Cell::get) {
            return Err(SessionError::runtime(
                450,
                format!("{var_name} does not take on both values, 0 and 1"),
            ));
        }
        if grouped.groups.len() != 2 {
            return Err(SessionError::runtime(
                450,
                format!("more or fewer than 2 groups found in {by_name}"),
            ));
        }
        let (g1_vals, g2_vals) = (grouped.of_group(0), grouped.of_group(1));
        let n1 = g1_vals.len() as f64;
        let n2 = g2_vals.len() as f64;
        refuse_single_row(n1)?;
        let p1 = g1_vals.iter().sum::<f64>() / n1;
        let p2 = g2_vals.iter().sum::<f64>() / n2;
        post_prtest_two(session, n1, p1, n2, p2, level);
        return Ok(());
    }

    let Some((lhs_raw, rhs_raw)) = spec.split_once("==").or_else(|| spec.split_once('=')) else {
        return Err(SessionError::syntax(
            "prtest expects `varname == #p`, `var1 == var2`, or `varname, by(groupvar)`",
        ));
    };
    let lhs_vars = resolve_varlist(session.dataset(), lhs_raw.trim(), false)?;
    let [v1] = lhs_vars.as_slice() else {
        return Err(SessionError::syntax(
            "prtest requires one left-hand variable",
        ));
    };
    let rhs_trim = rhs_raw.trim();
    if !session
        .dataset()
        .variable(v1)
        .is_some_and(|v| v.storage_type().is_numeric())
    {
        return Err(SessionError::type_mismatch(format!("{v1} is not numeric")));
    }
    // A short name of a variable, before the name of a scalar. Patterns and lists are no names.
    let is_name = rhs_trim != "_all" && crate::commands::is_confirmed_name(rhs_trim);
    let rhs_vars = match is_name {
        true => resolve_varlist(session.dataset(), rhs_trim, false).unwrap_or_default(),
        false => Vec::new(),
    };
    if let [v2] = rhs_vars.as_slice() {
        let used = UsedRows::new(sample, session.dataset().n_obs());
        let check = |x: f64, name: &str| match x.is_nan() {
            true => Ok(()),
            false => check_binary(x, name),
        };
        // The rows are checked one after the other: the first one with a wrong number says which
        // variable the message names, and comes before a text variable `v2`.
        let xs = numbers_at(session, v1, &used)?;
        let ys = numbers_at(session, v2, &used).or_else(|refused| {
            let first = used.places().next();
            first.map_or(Ok(()), |(place, _)| check(xs[place], v1))?;
            Err(refused)
        })?;
        for (&x, &y) in xs.iter().zip(&ys) {
            check(x, v1)?;
            check(y, v2)?;
        }
        let [(n1, s1), (n2, s2)] = [xs, ys].map(|numbers| count_and_sum(&numbers));
        if n1 == 0.0 || n2 == 0.0 {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        refuse_single_row(n1)?;
        post_prtest_two(session, n1, s1 / n1, n2, s2 / n2, level);
    } else {
        let p0 = match eval_scalar_expr(session, rhs_trim)? {
            StataScalar::Float(v) if v > 0.0 && v < 1.0 => v,
            StataScalar::Float(_) => {
                let what = "hypothesized proportion must be between 0 and 1";
                return Err(SessionError::runtime(450, what));
            }
            _ => return Err(SessionError::syntax("invalid hypothesized proportion")),
        };
        let used = UsedRows::new(sample, session.dataset().n_obs());
        let xs = numbers_in(session, v1, &used)?;
        xs.iter().try_for_each(|&x| check_binary(x, v1))?;
        // Black-box Stata 19.5: without any value `r(N)` is 0 and all else missing.
        let (n1, s1) = count_and_sum(&xs);
        post_prtest_one(session, n1, s1 / n1, p0, level);
    }
    Ok(())
}

/// Black-box Stata 19.5: the tests of two proportions need two rows in the first sample, and only
/// there. `prtesti` needs them for one sample too.
pub(crate) fn refuse_single_row(first: f64) -> Result<(), SessionError> {
    match first <= 1.0 {
        true => Err(SessionError::runtime(2001, "insufficient observations")),
        false => Ok(()),
    }
}

/// Execute immediate `prtesti #obs1 #p1 #p2` or `prtesti #obs1 #p1 #obs2 #p2 [, count level(#)]`.
pub fn exec_prtesti(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut is_count = false;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut seen_level = false;
    for opt in parse_options(opts_raw)? {
        match opt.raw_name.as_str() {
            "c" | "co" | "cou" | "coun" | "count" if opt.arg.is_none() && !is_count => {
                is_count = true;
            }
            _ => level = level_option(session, &opt, &mut seen_level)?,
        }
    }
    let nums: Vec<f64> = main
        .split_whitespace()
        .map(|t| {
            number_argument(t)
                .filter(|x| !x.is_nan())
                .ok_or_else(|| not_a_number(t))
        })
        .collect::<Result<_, _>>()?;
    let whole = |n: f64| match n.fract() == 0.0 {
        true => Ok(()),
        false => Err(not_a_number(&n.to_string())),
    };
    let validate_n = |n: f64| -> Result<(), SessionError> {
        whole(n)?;
        if n <= 0.0 {
            return Err(SessionError::runtime(
                198,
                "prtesti requires positive integer sample sizes",
            ));
        }
        Ok(())
    };
    let validate_prop_or_count = |n: f64, raw: f64, count: bool| -> Result<f64, SessionError> {
        if !raw.is_finite() {
            return Err(SessionError::runtime(198, "invalid proportion or count"));
        }
        if count {
            whole(raw)?;
            if raw < 0.0 || raw > n {
                return Err(SessionError::runtime(
                    198,
                    "count must be an integer between 0 and N",
                ));
            }
            Ok(raw / n)
        } else {
            if !(0.0..=1.0).contains(&raw) {
                return Err(SessionError::runtime(
                    198,
                    "proportion must be between 0 and 1",
                ));
            }
            Ok(raw)
        }
    };
    match nums.as_slice() {
        [n1, p1_raw, p0] => {
            whole(*n1)?;
            refuse_single_row(*n1)?;
            let p1 = validate_prop_or_count(*n1, *p1_raw, is_count)?;
            if !p0.is_finite() || !(0.0..=1.0).contains(p0) {
                return Err(SessionError::runtime(
                    198,
                    "hypothesized proportion must be between 0 and 1",
                ));
            }
            post_prtest_one(session, *n1, p1, *p0, level);
            Ok(())
        }
        [n1, p1_raw, n2, p2_raw] => {
            whole(*n1)?;
            refuse_single_row(*n1)?;
            validate_n(*n2)?;
            let p1 = validate_prop_or_count(*n1, *p1_raw, is_count)?;
            let p2 = validate_prop_or_count(*n2, *p2_raw, is_count)?;
            post_prtest_two(session, *n1, p1, *n2, p2, level);
            Ok(())
        }
        _ => Err(SessionError::syntax(
            "prtesti requires 3 arguments (one-sample) or 4 arguments (two-sample)",
        )),
    }
}

// =============================================================================================
// bitest / bitesti — Exact binomial probability test
// =============================================================================================

/// Sum of the binomial probabilities from `j` outwards, for a `j` on the falling side of the mode.
fn binomial_tail(j: f64, n: f64, p: f64, upward: bool) -> f64 {
    let q = 1.0 - p;
    let (mut j, mut term) = (j, ln_dbinom_loader(j, n, p, q).exp());
    let mut sum = term;
    while term > sum * 1e-17 && if upward { j < n } else { j > 0.0 } {
        if upward {
            term *= (n - j) / (j + 1.0) * (p / q);
            j += 1.0;
        } else {
            term *= j / (n - j + 1.0) * (q / p);
            j -= 1.0;
        }
        sum += term;
    }
    sum
}

/// Post the results of `bitest`/`bitesti` for `0 <= k <= n`, `0 < p < 1`.
///
/// Black-box Stata 19.5: `k_opp` is the count on the other side of the mean that is nearest to it
/// and no more likely than `k`, missing when there is none (the two-sided p-value is then the own
/// tail). Within 1e-7 of `p = .5` it is `n - k`, and `n / 2` stands for the mean.
fn post_bitest(session: &mut StataSession, n: f64, k: f64, p: f64, detail: bool) {
    let ln_prob = |j: f64| ln_dbinom_loader(j, n, p, 1.0 - p);
    let mean = n * p;
    let below = k <= mean;
    // The own tail falls away from the mode; the other one is its complement.
    let own = binomial_tail(k, n, p, !below);
    let inner = if below { k - 1.0 } else { k + 1.0 };
    let other = if inner < 0.0 || inner > n {
        1.0
    } else {
        1.0 - binomial_tail(inner, n, p, !below)
    };
    let (p_l, p_u) = if below { (own, other) } else { (other, own) };

    let symmetric = (p - 0.5).abs() < 1e-7;
    let low = if symmetric { k < n - k } else { below };
    let k_opp = if symmetric {
        Some(n - k)
    } else {
        // The probabilities fall from the mean to the end: bisect for the first that is low
        // enough. Equal ones, as for `9 0 .1`, count; they may differ here by rounding.
        let limit = ln_prob(k) + 2e-13;
        let (at, last): (Box<dyn Fn(f64) -> f64>, f64) = if below {
            let first = mean.floor() + 1.0;
            (Box::new(move |s| first + s), n - first)
        } else {
            let first = mean.ceil() - 1.0;
            (Box::new(move |s| first - s), first)
        };
        let (mut lo, mut hi) = (0.0, last);
        while lo < hi {
            let mid = lo + ((hi - lo) / 2.0).floor();
            if ln_prob(at(mid)) <= limit {
                hi = mid;
            } else {
                lo = mid + 1.0;
            }
        }
        Some(at(lo)).filter(|&j| ln_prob(j) <= limit)
    };
    let p_two = if low { p_l } else { p_u } + k_opp.map_or(0.0, |j| binomial_tail(j, n, p, low));
    let k_nopp = match k_opp {
        None => Some(if low { n } else { 0.0 }),
        Some(j) if low => Some(j - 1.0).filter(|&j| j > k),
        Some(j) => Some(j + 1.0).filter(|&j| j < k),
    };

    let prob = |j: Option<f64>| j.map_or(f64::NAN, |j| ln_prob(j).exp());
    if detail {
        set_r_num(session, "P_oppk", prob(k_opp));
        set_r_num(session, "P_noppk", prob(k_nopp));
        set_r_num(session, "k_nopp", k_nopp.unwrap_or(f64::NAN));
        set_r_num(session, "P_k", prob(Some(k)));
    }
    set_r_num(session, "k_opp", k_opp.unwrap_or(f64::NAN));
    set_r_num(session, "p", p_two.min(1.0));
    set_r_num(session, "k", k);
    set_r_num(session, "P_p", p);
    set_r_num(session, "N", n);
    set_r_num(session, "p_l", p_l);
    set_r_num(session, "p_u", p_u);
    session.write_output_line(&format!(
        "Binomial probability test: N={n}, k={k}, p={p:.4}, Pr(k >= {k})={p_u:.6}, Pr(k <= {k})={p_l:.6}, two-sided p={:.6}",
        p_two.min(1.0)
    ));
}

/// The only option of `bitest` and `bitesti`.
fn parse_bitest_detail(opts_raw: &str) -> Result<bool, SessionError> {
    let opts = parse_options(opts_raw)?;
    match opts.as_slice() {
        [] => Ok(false),
        [one] if one.arg.is_none() && !one.name.is_empty() && "detail".starts_with(&one.name) => {
            Ok(true)
        }
        [one, ..] => Err(SessionError::syntax(format!(
            "option {} not allowed",
            one.name
        ))),
    }
}

/// The largest `N`: whole numbers are exact up to here.
const BITEST_MAX_N: f64 = 9_007_199_254_740_992.0;

fn check_bitest_p(value: StataScalar) -> Result<f64, SessionError> {
    match value {
        StataScalar::Float(p) if p > 0.0 && p < 1.0 => Ok(p),
        StataScalar::String(_) => Err(SessionError::type_mismatch("a number is required")),
        _ => Err(SessionError::runtime(
            450,
            "the hypothesized probability must be between 0 and 1",
        )),
    }
}

/// Execute `bitest varname == #p [if] [in] [fweight] [, detail]`.
pub fn exec_bitest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let counted = count_bitest(session, rest);
    session.r_returns_mut().clear();
    let (n, k, p, detail) = counted?;
    post_bitest(session, n, k, p, detail);
    Ok(())
}

fn count_bitest(
    session: &mut StataSession,
    rest: &str,
) -> Result<(f64, f64, f64, bool), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let detail = parse_bitest_detail(opts_raw)?;
    let (body, weight) = extract_weight_clause(main)?;
    if weight
        .as_ref()
        .is_some_and(|w| w.kind != WeightKind::Frequency)
    {
        return Err(SessionError::runtime(101, "weight type not allowed"));
    }
    let (spec, if_expr, in_range) = extract_if_in(&body)?;
    if spec.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let invalid = || SessionError::syntax("bitest expects `varname == #p`");
    let (lhs, rhs) = spec
        .split_once("==")
        .or_else(|| spec.split_once('='))
        .filter(|(lhs, rhs)| !lhs.trim().is_empty() && !rhs.trim().is_empty())
        .ok_or_else(invalid)?;
    let vars = resolve_varlist(session.dataset(), lhs.trim(), false)?;
    let [var_name] = vars.as_slice() else {
        return Err(invalid());
    };
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let used = UsedRows::new(sample, session.dataset().n_obs());
    // Black-box Stata 19.5: the weights are checked first, also where `varname` is missing.
    let mut weights: Option<Vec<f64>> = None;
    if let Some(ast) = weight.map(|w| parse_expr(&w.expr)).transpose()? {
        let weights = weights.insert(used.map(|_| 0.0));
        for (place, row) in used.places() {
            weights[place] = match eval_expr(&ast, session, Some(row))?.as_num()? {
                StataNum::Finite(w) if w < 0.0 => {
                    return Err(SessionError::runtime(402, "negative weights encountered"));
                }
                StataNum::Finite(w) if w.fract() != 0.0 => {
                    return Err(SessionError::runtime(
                        401,
                        "may not use noninteger frequency weights",
                    ));
                }
                StataNum::Finite(w) => w,
                StataNum::Missing(_) => 0.0,
            };
        }
    }
    let p = check_bitest_p(eval_scalar_expr(session, rhs.trim())?)?;
    let (mut n, mut k) = (0.0, 0.0);
    let column = session.dataset().variable(var_name);
    let column = column.filter(|var| var.storage_type().is_numeric());
    let numbers = column.map_or_else(Vec::new, |var| used.values_or_nan(var.data()));
    for (place, &value) in numbers.iter().enumerate().filter(|(_, x)| !x.is_nan()) {
        let w = weights.as_ref().map_or(1.0, |weights| weights[place]);
        if value != 0.0 && value != 1.0 && w != 0.0 {
            return Err(SessionError::runtime(
                450,
                format!("{var_name} is not a 0/1 variable"),
            ));
        }
        n += w;
        k += w * value;
    }
    if n == 0.0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if n > BITEST_MAX_N {
        return Err(SessionError::runtime(7, "too many observations"));
    }
    Ok((n, k, p, detail))
}

/// Execute `bitesti #N #succ #p [, detail]`.
pub fn exec_bitesti(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let parsed = parse_bitesti(session, rest);
    session.r_returns_mut().clear();
    let (n, k, p, detail) = parsed?;
    post_bitest(session, n, k, p, detail);
    Ok(())
}

/// Black-box Stata 19.5: three words, each an expression, double quotes are ignored; a `#succ`
/// that is not a whole number is a proportion of `#N`.
fn parse_bitesti(
    session: &mut StataSession,
    rest: &str,
) -> Result<(f64, f64, f64, bool), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let detail = parse_bitest_detail(opts_raw)?;
    let main = main.replace('"', "");
    let words: Vec<&str> = main.split_whitespace().collect();
    if words.len() < 3 || words.iter().any(|w| w.starts_with('=')) {
        return Err(SessionError::syntax("bitesti expects `#N #succ #p`"));
    }
    let [n, k, p] = words[..] else {
        return Err(SessionError::runtime(
            101,
            "bitesti allows only `#N #succ #p`",
        ));
    };
    let number = |word: &str| match eval_scalar_expr(session, word)? {
        StataScalar::Float(v) => Ok(v),
        StataScalar::String(_) => Err(SessionError::type_mismatch("a number is required")),
        StataScalar::Missing(_) => Ok(f64::NAN),
    };
    let (n, k, p) = (number(n)?, number(k)?, number(p)?);
    if n.fract() != 0.0 || n.is_nan() || n > BITEST_MAX_N {
        return Err(SessionError::runtime(7, "#N must be a whole number"));
    }
    if n < 0.0 {
        return Err(SessionError::syntax("#N must be positive"));
    }
    if n == 0.0 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let k = if k.fract() == 0.0 {
        k
    } else {
        (k * n + 0.5).floor()
    };
    if !(0.0..=n).contains(&k) {
        return Err(SessionError::runtime(450, "#succ must be between 0 and #N"));
    }
    let p = check_bitest_p(StataScalar::Float(p))?;
    Ok((n, k, p, detail))
}

// =============================================================================================
// ci — Confidence intervals for means, proportions, and variances
// =============================================================================================

/// The exposure and the number of events of `ci, poisson`, or `None` for a variable that it skips:
/// one without numbers, or with a negative one.
fn poisson_counts(
    session: &StataSession,
    var_name: &str,
    exposure: Option<&str>,
    used: &UsedRows,
    weight: Option<(WeightKind, &Expr)>,
) -> Result<Option<(f64, f64)>, SessionError> {
    let numbers = numbers_at(session, var_name, used)?;
    let exposures = exposure.map(|name| numbers_at(session, name, used));
    let exposures = exposures.transpose()?;
    let (mut total, mut events) = (0.0, 0.0);
    let mut is_negative = false;
    for (place, row) in used.places() {
        let w = match weight {
            Some((kind, weight)) => row_weight(session, kind, weight, row)?,
            None => Some(1.0),
        };
        let Some(w) = w else { continue };
        let exposed = exposures.as_ref().map_or(1.0, |all| all[place]);
        // Black-box Stata 19.5: also where the count is missing.
        if exposed <= 0.0 {
            return Err(SessionError::runtime(402, "exposure() must be positive"));
        }
        let x = numbers[place];
        if !x.is_nan() && !exposed.is_nan() {
            is_negative |= x < 0.0;
            total += w * exposed;
            events += w * x;
        }
    }
    Ok((total > 0.0 && !is_negative).then(|| (total, events.round())))
}

/// Execute `ci means|proportions|variances [varlist] [if] [in] [weight] [, options]`, and below
/// version 14.1 `ci [varlist] [if] [in] [weight] [, binomial poisson options]`.
pub fn exec_ci(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    let (first_tok, after_first) = match trimmed.split_once(char::is_whitespace) {
        Some((a, b)) => (a, b.trim()),
        None => (trimmed, ""),
    };
    // `ci means,` has no variables.
    let (first_tok, after_first) = match first_tok.find(',') {
        Some(at) => (&trimmed[..at], &trimmed[at..]),
        None => (first_tok, after_first),
    };
    let fl = first_tok.to_ascii_lowercase();
    let is_old = has_old_ci_syntax(session);
    let (mode, body_rest) = if is_old {
        ("legacy", trimmed)
    } else if fl.len() >= 4 && "means".starts_with(&fl) {
        ("means", after_first)
    } else if fl.len() >= 4 && "proportions".starts_with(&fl) {
        ("proportions", after_first)
    } else if fl.len() >= 3 && "variances".starts_with(&fl) {
        ("variances", after_first)
    } else {
        session.r_returns_mut().clear();
        return Err(SessionError::syntax(
            "ci needs `means`, `proportions` or `variances` before the variables",
        ));
    };

    let (main_raw, opts_raw) = split_options(body_rest);
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut is_binom = mode == "proportions";
    let mut method: Option<&str> = None;
    let mut report_sd = false;
    let mut is_poisson = false;
    let (mut has_level, mut has_total) = (false, false);
    let mut exposure: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let l = opt.raw_name.as_str();
        let has_value = opt.arg.is_some();
        let is = |full: &str, min: usize| {
            l.len() >= min
                && full.starts_with(l)
                && has_value == matches!(full, "level" | "exposure")
        };
        // `wilson` and `wald` have no short form in the new syntax.
        let method_of = || match () {
            () if is("exact", 3) => Some("exact"),
            () if is("wilson", if is_old { 1 } else { 6 }) => Some("wilson"),
            () if is("wald", if is_old { 2 } else { 4 }) => Some("wald"),
            () if is("agresti", 1) => Some("agresti"),
            () if is("jeffreys", 1) => Some("jeffreys"),
            () => None,
        };
        let may_be_poisson = matches!(mode, "means" | "legacy");
        let mut is_twice = false;
        if is("level", 1) {
            level = parse_level(opt.arg.as_deref().unwrap_or(""))?;
            is_twice = std::mem::replace(&mut has_level, true);
        } else if let Some(name) = method_of() {
            if method.replace(name).is_some() {
                return Err(SessionError::syntax(
                    "only one kind of interval may be specified",
                ));
            }
        } else if is_old && is("binomial", 1) {
            is_twice = std::mem::replace(&mut is_binom, true);
        } else if may_be_poisson && is("poisson", 1) {
            is_twice = std::mem::replace(&mut is_poisson, true);
        } else if may_be_poisson && is("exposure", 1) {
            is_twice = exposure.replace(opt.arg.unwrap_or_default()).is_some();
        } else if mode == "variances" && is("sd", 2) {
            report_sd = true;
        } else if mode == "variances" && l == "bonett" {
            return Err(SessionError::not_implemented("ci variances, bonett"));
        } else if is("total", 5) {
            has_total = true;
        } else if !(l.len() >= 3 && "separator".starts_with(l)) {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on ci",
                opt.name
            )));
        }
        if is_twice {
            return Err(SessionError::syntax(format!(
                "option {} may be given only once",
                opt.name
            )));
        }
    }
    let mut exposure = match exposure {
        Some(names) if names.trim().is_empty() => {
            return Err(SessionError::syntax("exposure() needs a variable"));
        }
        Some(names) => resolve_varlist_repeats(session.dataset(), names.trim())?,
        None => Vec::new(),
    };
    if exposure.len() > 1 {
        return Err(SessionError::runtime(103, "exposure() needs one variable"));
    }
    let exposure = exposure.pop();
    is_poisson |= exposure.is_some();
    if is_poisson && has_total {
        // `r()` would hold the last group where it must hold the total.
        return Err(SessionError::not_implemented("ci, poisson total"));
    }
    let prop_method = method.unwrap_or("exact");
    let (body, weight) = extract_weight_clause(main_raw)?;
    let w_kind = weight.as_ref().map(|w| w.kind);
    if matches!(
        w_kind,
        Some(WeightKind::Probability | WeightKind::Importance)
    ) || ((is_binom || is_poisson || mode == "variances")
        && w_kind == Some(WeightKind::Analytic))
    {
        return Err(SessionError::runtime(101, "weight type not allowed on ci"));
    }
    let (var_raw, if_expr, in_range) = extract_if_in(&body)?;
    let (vars, texts) = numeric_as_listed(session, &var_raw)?;
    if vars.is_empty() && texts.is_empty() {
        return Err(SessionError::runtime(100, "there are no variables"));
    }
    if method.is_some() && !is_binom || is_poisson && is_binom {
        return Err(SessionError::syntax(
            "these options of ci may not be combined",
        ));
    }
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let w_ast = weight.as_ref().map(|w| parse_expr(&w.expr)).transpose()?;
    let used = UsedRows::new(sample, session.dataset().n_obs());
    let text = |name: &String| {
        let var = session.dataset().variable(name);
        var.is_some_and(|var| !var.storage_type().is_numeric())
    };
    if exposure.as_ref().is_some_and(text) {
        return Err(SessionError::runtime(402, "exposure() must be numeric"));
    }

    // Clear stale `r()` returns before computing so an empty sample never leaks prior commands.
    let was_shown = session.in_later_by_group && !session.r_returns().scalars.is_empty();
    session.r_returns_mut().clear();
    let alpha = (100.0 - level) / 100.0;
    for vname in &vars {
        let weight = w_kind.zip(w_ast.as_ref());
        if is_poisson {
            let counts = poisson_counts(session, vname, exposure.as_deref(), &used, weight)?;
            let Some((total, events)) = counts else {
                continue;
            };
            let (mean, se) = (events / total, events.sqrt() / total);
            let [lb, ub] = poisson_limits(events, total, alpha).map(|x| x.unwrap_or(f64::NAN));
            post_ci(session, [total, mean, se, lb, ub]);
            session.write_output_line(&format!(
                "{vname:>12} | Exposure={total}  Mean={mean:.6}  SE={se:.6}  [{lb:.6}, {ub:.6}]"
            ));
            continue;
        }
        let (xs, ws) = weighted_numbers(session, vname, &used, weight)?;
        let n_eff: f64 = if w_kind == Some(WeightKind::Frequency) {
            ws.iter().sum()
        } else {
            xs.len() as f64
        };
        if is_binom && !xs.iter().all(|&x| x == 0.0 || x == 1.0) {
            continue;
        }
        if xs.is_empty() {
            // Black-box Stata 19.5: `ci proportions` skips it, unless it has shown a variable before,
            // also for an earlier group of `by`.
            if mode == "proportions" && !was_shown && session.r_returns().scalars.is_empty() {
                continue;
            }
            session.r_returns_mut().clear();
            set_r_num(session, "N", 0.0);
            if is_binom {
                set_r_num(session, "proportion", f64::NAN);
                set_r_num(session, "mean", f64::NAN);
                set_r_num(session, "se", f64::NAN);
            } else if mode == "variances" {
                set_r_num(session, "Var", f64::NAN);
                if report_sd {
                    set_r_num(session, "sd", f64::NAN);
                }
            } else {
                set_r_num(session, "mean", f64::NAN);
                set_r_num(session, "se", f64::NAN);
            }
            set_r_num(session, "lb", f64::NAN);
            set_r_num(session, "ub", f64::NAN);
            set_r_num(session, "level", level);
            continue;
        }
        let wsum: f64 = ws.iter().sum();
        let mean = xs.iter().zip(&ws).map(|(x, w)| x * w).sum::<f64>() / wsum;
        if is_binom {
            let k = (mean * n_eff).round();
            let se = (mean * (1.0 - mean) / n_eff).sqrt();
            let (lb, ub) = match prop_method {
                "wald" => {
                    let z = inv_normal_two_sided(level);
                    ((mean - z * se).max(0.0), (mean + z * se).min(1.0))
                }
                "wilson" => {
                    let z = inv_normal_two_sided(level);
                    let z2 = z * z;
                    let denom = 1.0 + z2 / n_eff;
                    let center = (mean + z2 / (2.0 * n_eff)) / denom;
                    let half = z
                        * (mean * (1.0 - mean) / n_eff + z2 / (4.0 * n_eff * n_eff)).sqrt()
                        / denom;
                    ((center - half).max(0.0), (center + half).min(1.0))
                }
                "agresti" => {
                    let z = inv_normal_two_sided(level);
                    let z2 = z * z;
                    let n_tilde = n_eff + z2;
                    let p_tilde = (k + 0.5 * z2) / n_tilde;
                    let half = z * (p_tilde * (1.0 - p_tilde) / n_tilde).sqrt();
                    ((p_tilde - half).max(0.0), (p_tilde + half).min(1.0))
                }
                "jeffreys" => {
                    let a = k + 0.5;
                    let b = n_eff - k + 0.5;
                    let lb = if k <= 0.0 {
                        0.0
                    } else {
                        let f_lo = crate::runtime::expr_ext::eval_inv_f_tail_pub(
                            2.0 * b,
                            2.0 * a,
                            0.5 * alpha,
                        )
                        .unwrap_or(f64::NAN);
                        a / (a + b * f_lo)
                    };
                    let ub = if k >= n_eff {
                        1.0
                    } else {
                        let f_hi = crate::runtime::expr_ext::eval_inv_f_tail_pub(
                            2.0 * a,
                            2.0 * b,
                            0.5 * alpha,
                        )
                        .unwrap_or(f64::NAN);
                        (a * f_hi) / (b + a * f_hi)
                    };
                    (lb, ub)
                }
                _ => {
                    // Clopper-Pearson exact binomial CI via F quantiles.
                    let lb = if k <= 0.0 {
                        0.0
                    } else {
                        let f_lo = crate::runtime::expr_ext::eval_inv_f_tail_pub(
                            2.0 * (n_eff - k + 1.0),
                            2.0 * k,
                            0.5 * alpha,
                        )
                        .unwrap_or(f64::NAN);
                        k / (k + (n_eff - k + 1.0) * f_lo)
                    };
                    let ub = if k >= n_eff {
                        1.0
                    } else {
                        let f_hi = crate::runtime::expr_ext::eval_inv_f_tail_pub(
                            2.0 * (k + 1.0),
                            2.0 * (n_eff - k),
                            0.5 * alpha,
                        )
                        .unwrap_or(f64::NAN);
                        ((k + 1.0) * f_hi) / (n_eff - k + (k + 1.0) * f_hi)
                    };
                    (lb, ub)
                }
            };
            session.r_returns_mut().clear();
            set_r_num(session, "N", n_eff);
            set_r_num(session, "proportion", mean);
            set_r_num(session, "mean", mean);
            set_r_num(session, "se", se);
            set_r_num(session, "lb", lb);
            set_r_num(session, "ub", ub);
            set_r_num(session, "level", level);
            session.write_output_line(&format!(
                "{vname:>12} | N={n_eff:>6.0}  Prop={mean:.6}  SE={se:.6}  [{lb:.6}, {ub:.6}]"
            ));
        } else {
            let scale = if w_kind == Some(WeightKind::Frequency) {
                1.0
            } else {
                (xs.len() as f64) / wsum
            };
            let var = if n_eff > 1.0 {
                xs.iter()
                    .zip(&ws)
                    .map(|(x, w)| w * scale * (x - mean).powi(2))
                    .sum::<f64>()
                    / (n_eff - 1.0)
            } else {
                f64::NAN
            };
            if mode == "variances" {
                let df = n_eff - 1.0;
                let (lb_v, ub_v) = if df > 0.0 && var.is_finite() {
                    let c_hi =
                        ChiSquared::new(df).map_or(f64::NAN, |d| d.inverse_cdf(1.0 - 0.5 * alpha));
                    let c_lo = ChiSquared::new(df).map_or(f64::NAN, |d| d.inverse_cdf(0.5 * alpha));
                    (df * var / c_hi, df * var / c_lo)
                } else {
                    (f64::NAN, f64::NAN)
                };
                session.r_returns_mut().clear();
                set_r_num(session, "N", n_eff);
                set_r_num(session, "Var", var);
                if report_sd {
                    let sd = var.sqrt();
                    let lb = lb_v.sqrt();
                    let ub = ub_v.sqrt();
                    set_r_num(session, "sd", sd);
                    set_r_num(session, "lb", lb);
                    set_r_num(session, "ub", ub);
                    set_r_num(session, "level", level);
                    session.write_output_line(&format!(
                        "{vname:>12} | N={n_eff:>6.0}  SD={sd:.6}  [{lb:.6}, {ub:.6}]"
                    ));
                } else {
                    set_r_num(session, "lb", lb_v);
                    set_r_num(session, "ub", ub_v);
                    set_r_num(session, "level", level);
                    session.write_output_line(&format!(
                        "{vname:>12} | N={n_eff:>6.0}  Var={var:.6}  [{lb_v:.6}, {ub_v:.6}]"
                    ));
                }
            } else {
                let se = (var / n_eff).sqrt();
                let t_crit = if n_eff > 1.0 {
                    inv_t_two_sided(n_eff - 1.0, level)
                } else {
                    f64::NAN
                };
                let lb = mean - t_crit * se;
                let ub = mean + t_crit * se;
                session.r_returns_mut().clear();
                set_r_num(session, "N", n_eff);
                set_r_num(session, "mean", mean);
                set_r_num(session, "se", se);
                set_r_num(session, "lb", lb);
                set_r_num(session, "ub", ub);
                set_r_num(session, "level", level);
                session.write_output_line(&format!(
                    "{vname:>12} | N={n_eff:>6.0}  Mean={mean:.6}  SE={se:.6}  [{lb:.6}, {ub:.6}]"
                ));
            }
        }
    }
    if mode == "means" && session.r_returns().scalars.is_empty() {
        post_ci(session, [f64::NAN; 5]);
    }
    let r = session.r_returns_mut();
    if is_old {
        let is_kept = |name: &str| !matches!(name, "level" | "proportion");
        r.scalars.retain_names(is_kept);
        r.scalar_order.retain(|name| is_kept(name));
        return Ok(());
    }
    // What every method leaves beside its numbers.
    if !r.scalars.is_empty() {
        let citype = match () {
            () if is_binom => prop_method,
            () if is_poisson => "poisson",
            () => "normal",
        };
        r.set_macro("citype", citype);
        if let Some(exposure) = exposure {
            r.set_macro("exposure", exposure);
        }
        set_r_num(session, "level", level);
        if mode == "variances" {
            set_r_num(session, "Var_se", f64::NAN);
        }
    }
    Ok(())
}

/// The results of a mean: its number of observations or exposure, the mean, its standard error and
/// the limits.
fn post_ci(session: &mut StataSession, numbers: [f64; 5]) {
    session.r_returns_mut().clear();
    for (name, number) in ["N", "mean", "se", "lb", "ub"].into_iter().zip(numbers) {
        set_r_num(session, name, number);
    }
}

// =============================================================================================
// ameans / gmeans / hmeans — Arithmetic, geometric, and harmonic means
// =============================================================================================

/// Execute `ameans|gmeans|hmeans [varlist] [if] [in] [weight] [, add(#) only level(#)]`.
pub fn exec_ameans(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut add_val = 0.0;
    let mut only = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        match l.as_str() {
            "l" | "le" | "lev" | "leve" | "level" => {
                level = parse_level(opt.arg.as_deref().unwrap_or(""))?;
            }
            "add" => {
                add_val = opt
                    .arg
                    .as_deref()
                    .unwrap_or("0")
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| SessionError::syntax("add() requires a number"))?;
            }
            "only" => only = true,
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed on ameans",
                    opt.name
                )));
            }
        }
    }
    let (body, weight) = extract_weight_clause(main_raw)?;
    if matches!(
        weight.as_ref().map(|w| w.kind),
        Some(WeightKind::Probability | WeightKind::Importance)
    ) {
        return Err(SessionError::runtime(
            101,
            "weight type not allowed on ameans",
        ));
    }
    let w_ast = weight.as_ref().map(|w| parse_expr(&w.expr)).transpose()?;
    let w_kind = weight.as_ref().map(|w| w.kind);
    let (var_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = numeric_as_listed(session, &var_raw)?.0;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let used = UsedRows::new(sample, session.dataset().n_obs());

    session.r_returns_mut().clear();
    for vname in &vars {
        let weight = w_kind.zip(w_ast.as_ref());
        let (raw_xs, ws) = weighted_numbers(session, vname, &used, weight)?;
        // `add(#) only`: only shift when the variable contains non-positive observations.
        let shift = if only && raw_xs.iter().all(|&x| x > 0.0) {
            0.0
        } else {
            add_val
        };
        let xs: Vec<f64> = raw_xs.iter().map(|&x| x + shift).collect();
        let wsum: f64 = ws.iter().sum();
        let n = if w_kind == Some(WeightKind::Frequency) {
            wsum
        } else {
            xs.len() as f64
        };
        let scale = if w_kind == Some(WeightKind::Frequency) {
            1.0
        } else {
            (xs.len() as f64) / wsum
        };
        let mean = xs.iter().zip(&ws).map(|(x, w)| x * w).sum::<f64>() / wsum;
        let var = if n > 1.0 {
            xs.iter()
                .zip(&ws)
                .map(|(&x, &w)| w * scale * (x - mean).powi(2))
                .sum::<f64>()
                / (n - 1.0)
        } else {
            f64::NAN
        };
        let t_all = if n > 1.0 {
            inv_t_two_sided(n - 1.0, level)
        } else {
            f64::NAN
        };
        let lb = mean - t_all * (var / n).sqrt();
        let ub = mean + t_all * (var / n).sqrt();

        let pos_pairs: Vec<(f64, f64)> = xs
            .iter()
            .zip(&ws)
            .filter_map(|(&x, &w)| (x > 0.0).then_some((x, w)))
            .collect();
        let wsum_pos: f64 = pos_pairs.iter().map(|(_, w)| *w).sum();
        let n_pos = if w_kind == Some(WeightKind::Frequency) {
            wsum_pos
        } else {
            pos_pairs.len() as f64
        };
        let scale_pos = if w_kind == Some(WeightKind::Frequency) {
            1.0
        } else if wsum_pos > 0.0 {
            (pos_pairs.len() as f64) / wsum_pos
        } else {
            1.0
        };
        let (mean_g, var_g, lb_g, ub_g, mean_h, var_h, lb_h, ub_h) = if !pos_pairs.is_empty() {
            let ml = pos_pairs.iter().map(|&(x, w)| x.ln() * w).sum::<f64>() / wsum_pos;
            let vl = if n_pos > 1.0 {
                pos_pairs
                    .iter()
                    .map(|&(x, w)| w * scale_pos * (x.ln() - ml).powi(2))
                    .sum::<f64>()
                    / (n_pos - 1.0)
            } else {
                f64::NAN
            };
            let tp = if n_pos > 1.0 {
                inv_t_two_sided(n_pos - 1.0, level)
            } else {
                f64::NAN
            };
            let mg = ml.exp();
            let lg = (ml - tp * (vl / n_pos).sqrt()).exp();
            let ug = (ml + tp * (vl / n_pos).sqrt()).exp();

            let mi = pos_pairs.iter().map(|&(x, w)| (1.0 / x) * w).sum::<f64>() / wsum_pos;
            let vi = if n_pos > 1.0 {
                pos_pairs
                    .iter()
                    .map(|&(x, w)| w * scale_pos * (1.0 / x - mi).powi(2))
                    .sum::<f64>()
                    / (n_pos - 1.0)
            } else {
                f64::NAN
            };
            let mh = 1.0 / mi;
            let se_i = (vi / n_pos).sqrt();
            // Black-box Stata 19.5: no limits when the reciprocals may average zero.
            let (lh, uh) = match mi > tp * se_i {
                true => (1.0 / (mi + tp * se_i), 1.0 / (mi - tp * se_i)),
                false => (f64::NAN, f64::NAN),
            };
            (mg, vl, lg, ug, mh, vi, lh, uh)
        } else {
            (
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            )
        };

        session.r_returns_mut().clear();
        set_r_num(session, "N", n);
        set_r_num(session, "mean", mean);
        set_r_num(session, "Var", var);
        set_r_num(session, "lb", lb);
        set_r_num(session, "ub", ub);
        set_r_num(session, "N_pos", n_pos);
        set_r_num(session, "mean_g", mean_g);
        set_r_num(session, "Var_g", var_g);
        set_r_num(session, "lb_g", lb_g);
        set_r_num(session, "ub_g", ub_g);
        set_r_num(session, "mean_h", mean_h);
        set_r_num(session, "Var_h", var_h);
        set_r_num(session, "lb_h", lb_h);
        set_r_num(session, "ub_h", ub_h);
        set_r_num(session, "level", level);
        session.write_output_line(&format!(
            "{vname:>12} | Arithmetic={mean:.6}  Geometric={mean_g:.6}  Harmonic={mean_h:.6}"
        ));
    }
    Ok(())
}

// =============================================================================================
// swilk — Shapiro-Wilk W test for normal data (Royston 1992 AS R94)
// =============================================================================================

fn polyval(coeffs: &[f64], x: f64) -> f64 {
    coeffs.iter().rev().fold(0.0, |acc, &c| acc * x + c)
}

/// Shapiro-Wilk W test following Royston (1992, Applied Statistics 41:493-499, Algorithm AS R94),
/// using Stata's default midrank normal scores for ties unless `noties` is requested.
fn shapiro_wilk(vals: &[f64], noties: bool) -> Result<(f64, f64, f64, f64), SessionError> {
    let n = vals.len();
    if !(4..=2000).contains(&n) {
        return Err(SessionError::runtime(
            2001,
            "swilk requires between 4 and 2000 observations",
        ));
    }
    let mut x = vals.to_vec();
    x.sort_by(f64::total_cmp);
    if (x[n - 1] - x[0]).abs() == 0.0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let nf = n as f64;
    let std_norm = Normal::new(0.0, 1.0).expect("valid normal");
    let mut ranks = vec![0.0; n];
    if noties {
        for (i, r) in ranks.iter_mut().enumerate() {
            *r = (i + 1) as f64;
        }
    } else {
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && (x[j] - x[i]).abs() == 0.0 {
                j += 1;
            }
            let mr = 0.5 * ((i + 1 + j) as f64);
            for r in &mut ranks[i..j] {
                *r = mr;
            }
            i = j;
        }
    }
    let mut m = vec![0.0; n];
    for (i, mi) in m.iter_mut().enumerate() {
        let p = (ranks[i] - 0.375) / (nf + 0.25);
        *mi = std_norm.inverse_cdf(p);
    }
    let m_mean = m.iter().sum::<f64>() / nf;
    let m_ss: f64 = m.iter().map(|&v| (v - m_mean).powi(2)).sum();
    let c_norm = m_ss.sqrt();
    if !c_norm.is_finite() || c_norm <= 0.0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let mut a = vec![0.0; n];
    let mut use_ends_only = false;
    let u = 1.0 / nf.sqrt();

    const C1: [f64; 6] = [0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056];
    const C2: [f64; 6] = [0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633];

    let a_last = m[n - 1] / c_norm + polyval(&C1, u);
    a[n - 1] = a_last;
    a[0] = -a_last;

    if n <= 5 {
        let denom = 1.0 - 2.0 * a_last * a_last;
        let num_phi = m_ss - 2.0 * m[n - 1] * m[n - 1];
        let phi = num_phi / denom;
        if phi.is_finite() && phi > 0.0 {
            let sqrt_phi = phi.sqrt();
            for i in 1..(n - 1) {
                a[i] = m[i] / sqrt_phi;
            }
        } else {
            // When Royston's phi is non-positive or undefined (heavy asymmetric ties),
            // interior coefficients are missing in Stata and W is computed strictly over
            // the end observations with their polynomial-adjusted weights while keeping
            // the full sample size `n` in the Royston p-value transform.
            use_ends_only = true;
        }
    } else {
        let a_prev = m[n - 2] / c_norm + polyval(&C2, u);
        a[n - 2] = a_prev;
        a[1] = -a_prev;
        let denom = 1.0 - 2.0 * a_last * a_last - 2.0 * a_prev * a_prev;
        let num_phi = m_ss - 2.0 * m[n - 1] * m[n - 1] - 2.0 * m[n - 2] * m[n - 2];
        let phi = num_phi / denom;
        if phi.is_finite() && phi > 0.0 {
            let sqrt_phi = phi.sqrt();
            for i in 2..(n - 2) {
                a[i] = m[i] / sqrt_phi;
            }
        } else {
            use_ends_only = true;
        }
    }

    let (a_used, x_used): (Vec<f64>, Vec<f64>) = if use_ends_only {
        if n <= 5 {
            (vec![a[0], a[n - 1]], vec![x[0], x[n - 1]])
        } else {
            (
                vec![a[0], a[1], a[n - 2], a[n - 1]],
                vec![x[0], x[1], x[n - 2], x[n - 1]],
            )
        }
    } else {
        (a, x)
    };
    let n_used = x_used.len() as f64;
    let mean = x_used.iter().sum::<f64>() / n_used;
    let ss: f64 = x_used.iter().map(|&v| (v - mean).powi(2)).sum();
    if !ss.is_finite() || ss <= 1e-30 * (1.0 + mean * mean) {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    // Stata computes W as the squared Pearson correlation between `a` and `x`, which
    // remains translation-invariant under asymmetric midrank ties where `mean(a) != 0`
    // and reduces identically to `(sum a_i x_i)^2 / ss` when `a` is symmetric.
    let a_mean = a_used.iter().sum::<f64>() / n_used;
    let a_ss: f64 = a_used.iter().map(|&ai| (ai - a_mean).powi(2)).sum();
    if !a_ss.is_finite() || a_ss <= 1e-30 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let num: f64 = a_used
        .iter()
        .zip(&x_used)
        .map(|(&ai, &xi)| (ai - a_mean) * (xi - mean))
        .sum();
    let w = (num * num / (a_ss * ss)).clamp(0.0, 1.0);
    let one_minus_w = (1.0 - w).max(1e-300);

    // Royston (1992) log-normalizing transformation for `z`, `p`, and Stata's `V`.
    let (z, v_stat) = if n <= 11 {
        let gamma = 0.459 * nf - 2.273;
        let y = -(gamma - one_minus_w.ln()).ln();
        let mu = -0.0006714 * nf.powi(3) + 0.025054 * nf.powi(2) - 0.39978 * nf + 0.5440;
        let sigma = (-0.0020322 * nf.powi(3) + 0.062767 * nf.powi(2) - 0.77857 * nf + 1.3822).exp();
        let z = (y - mu) / sigma;
        let v = one_minus_w / (gamma - (-mu).exp()).exp();
        (z, v)
    } else {
        let ln_n = nf.ln();
        let y = one_minus_w.ln();
        let mu = 0.0038915 * ln_n.powi(3) - 0.083751 * ln_n.powi(2) - 0.31082 * ln_n - 1.5861;
        let sigma = (0.0030302 * ln_n.powi(2) - 0.082676 * ln_n - 0.4803).exp();
        let z = (y - mu) / sigma;
        let v = one_minus_w / mu.exp();
        (z, v)
    };
    let p = std_normal_sf(z);
    Ok((w, v_stat, z, p))
}

/// Execute `swilk varlist [if] [in] [, lnnormal noties generate(newvar)]`.
pub fn exec_swilk(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut noties = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        match l.as_str() {
            "lnnormal" | "lnnorm" => {
                return Err(SessionError::not_implemented(
                    "swilk, lnnormal (3-parameter lognormal shift estimation)",
                ));
            }
            "noties" => noties = true,
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed on swilk",
                    opt.name
                )));
            }
        }
    }
    let (var_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist_as_listed(session.dataset(), var_raw.trim(), false)?;
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let used = UsedRows::new(selection, session.dataset().n_obs());

    for vname in &vars {
        // Black-box Stata 19.5: a string variable counts as one without values.
        let variable = session.dataset().variable(vname);
        let xs = match variable.is_some_and(|v| v.storage_type().is_numeric()) {
            true => numbers_in(session, vname, &used)?,
            false => Vec::new(),
        };
        let (w, v_stat, z, p) = match xs.len() {
            0..=2 => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
            _ => shapiro_wilk(&xs, noties)?,
        };
        session.r_returns_mut().clear();
        set_r_num(session, "N", xs.len() as f64);
        set_r_num(session, "W", w);
        set_r_num(session, "V", v_stat);
        set_r_num(session, "z", z);
        set_r_num(session, "p", p);
        session.write_output_line(&format!(
            "Shapiro-Wilk W test ({vname}): N={}  W={w:.5}  V={v_stat:.3}  z={z:.3}  Prob>z={p:.5}",
            xs.len()
        ));
    }
    Ok(())
}

// =============================================================================================
// sdtest / sdtesti — Variance-comparison tests
// =============================================================================================

fn sample_mean_sd(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    if xs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let m = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (m, f64::NAN);
    }
    let v = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, v.sqrt())
}

fn post_sdtest_two(
    session: &mut StataSession,
    n1: f64,
    sd1: f64,
    n2: f64,
    sd2: f64,
    sd_all: f64,
) -> Result<(), SessionError> {
    if n1 == 0.0 || n2 == 0.0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let (df1, df2) = (n1 - 1.0, n2 - 1.0);
    // Squares of extreme numbers would be 0 or infinite.
    let (var1, var2) = (sd1 * sd1, sd2 * sd2);
    let f_stat = match var1.is_normal() && var2.is_normal() {
        true => var1 / var2,
        false => (sd1 / sd2).powi(2),
    };
    // Missing where `f_stat` is: a constant second sample or a single row.
    let p_u = f_tail(df1, df2, f_stat);
    let p_l = (1.0 - p_u).clamp(0.0, 1.0);
    let p_two = both_tails(p_l.min(p_u));
    session.r_returns_mut().clear();
    set_r_num(session, "N", n1 + n2);
    // Black-box Stata 19.5: of all values together, also of two variables, and missing with a single
    // row in one sample.
    let sd_all = if n1 == 1.0 || n2 == 1.0 {
        f64::NAN
    } else {
        sd_all
    };
    set_r_num(session, "sd", sd_all);
    set_r_num(session, "sd_1", sd1);
    set_r_num(session, "sd_2", sd2);
    set_r_num(session, "df_1", df1);
    set_r_num(session, "df_2", df2);
    set_r_num(session, "F", f_stat);
    set_r_num(session, "p_l", p_l);
    set_r_num(session, "p_u", p_u);
    set_r_num(session, "p", p_two);
    session.write_output_line(&format!(
        "Variance ratio test: F({df1:.0}, {df2:.0}) = {f_stat:.4}, 2*Pr = {p_two:.4}"
    ));
    Ok(())
}

/// Execute `sdtest var == #sd`, `sdtest var1 == var2`, or `sdtest var, by(groupvar)`.
pub fn exec_sdtest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_var: Option<String> = None;
    let mut seen_level = false;
    for opt in parse_options(opts_raw)? {
        if opt.raw_name == "by" && by_var.is_none() {
            by_var = Some(
                opt.arg
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SessionError::syntax("by() requires a variable"))?
                    .to_string(),
            );
        } else {
            level_option(session, &opt, &mut seen_level)?;
        }
    }
    let (spec, if_expr, in_range) = extract_if_in(main)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;

    if let Some(by_raw) = by_var {
        let vars = resolve_varlist(session.dataset(), spec.trim(), false)?;
        let [vname] = vars.as_slice() else {
            return Err(SessionError::runtime(
                103,
                "sdtest requires one variable with by()",
            ));
        };
        let bvars = resolve_varlist(session.dataset(), &by_raw, false)?;
        let [bname] = bvars.as_slice() else {
            return Err(SessionError::runtime(103, "by() requires one variable"));
        };
        let grouped = GroupedNumbers::read(session, vname, bname, sample, |_| Ok(()))?;
        let found = grouped.groups.len();
        if grouped.numbers.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        if found != 2 {
            return Err(SessionError::runtime(
                420,
                format!("2 groups found, 2 required (found {found})"),
            ));
        }
        let (g1, g2) = (grouped.of_group(0), grouped.of_group(1));
        let (_, sd1) = sample_mean_sd(&g1);
        let (_, sd2) = sample_mean_sd(&g2);
        let (_, sd_all) = sample_mean_sd(&grouped.numbers);
        return post_sdtest_two(session, g1.len() as f64, sd1, g2.len() as f64, sd2, sd_all);
    }

    let Some((lhs_raw, rhs_raw)) = spec.split_once("==").or_else(|| spec.split_once('=')) else {
        return Err(SessionError::syntax(
            "sdtest expects `var == #` or `var1 == var2`",
        ));
    };
    let lhs_vars = resolve_varlist(session.dataset(), lhs_raw.trim(), false)?;
    let [v1] = lhs_vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let rhs_trim = rhs_raw.trim();
    if let Ok(rhs_vars) = resolve_varlist(session.dataset(), rhs_trim, false)
        && rhs_vars.len() == 1
    {
        let v2 = &rhs_vars[0];
        let used = UsedRows::new(sample, session.dataset().n_obs());
        let mut xs1 = numbers_in(session, v1, &used)?;
        let mut xs2 = numbers_in(session, v2, &used)?;
        let (_, sd1) = sample_mean_sd(&xs1);
        let (_, sd2) = sample_mean_sd(&xs2);
        let (n1, n2) = (xs1.len() as f64, xs2.len() as f64);
        xs1.append(&mut xs2);
        let (_, sd_all) = sample_mean_sd(&xs1);
        return post_sdtest_two(session, n1, sd1, n2, sd2, sd_all);
    }

    // One-sample variance test: `sdtest var == #sd0`.
    let sd0 = match eval_scalar_expr(session, rhs_trim)? {
        StataScalar::Float(v) if v >= 0.0 => v,
        StataScalar::Float(_) => {
            let what = "the hypothesized standard deviation must not be negative";
            return Err(SessionError::runtime(411, what));
        }
        _ => return Err(SessionError::syntax("invalid hypothesized value")),
    };
    let used = UsedRows::new(sample, session.dataset().n_obs());
    let xs = numbers_in(session, v1, &used)?;
    if xs.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let (_, sd) = sample_mean_sd(&xs);
    let [df, chi2, p_two] = post_sdtest_one(session, xs.len() as f64, sd, sd0);
    session.write_output_line(&format!(
        "One-sample test of variance: chi2({df:.0}) = {chi2:.4}, 2*Pr = {p_two:.4}"
    ));
    Ok(())
}

/// The results of a test of one variance, all missing where the statistic is: `sd0` of 0, `sd0` with a
/// square that is no number, or a single row. Returns the degrees of freedom, the statistic and its p-value.
fn post_sdtest_one(session: &mut StataSession, n: f64, sd: f64, sd0: f64) -> [f64; 3] {
    let df = n - 1.0;
    let square = sd0 * sd0;
    let square = if square.is_finite() { square } else { f64::NAN };
    let chi2 = df * (sd * sd) / square;
    let p_u = crate::estimation::ml_common::chi2_tail(df, chi2);
    let p_l = (1.0 - p_u).clamp(0.0, 1.0);
    let p_two = both_tails(p_l.min(p_u));
    session.r_returns_mut().clear();
    set_r_num(session, "N", n);
    set_r_num(session, "sd", sd);
    set_r_num(session, "df", df);
    set_r_num(session, "chi2", chi2);
    set_r_num(session, "p_l", p_l);
    set_r_num(session, "p_u", p_u);
    set_r_num(session, "p", p_two);
    [df, chi2, p_two]
}

/// A number as an immediate command takes it, NaN for `.`, or `None`. Rust would also read `inf` and
/// `nan`.
pub(crate) fn number_argument(token: &str) -> Option<f64> {
    let is_number = token
        .bytes()
        .all(|b| !b.is_ascii_alphabetic() || matches!(b, b'e' | b'E'));
    match token {
        "." => Some(f64::NAN),
        _ => token.parse().ok().filter(|_| is_number),
    }
}

pub(crate) fn not_a_number(token: &str) -> SessionError {
    SessionError::runtime(7, format!("'{token}' found where number expected"))
}

/// `#obs #mean #sd` of `sdtesti` and `ttesti`. Black-box Stata 19.5: one row has no standard
/// deviation, only 0 or missing can stand there. Without a mean `sdtesti` still has its test.
pub(crate) fn sample_arguments(
    tokens: &[&str],
    needs_mean: bool,
) -> Result<[f64; 3], SessionError> {
    let number = |token: &str| number_argument(token).ok_or_else(|| not_a_number(token));
    let (n, mean, sd) = (number(tokens[0])?, number(tokens[1])?, number(tokens[2])?);
    let refused = |rc, what: &str| Err(SessionError::runtime(rc, what));
    if n.is_nan() || needs_mean && mean.is_nan() || sd.is_nan() && n != 1.0 {
        return refused(416, "missing values encountered");
    }
    if n < 0.0 || sd < 0.0 {
        return refused(411, "a count or a standard deviation is negative");
    }
    if n.fract() != 0.0 {
        return Err(not_a_number(tokens[0]));
    }
    if n == 0.0 {
        return refused(2000, "no observations");
    }
    if n == 1.0 && sd > 0.0 {
        return refused(499, "the standard deviation of one observation is missing");
    }
    let defined = n > 1.0 && sd.is_finite();
    Ok([n, mean, if defined { sd } else { f64::NAN }])
}

/// Execute `sdtesti #obs #mean #sd #val` (one-sample) or `sdtesti #obs1 #mean1 #sd1 #obs2 #mean2 #sd2`.
pub fn exec_sdtesti(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut seen_level = false;
    for opt in parse_options(opts_raw)? {
        level_option(session, &opt, &mut seen_level)?;
    }
    let toks: Vec<&str> = main.split_whitespace().collect();
    match toks.len() {
        4 => {
            let [n, _, sd] = sample_arguments(&toks[..3], false)?;
            let sd0 = number_argument(toks[3]).ok_or_else(|| not_a_number(toks[3]))?;
            if sd0.is_nan() {
                return Err(SessionError::runtime(416, "missing values encountered"));
            }
            if sd0 < 0.0 {
                let what = "the hypothesized standard deviation must not be negative";
                return Err(SessionError::runtime(411, what));
            }
            let sd0 = if sd0.is_finite() { sd0 } else { f64::NAN };
            post_sdtest_one(session, n, sd, sd0);
            Ok(())
        }
        6 => {
            let [n1, mean1, sd1] = sample_arguments(&toks[..3], false)?;
            let [n2, mean2, sd2] = sample_arguments(&toks[3..], false)?;
            // Without both means the values have no standard deviation together.
            let between = n1 * n2 / (n1 + n2) * (mean1 - mean2).powi(2);
            let within = (n1 - 1.0) * sd1 * sd1 + (n2 - 1.0) * sd2 * sd2;
            let sd_all = ((within + between) / (n1 + n2 - 1.0)).sqrt();
            post_sdtest_two(session, n1, sd1, n2, sd2, sd_all)
        }
        count => Err(SessionError::runtime(
            if count > 6 { 101 } else { 198 },
            "sdtesti requires 4 or 6 numbers",
        )),
    }
}

// =============================================================================================
// oneway — One-way analysis of variance
// =============================================================================================

/// Execute `oneway response_var factor_var [if] [in] [aw|fw] [, tabulate bonferroni scheffe sidak]`.
pub fn exec_oneway(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut include_missing = false;
    let mut seen_anova = false;
    let mut seen_tabulate = false;
    let mut seen_bonferroni = false;
    let mut seen_scheffe = false;
    let mut seen_sidak = false;
    let mut seen_label = false;
    let mut seen_wrap = false;
    let mut seen_means = false;
    let mut seen_standard = false;
    let mut seen_freq = false;
    let mut seen_obs = false;
    let mut seen_missing = false;
    let mut hidden: Vec<String> = Vec::new();
    // Black-box Stata 19.5: `oneway` options are case-sensitive (lowercase only), reject
    // duplicates and positive/negative conflicts (e.g. `t t`, `anova noanova`, `label nolabel`),
    // and accept exact documented minimum abbreviations including `label` and `no*` negations.
    let opt_abbrev = |typed: &str, full: &str, min_len: usize| {
        typed.len() >= min_len && typed.len() <= full.len() && full.starts_with(typed)
    };
    for opt in parse_options(opts_raw)? {
        let name = opt.name.as_str();
        let bad = || SessionError::syntax(format!("option {} not allowed on oneway", opt.name));
        if opt.arg.is_some() {
            return Err(bad());
        }
        let slot = if opt_abbrev(name, "missing", 2) {
            include_missing = true;
            &mut seen_missing
        } else if opt_abbrev(name, "nomissing", 4) {
            include_missing = false;
            &mut seen_missing
        } else if opt_abbrev(name, "anova", 1) || opt_abbrev(name, "noanova", 3) {
            &mut seen_anova
        } else if opt_abbrev(name, "tabulate", 1) {
            &mut seen_tabulate
        } else if opt_abbrev(name, "bonferroni", 1) {
            &mut seen_bonferroni
        } else if opt_abbrev(name, "scheffe", 2) {
            &mut seen_scheffe
        } else if opt_abbrev(name, "sidak", 2) {
            &mut seen_sidak
        } else if opt_abbrev(name, "label", 1) || opt_abbrev(name, "nolabel", 3) {
            &mut seen_label
        } else if opt_abbrev(name, "wrap", 1) || opt_abbrev(name, "nowrap", 3) {
            &mut seen_wrap
        } else if opt_abbrev(name, "means", 2) || opt_abbrev(name, "nomeans", 4) {
            &mut seen_means
        } else if opt_abbrev(name, "standard", 2) || opt_abbrev(name, "nostandard", 4) {
            &mut seen_standard
        } else if opt_abbrev(name, "freq", 1) || opt_abbrev(name, "nofreq", 3) {
            &mut seen_freq
        } else if opt_abbrev(name, "obs", 1) || opt_abbrev(name, "noobs", 3) {
            &mut seen_obs
        } else {
            return Err(bad());
        };
        if *slot {
            return Err(bad());
        }
        *slot = true;
        if name.starts_with("no") {
            hidden.push(name.to_string());
        }
    }
    let (body, weight) = extract_weight_clause(main)?;
    if let Some(w) = &weight
        && matches!(w.kind, WeightKind::Probability | WeightKind::Importance)
    {
        return Err(SessionError::runtime(
            101,
            format!("{} not allowed", w.kind.stata_name()),
        ));
    }
    let (var_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = resolve_varlist(session.dataset(), var_raw.trim(), false)?;
    let [y_var, g_var] = vars.as_slice() else {
        return Err(SessionError::syntax(
            "oneway requires a response variable and a factor variable",
        ));
    };
    let before = session.rng_state();
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let w_ast = weight.as_ref().map(|w| parse_expr(&w.expr)).transpose()?;
    let is_fw = matches!(weight.as_ref().map(|w| w.kind), Some(WeightKind::Frequency));

    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    enum OnewayGroup {
        Present(GroupVal),
        Missing(crate::session::StataMissing),
    }
    let mut groups: std::collections::BTreeMap<OnewayGroup, Vec<(f64, f64)>> =
        std::collections::BTreeMap::new();
    let mut raw_n = 0usize;
    let mut sum_w = 0.0;
    let data = session.dataset();
    let mut used = UsedRows::new(sample, data.n_obs());
    let numbers = numbers_at(session, y_var, &used)?;
    if let Some(group) = data.variable_index(g_var).filter(|_| used.any()) {
        let column = data.variables()[group].data();
        used.unselect_nan(&numbers);
        if !include_missing {
            used.unselect_missing(column);
        }
        let mut pairs: Vec<(f64, f64)> = numbers.iter().map(|&y| (y, 1.0)).collect();
        if let Some(ast) = &w_ast {
            for (place, row) in used.places() {
                pairs[place].1 = match eval_expr(ast, session, Some(row))? {
                    StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() => {
                        if is_fw && (v < 0.0 || (v - v.round()).abs() > 1e-12) {
                            return Err(SessionError::runtime(
                                401,
                                "may not use noninteger frequency weights",
                            ));
                        }
                        if v > 0.0 { v } else { f64::NAN }
                    }
                    _ => f64::NAN,
                };
            }
            // Rows without a weight do not count.
            let weights: Vec<f64> = pairs.iter().map(|pair| pair.1).collect();
            used.unselect_nan(&weights);
        }
        for (place, _) in used.places() {
            raw_n += 1;
            sum_w += pairs[place].1;
        }
        let levels = used.levels(data, group, session.processors());
        for (&row, pairs) in levels.first_rows.iter().zip(levels.parted(&pairs)) {
            let group = match (read_group_val(session, g_var, row)?, column.get_num(row)) {
                (Some(group), _) => OnewayGroup::Present(group),
                (None, Some(StataNum::Missing(code))) => OnewayGroup::Missing(code),
                (None, _) => OnewayGroup::Missing(StataMissing::Dot),
            };
            groups.insert(group, pairs);
        }
    }
    crate::estimation::sample::refuse_random_sample(session, &before, "oneway")?;
    let n_eff = if is_fw { sum_w } else { raw_n as f64 };
    let k = groups.len();
    if k < 2 || n_eff <= k as f64 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    // Scale aweights so weights sum to raw_n.
    let w_scale = if weight.is_some() && !is_fw {
        raw_n as f64 / sum_w
    } else {
        1.0
    };
    let grand_mean: f64 = groups
        .values()
        .flatten()
        .map(|(y, w)| y * w * w_scale)
        .sum::<f64>()
        / n_eff;

    let mut mss = 0.0;
    let mut rss = 0.0;
    let mut bart_df_sum = 0.0;
    let mut bart_log_sum = 0.0;
    let mut bart_inv_sum = 0.0;
    let mut bart_valid_groups = 0usize;
    for pairs in groups.values() {
        let ng: f64 = pairs.iter().map(|(_, w)| w * w_scale).sum();
        let mg: f64 = pairs.iter().map(|(y, w)| y * w * w_scale).sum::<f64>() / ng;
        mss += ng * (mg - grand_mean).powi(2);
        let ssg: f64 = pairs
            .iter()
            .map(|(y, w)| w * w_scale * (y - mg).powi(2))
            .sum();
        rss += ssg;
        let dfg = ng - 1.0;
        if dfg > 0.0 && ssg > 0.0 {
            let vg = ssg / dfg;
            bart_df_sum += dfg;
            bart_log_sum += dfg * vg.ln();
            bart_inv_sum += 1.0 / dfg;
            bart_valid_groups += 1;
        }
    }
    let df_m = (k - 1) as f64;
    let df_r = n_eff - k as f64;
    let f_stat = if rss > 0.0 {
        (mss / df_m) / (rss / df_r)
    } else {
        f64::NAN
    };
    let (chi2_bart, df_bart) = if bart_valid_groups == k && bart_df_sum > 0.0 && rss > 0.0 {
        let sp2 = rss / bart_df_sum;
        let num = bart_df_sum * sp2.ln() - bart_log_sum;
        let c = 1.0 + (bart_inv_sum - 1.0 / bart_df_sum) / (3.0 * df_m);
        (num / c, df_m)
    } else {
        (f64::NAN, f64::NAN)
    };

    session.r_returns_mut().clear();
    set_r_num(session, "N", n_eff);
    set_r_num(session, "df_m", df_m);
    set_r_num(session, "df_r", df_r);
    set_r_num(session, "mss", mss);
    set_r_num(session, "rss", rss);
    set_r_num(session, "F", f_stat);
    if chi2_bart.is_finite() {
        set_r_num(session, "chi2bart", chi2_bart);
        set_r_num(session, "df_bart", df_bart);
    }

    let off = |option: &str| hidden.iter().any(|name| option.starts_with(name.as_str()));
    let labels = !off("nolabel");
    let row = |names: [String; 2], pairs: &mut dyn Iterator<Item = &(f64, f64)>| {
        let (mut obs, mut freq, mut sum) = (0.0, 0.0, 0.0);
        let pairs: Vec<&(f64, f64)> = pairs.collect();
        for (y, w) in &pairs {
            obs += 1.0;
            freq += w;
            sum += y * w;
        }
        let mean = sum / freq;
        let squares: f64 = pairs.iter().map(|(y, w)| w * (y - mean).powi(2)).sum();
        // Analytic weights are scaled to the number of rows.
        let (n, squares) = match is_fw {
            true => (freq, squares),
            false => (obs, squares * obs / freq),
        };
        let sd = if n > 1.0 {
            (squares / (n - 1.0)).sqrt()
        } else {
            0.0
        };
        OnewayRow {
            names,
            mean,
            sd,
            freq,
            obs: n,
        }
    };
    // All that follows is the text.
    if !session.output_enabled() {
        return Ok(());
    }
    let data = session.dataset();
    let var_of = |name: &str| data.variable(name);
    let title = |name: &str| match var_of(name).and_then(|v| v.label.as_deref()) {
        Some(label) if !label.trim().is_empty() => Some(label.to_string()),
        _ => None,
    };
    let group_var = var_of(g_var);
    let group_type = group_var.map(|var| var.storage_type());
    let of_strings = matches!(
        group_type,
        Some(StataStorageType::Str(_) | StataStorageType::StrL)
    );
    let names = |group: &OnewayGroup| -> [String; 2] {
        let number = match group {
            OnewayGroup::Present(GroupVal::Str(text)) => {
                let text = display_text(text);
                return [text.to_string(), fit_cell(&text, 8, false)];
            }
            OnewayGroup::Present(GroupVal::Num(x)) => StataNum::Finite(*x),
            OnewayGroup::Missing(_) if of_strings => return Default::default(),
            OnewayGroup::Missing(code) => StataNum::Missing(*code),
        };
        let label = group_var
            .filter(|_| labels)
            .and_then(|var| lookup_value_label(data, var, number));
        if let Some(label) = label {
            return [first_columns(label, 9), first_columns(label, 8)].map(str::to_string);
        }
        let format = group_var.map_or("", |var| var.display_format.as_str());
        [9, 8].map(|width| {
            let format = result_tables::resized_format(format, width);
            let text = format_display_padded(number, &format).unwrap_or_default();
            fit_cell(text.trim(), 9, false).trim().to_string()
        })
    };
    let format = var_of(y_var).map_or("", |var| var.display_format.as_str());
    let formats = [10, 8].map(|width| result_tables::resized_format(format, width));
    let mut rows: Vec<OnewayRow> = groups
        .iter()
        .map(|(group, pairs)| row(names(group), &mut pairs.iter()))
        .collect();
    // The empty text comes before all other ones.
    if of_strings && matches!(groups.keys().last(), Some(OnewayGroup::Missing(_))) {
        rows.rotate_right(1);
    }
    let mut tables: Vec<String> = Vec::new();
    let part_asked = seen_means || seen_standard || seen_freq || seen_obs;
    let part_hidden = ["nomeans", "nostandard", "nofreq"]
        .iter()
        .any(|part| off(part));
    if seen_tabulate || part_asked || part_hidden {
        let on = |seen: bool, off_name: &str| seen && !off(off_name);
        let mut columns = [
            on(seen_means, "nomeans"),
            on(seen_standard, "nostandard"),
            on(seen_freq, "nofreq"),
        ];
        // Black-box Stata 19.5: `obs` without `tabulate` shows nothing else.
        if !columns.contains(&true) && (seen_tabulate || !seen_obs) {
            columns = ["nomeans", "nostandard", "nofreq"].map(|option| !off(option));
        }
        let obs = !off("noobs") && (seen_obs || weight.is_some());
        let columns = [columns[0], columns[1], columns[2], obs];
        let stub = match group_type {
            Some(StataStorageType::Str(width)) => usize::from(width).clamp(12, 34),
            Some(StataStorageType::StrL) => 34,
            _ => 12,
        };
        let mut rows_shown = rows.clone();
        for row in &mut rows_shown {
            row.names[0] = fit_cell(&row.names[0], stub - 1, false);
        }
        if columns.contains(&true) {
            tables.push(result_tables::summary_by_group(
                &title(y_var).unwrap_or_else(|| y_var.clone()),
                &title(g_var).unwrap_or_else(|| g_var.clone()),
                stub,
                columns,
                &formats[0],
                &rows_shown,
                &row(Default::default(), &mut groups.values().flatten()),
            ));
        }
    }
    if !off("noanova") {
        tables.push(result_tables::analysis_of_variance(session.r_returns()));
    }
    let short = |name: &str| title(name).unwrap_or_else(|| abbreviated_name(name, 12));
    let titles = [short(y_var), short(g_var)];
    let pairs = (k * (k - 1) / 2) as f64;
    let tail = |t: f64| f_tail(1.0, df_r, t * t);
    let bonferroni = |t: f64| match pairs * tail(t) {
        p if p.is_nan() => p,
        p => p.min(1.0),
    };
    type Adjusted<'a> = &'a dyn Fn(f64) -> f64;
    let methods: [(bool, &str, Adjusted); 3] = [
        (seen_bonferroni, "Bonferroni", &bonferroni),
        (seen_scheffe, "Scheffe", &|t| {
            f_tail(df_m, df_r, t * t / df_m)
        }),
        (seen_sidak, "Sidak", &|t| 1.0 - (1.0 - tail(t)).powf(pairs)),
    ];
    for (_, name, p) in methods.iter().filter(|method| method.0) {
        let titles = [titles[0].as_str(), titles[1].as_str()];
        let table = result_tables::pairwise_means(titles, name, &rows, &formats[1], rss / df_r, *p);
        tables.push(table);
    }
    for table in &tables {
        session.write_output_line(table);
    }
    Ok(())
}

// =============================================================================================
// signtest — Sign test of matched pairs
// =============================================================================================

/// Execute `signtest varname = exp [if] [in]`.
pub fn exec_signtest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::runtime(101, "options not allowed"));
    }
    let (spec, if_expr, in_range) = extract_if_in(main)?;
    // Only the first `=` belongs to the command: the expression may compare values.
    let parts = spec.split_once('=');
    let Some((lhs_raw, rhs_raw)) = parts.filter(|(_, rhs)| !rhs.starts_with('=')) else {
        return Err(SessionError::syntax("signtest expects `varname = exp`"));
    };
    let lhs_vars = resolve_varlist(session.dataset(), lhs_raw.trim(), false)?;
    let [v1] = lhs_vars.as_slice() else {
        return Err(SessionError::runtime(
            103,
            "signtest requires one LHS variable",
        ));
    };
    let rhs_ast = parse_expr(rhs_raw.trim())?;
    let listed = session.dataset().variable(v1);
    let is_text = listed.is_some_and(|v| v.storage_type().is_string());
    if is_text || crate::runtime::str_expr::is_string(&rhs_ast, session) {
        return Err(SessionError::type_mismatch("type mismatch"));
    }
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;

    let mut used = UsedRows::new(sample, session.dataset().n_obs());
    let numbers = numbers_at(session, v1, &used)?;
    used.unselect_nan(&numbers);
    let rows = || used.places().map(|(_, row)| row);
    // An expression that draws numbers, adds up or can fail is computed row by row.
    let bound = BoundNumExpr::compile(&rhs_ast, session, None, false);
    if rows().next().is_none() {
        // No row tells that the expression is a text or has an unknown name: the first one does.
        // Numbers drawn for this are given back.
        let first = (session.dataset().n_obs() > 0).then_some(0);
        let draws = session.rng_state();
        let value = eval_expr(&rhs_ast, session, first);
        session.set_rng_state(draws);
        match value {
            Ok(StataValue::Numeric(_)) => {}
            Ok(_) => return Err(SessionError::type_mismatch("type mismatch")),
            Err(refused) if bound.is_none() || matches!(refused.rc(), 109 | 111) => {
                return Err(refused);
            }
            Err(_) => {}
        }
    }
    let compared: Vec<StataNum> = match bound.filter(|bound| !bound.has_running_sum()) {
        Some(BoundNumExpr::Const(value)) => vec![value; rows().count()],
        Some(bound) => values_in_rows(&bound, &BoundEvalCtx::from_session(session), rows()),
        None => {
            let value = |row| match eval_expr(&rhs_ast, session, Some(row))? {
                StataValue::Numeric(value) => Ok(value),
                _ => Err(SessionError::type_mismatch("type mismatch")),
            };
            rows().map(value).collect::<Result<_, SessionError>>()?
        }
    };

    let (mut n_pos, mut n_neg, mut n_tie) = (0u64, 0u64, 0u64);
    for ((place, _), y) in used.places().zip(compared) {
        let (x, Some(y)) = (numbers[place], y.finite()) else {
            continue;
        };
        if x > y {
            n_pos += 1;
        } else if x < y {
            n_neg += 1;
        } else {
            n_tie += 1;
        }
    }
    let n_nz = n_pos + n_neg;
    // Exact lower/upper Binomial(n_nz, 0.5) tail summed directly in log-space (no `1 - cdf` cancellation).
    let binom_half_lower = |n_tot: u64, k_max: u64| -> f64 {
        let nf = n_tot as f64;
        let ln_n_fac = statrs::function::gamma::ln_gamma(nf + 1.0);
        let ln2 = std::f64::consts::LN_2;
        let mut sum = 0.0;
        for j in 0..=k_max {
            let jf = j as f64;
            let lp = ln_n_fac
                - statrs::function::gamma::ln_gamma(jf + 1.0)
                - statrs::function::gamma::ln_gamma(nf - jf + 1.0)
                - nf * ln2;
            sum += lp.exp();
        }
        sum.clamp(0.0, 1.0)
    };
    let (p_pos, p_neg, p_2) = if n_nz == 0 {
        (1.0, 1.0, 1.0)
    } else {
        // Upper tail P(X >= n_pos) = P(X <= n_neg) by symmetry of Bin(n_nz, 0.5).
        let pp = if n_pos == 0 {
            1.0
        } else if n_neg <= n_pos {
            binom_half_lower(n_nz, n_neg)
        } else {
            (1.0 - binom_half_lower(n_nz, n_pos - 1)).clamp(0.0, 1.0)
        };
        let pn = if n_neg == 0 {
            1.0
        } else if n_pos <= n_neg {
            binom_half_lower(n_nz, n_pos)
        } else {
            (1.0 - binom_half_lower(n_nz, n_neg - 1)).clamp(0.0, 1.0)
        };
        let p2 = (2.0 * binom_half_lower(n_nz, n_pos.min(n_neg))).min(1.0);
        (pp, pn, p2)
    };
    session.r_returns_mut().clear();
    set_r_num(session, "N", (n_pos + n_neg + n_tie) as f64);
    set_r_num(session, "N_pos", n_pos as f64);
    set_r_num(session, "N_neg", n_neg as f64);
    set_r_num(session, "N_tie", n_tie as f64);
    set_r_num(session, "p_pos", p_pos);
    set_r_num(session, "p_neg", p_neg);
    set_r_num(session, "p_2", p_2);
    set_r_num(session, "p", p_2);
    set_r_num(session, "p_l", p_neg);
    set_r_num(session, "p_u", p_pos);
    session.write_output_line(&format!(
        "Sign test: pos={n_pos}, neg={n_neg}, tie={n_tie}, two-sided p={p_2:.4}"
    ));
    Ok(())
}

// =============================================================================================
// pcorr — Partial and semipartial correlation coefficients
// =============================================================================================

/// Execute `pcorr depvar varlist [if] [in] [aw|fw]`: arithmetic on the `regress` of the same list,
/// which stays in `e()`. An error clears `r()`, like the command itself.
pub fn exec_pcorr(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let shown = session.output_enabled();
    session.set_output_enabled(false);
    let fitted = regress_for_pcorr(session, rest);
    session.set_output_enabled(shown);
    session.r_returns_mut().clear();
    fitted?;

    let e = session.e_returns();
    let scalar = |name: &str| e_number(session, name).unwrap_or(f64::NAN);
    let (n, df, r2) = (scalar("N"), scalar("df_r"), scalar("r2"));
    let (Some(b), Some(v)) = (e.get_matrix("b"), e.get_matrix("V")) else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let cell = |m: &StataMatrix, at: usize| match m.values[at] {
        MatrixCell::Finite(v) => v,
        MatrixCell::Missing(_) => f64::NAN,
    };
    // Like Stata's `test`, no number for a term with `V[j, j] / s^2` up to 1e-19.
    let smallest = 1e-19 * scalar("rmse").powi(2);
    let t = |j: usize| match cell(v, j * (b.cols + 1)) {
        variance if variance > smallest => cell(b, j) / variance.sqrt(),
        _ => f64::NAN,
    };
    let k = b.cols - 1;
    // A collinear regressor stands here without the mark that it has in `e(b)`. If it is the
    // repetition of another one, it has its numbers.
    let names: Vec<String> = (b.col_stripes[..k].iter())
        .map(|(_, name)| without_omission_marks(name))
        .collect();
    let rows: Vec<(String, String)> = (names.iter())
        .map(|name| (String::new(), name.clone()))
        .collect();
    let column = |title: &str, of: &dyn Fn(f64) -> f64| {
        let cells = (names.iter())
            .map(|name| {
                let first = names.iter().position(|other| other == name);
                (first.map(|j| of(t(j))).filter(|v| v.is_finite()))
                    .map_or(MatrixCell::Missing(StataMissing::Dot), MatrixCell::Finite)
            })
            .collect();
        let title = vec![(String::new(), title.to_string())];
        StataMatrix::new(k, 1, rows.clone(), title, cells)
    };
    let partial = column("Partial Correlation", &|t| t / (t * t + df).sqrt());
    let semipartial = column("Semipartial Correlation", &|t| {
        t * ((1.0 - r2).max(0.0) / df).sqrt()
    });
    let y_var = e.get_macro("depvar").unwrap_or_default().to_string();

    set_r_num(session, "N", n);
    set_r_num(session, "df", df);
    let r = session.r_returns_mut();
    r.set_matrix("p_corr", partial);
    r.set_matrix("sp_corr", semipartial);
    session.write_output_line(&format!(
        "Partial and semipartial correlations of {y_var} (N = {n:.0}, df = {df:.0})"
    ));
    Ok(())
}

/// A term of `e(b)` as it was before its omission: `2.g` for `2o.g`, `L.x` for `oL.x`. Terms with a
/// base level stay.
fn without_omission_marks(term: &str) -> String {
    let parts = || {
        term.split('#')
            .map(|part| part.split_once('.').unwrap_or(("", part)))
    };
    if parts().any(|(operator, _)| operator.ends_with('b')) {
        return term.to_string();
    }
    let plain = parts().map(|(operator, name)| match operator.replace('o', "") {
        none if none.is_empty() => name.to_string(),
        operator => format!("{operator}.{name}"),
    });
    plain.collect::<Vec<_>>().join("#")
}

/// The regression behind `pcorr`. Black-box Stata 19.5: it stops with r(102) if that has an
/// `e(rank)` below 3, so also for a constant `depvar`, an exact fit and `yr yr2`.
fn regress_for_pcorr(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let main = split_options(rest).0;
    if main.len() < rest.len() {
        return Err(SessionError::runtime(101, "options not allowed"));
    }
    let (body, weight) = extract_weight_clause(main)?;
    if let Some(w) = &weight
        && matches!(w.kind, WeightKind::Importance | WeightKind::Probability)
    {
        let kind = w.kind.stata_name();
        return Err(SessionError::runtime(101, format!("{kind}s not allowed")));
    }
    let varlist = extract_if_in(&body)?.0;
    let too_few = || SessionError::runtime(102, "too few variables specified");
    if varlist.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if resolve_varlist(session.dataset(), varlist.trim(), false).is_ok_and(|vars| vars.len() < 2) {
        return Err(too_few());
    }
    // Such a term keeps its mark in the rows, and `e(b)` does not tell it from an omission.
    let typed = varlist.to_lowercase();
    let mut words = typed.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.'));
    let omits = |word: &str| word.split_once('.').is_some_and(|w| w.0.contains('o'));
    if typed.contains("o(") || words.any(omits) {
        return Err(SessionError::not_implemented("pcorr with the operator o."));
    }
    // Weights that are refused leave the old results.
    let before = weight.map(|_| session.estimation_snapshot());
    if let Err(error) = exec_regress(session, main) {
        if let (401 | 402, Some(before)) = (error.rc(), before) {
            session.restore_estimation_snapshot(before);
        }
        return Err(error);
    }
    if e_number(session, "rank").is_some_and(|rank| rank >= 3.0) {
        Ok(())
    } else {
        Err(too_few())
    }
}

fn e_number(session: &StataSession, name: &str) -> Option<f64> {
    match session.e_returns().get_scalar(name) {
        Some(StataScalar::Float(value)) => Some(*value),
        _ => None,
    }
}

#[cfg(test)]
mod exact_tests {
    use super::exact_two_by_k;

    /// A typed `o.` would stay in the names of the rows.
    #[test]
    fn pcorr_refuses_typed_omissions() {
        let mut s = crate::session::StataSession::new(std::env::temp_dir());
        let data = "set obs 40\ngen t = _n\ntsset t\ngen o = mod(_n, 3)\ngen u = sin(_n)\n\
                    gen y = cos(_n * _n)\ngen str8 co = \"Co. A\"";
        s.eval(data).expect("data");
        for (list, refused) in [
            ("o.u u t", true),
            ("u co.t o", true),
            ("(O.u t) o", true),
            ("io(1 2).o u", true),
            ("u oL.u t", true),
            ("i.o u L.t if co == \"Co. A\"", false),
            ("ib(none).o c.o#c.u u", false),
        ] {
            let rc = s.eval(&format!("pcorr y {list}")).err().map(|e| e.rc());
            assert_eq!(rc, refused.then_some(199), "{list}");
        }
    }

    /// Groups with very many observations are computed or refused at once, not gone through pair
    /// by pair.
    #[test]
    fn exact_two_by_k_large_groups() {
        // No table is more likely than this one, so 1 (Stata 19.5 loses a little: .9999999184).
        let halves = [150_000.0; 3];
        let (p, one_sided) = exact_two_by_k(&halves, &halves).expect("computed");
        assert!((p - 1.0).abs() < 1e-9, "{p}");
        assert!(one_sided.is_none());
        let millions = [1_000_000.0; 4];
        assert!(exact_two_by_k(&millions, &millions).is_none());
    }
}
