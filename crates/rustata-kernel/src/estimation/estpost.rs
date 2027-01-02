//! `estpost`: post summary statistics as `e()` results for `esttab`/`estout`.
//!
//! - bare `estpost` is a no-op;
//! - `estpost tabstat varlist [if] [in] [weight] [, statistics() columns() by() nototal
//!   listwise missing]` posts one `1 × n` matrix per variable (`columns(variables)`, the default)
//!   or per statistic (`columns(statistics)`), plus `e(N)` and the `cmd`/`subcmd`/`wtype`/
//!   `wexp`/`stats`/`vars`/`byvar` macros. It posts neither `e(b)` nor `e(sample)`.

use crate::commands::data_glue::{detail_percentile, pctile_cuts, place_percentiles};
use crate::commands::{
    SelectedRows, eval_row_mask, eval_row_selection, extract_if_in, parse_options, resolve_varlist,
    split_options,
};
use crate::dataset::{ColumnData, StataDataset, StataNum, StataValue, StataVariable};
use crate::estimation::pairwise::{numbers_of_columns, sums_of_pairs, sums_side_by_side};
use crate::estimation::sample::{
    WeightKind, extract_weight_clause, extract_weight_clause_with_default,
};
use crate::runtime::expr::{Expr, eval_expr, parse_expr};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};
use rustata_mata::pairwise::{Both, place_of_pair};

/// Execute `estpost [subcommand ...]`.
pub fn exec_estpost(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let split = trimmed
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(trimmed.len());
    let (sub, tail) = trimmed.split_at(split);
    match sub.to_ascii_lowercase().as_str() {
        "tabstat" => estpost_tabstat(session, tail)?,
        "ta" | "tab" | "tabu" | "tabul" | "tabula" | "tabulat" | "tabulate" => {
            estpost_tabulate(session, tail)?
        }
        "margins" => crate::estimation::margins::estpost_margins(session, tail)?,
        s if s.len() >= 2 && "summarize".starts_with(s) => estpost_summarize(session, tail)?,
        s if s.len() >= 3 && "correlate".starts_with(s) => estpost_correlate(session, tail)?,
        "ttest" => estpost_ttest(session, tail)?,
        "prtest" => estpost_prtest(session, tail)?,
        other => return Err(SessionError::not_implemented(format!("estpost {other}"))),
    }
    // `estpost` leaves its results in `e()` only: `r()` is empty afterwards.
    session.r_returns_mut().clear();
    Ok(())
}

/// The name of an option in lowercase, and in full if the subcommands share it.
fn full_name(name: &str) -> String {
    const SHARED: [(&str, usize); 6] = [
        ("listwise", 4),
        ("casewise", 4),
        ("esample", 2),
        ("nototal", 3),
        ("unequal", 3),
        ("welch", 1),
    ];
    let name = name.to_ascii_lowercase();
    let is_short = |(full, min): &&(&str, usize)| name.len() >= *min && full.starts_with(&name);
    let full = SHARED
        .iter()
        .find(is_short)
        .map(|(full, _)| full.to_string());
    full.unwrap_or(name)
}

/// Canonical `tabstat` statistic names for one `statistics()` token (`q` expands to the
/// quartiles), matching StataNow/SE 19.5 `estpost tabstat` minimum abbreviations.
fn canonical_stats(token: &str) -> Result<Vec<String>, SessionError> {
    let t = token.to_ascii_lowercase();
    let one = |s: &str| Ok(vec![s.to_string()]);
    if t.len() >= 2 && "mean".starts_with(&t) {
        return one("mean");
    }
    if t == "n" || (t.len() >= 2 && "count".starts_with(&t)) {
        return one("count");
    }
    if t.len() >= 2 && "sum".starts_with(&t) {
        return one("sum");
    }
    if t.len() >= 2 && "max".starts_with(&t) {
        return one("max");
    }
    if t.len() >= 2 && "min".starts_with(&t) {
        return one("min");
    }
    if !t.is_empty() && "range".starts_with(&t) {
        return one("range");
    }
    if t == "sd" {
        return one("sd");
    }
    if !t.is_empty() && "variance".starts_with(&t) {
        return one("variance");
    }
    if t == "cv" {
        return one("cv");
    }
    if t == "sdmean" || (t.len() >= 3 && "semean".starts_with(&t)) {
        return one("semean");
    }
    if t.len() >= 2 && "skewness".starts_with(&t) {
        return one("skewness");
    }
    if !t.is_empty() && "kurtosis".starts_with(&t) {
        return one("kurtosis");
    }
    if t.len() >= 3 && "median".starts_with(&t) {
        return one("p50");
    }
    if t == "iqr" {
        return one("iqr");
    }
    if t == "q" {
        return Ok(vec!["p25".into(), "p50".into(), "p75".into()]);
    }
    if let Some(p) = t.strip_prefix('p')
        && matches!(
            p,
            "1" | "5" | "10" | "25" | "50" | "75" | "90" | "95" | "99"
        )
    {
        return one(&t);
    }
    Err(SessionError::runtime(
        198,
        format!("{token} invalid statistic"),
    ))
}

/// The percentile that a statistic is named after.
fn percent_of(name: &str) -> Option<u32> {
    name.strip_prefix('p').and_then(|p| p.parse().ok())
}

/// The statistics `names` of `(value, weight)` pairs; `None` is missing. Every sum runs over the
/// pairs in their order, so a statistic has the same bits whichever others are asked for.
pub(crate) fn tabstat_stats<S: AsRef<str>>(
    names: &[S],
    vals: &[(f64, f64)],
    kind: Option<WeightKind>,
) -> Vec<Option<f64>> {
    let names = || names.iter().map(AsRef::as_ref);
    let n = vals.len() as f64;
    // As `Iterator::sum` begins.
    let mut sums = [-0.0; 2];
    let first = vals.first().map_or(f64::NAN, |v| v.0);
    let (mut lowest, mut highest) = (first, first);
    for (x, w) in vals {
        sums[0] += w;
        sums[1] += x * w;
        lowest = if x.total_cmp(&lowest).is_lt() {
            *x
        } else {
            lowest
        };
        highest = if x.total_cmp(&highest).is_gt() {
            *x
        } else {
            highest
        };
    }
    let [w_sum, sum] = sums;
    let frequency = kind == Some(WeightKind::Frequency);
    let count = if frequency { w_sum } else { n };
    let mean = sum / w_sum;
    // Analytic weights are rescaled to sum to the observation count.
    let scale = if frequency { 1.0 } else { n / w_sum };
    // Sums of the second, third and fourth power of the distance from the mean.
    let has_shape = names().any(|name| matches!(name, "skewness" | "kurtosis"));
    let has_spread = names().any(|name| matches!(name, "variance" | "sd" | "cv" | "semean"));
    let mut powers = [-0.0; 3];
    if has_shape {
        for (x, w) in vals {
            let (weight, distance) = (w * scale, x - mean);
            let square = distance * distance;
            powers[0] += weight * square;
            powers[1] += weight * (distance * square);
            powers[2] += weight * (square * square);
        }
    } else if has_spread {
        for (x, w) in vals {
            let distance = x - mean;
            powers[0] += w * scale * (distance * distance);
        }
    }
    let variance = (count > 1.0).then(|| powers[0] / (count - 1.0));
    let m2 = powers[0] / count;
    // The percentiles of all names, from one order of the values.
    let mut percents: Vec<u32> = names().filter_map(percent_of).collect();
    if names().any(|name| name == "iqr") {
        percents.extend([25, 75]);
    }
    percents.sort_unstable();
    percents.dedup();
    let cuts = if percents.is_empty() || vals.is_empty() {
        Vec::new()
    } else if kind.is_some() {
        let mut sorted = vals.to_vec();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let wanted: Vec<f64> = percents.iter().map(|&p| f64::from(p)).collect();
        pctile_cuts(&sorted, &wanted, true)
    } else {
        let mut values: Vec<f64> = vals.iter().map(|v| v.0).collect();
        place_percentiles(&mut values, &percents, false);
        let cut = |&p: &u32| detail_percentile(&values, f64::from(p));
        percents.iter().map(cut).collect()
    };
    let percentile = |p: u32| Some(cuts[percents.binary_search(&p).ok()?]);
    let value = |name: &str| match name {
        "count" => Some(count),
        "sum" => Some(sum),
        "sum_w" => Some(w_sum),
        _ if vals.is_empty() => None,
        "mean" => Some(mean),
        "max" => Some(highest),
        "min" => Some(lowest),
        "range" => Some(highest - lowest),
        "variance" => variance,
        "sd" => variance.map(f64::sqrt),
        "cv" => variance.map(|v| v.sqrt() / mean),
        "semean" => variance.map(|v| (v / count).sqrt()),
        "skewness" => Some(powers[1] / count / m2.powf(1.5)),
        "kurtosis" => Some(powers[2] / count / (m2 * m2)),
        "iqr" => Some(percentile(75)? - percentile(25)?),
        _ => percent_of(name).and_then(percentile),
    };
    names().map(value).collect()
}

fn row_vector(row: &str, cols: Vec<(String, String)>, values: Vec<Option<f64>>) -> StataMatrix {
    StataMatrix {
        rows: 1,
        cols: cols.len(),
        row_stripes: vec![(String::new(), row.to_string())],
        col_stripes: cols,
        values: values
            .into_iter()
            .map(|v| match v {
                Some(x) if x.is_finite() => MatrixCell::Finite(x),
                _ => MatrixCell::Missing(StataMissing::Dot),
            })
            .collect(),
        notes: Default::default(),
    }
}

/// Display label of one `by()` group: the value label when one is attached, else the value.
fn group_label(session: &StataSession, byvar: &str, key: &GroupKey) -> String {
    match key {
        GroupKey::Str(s) => s.clone(),
        // Black-box Stata 19.5 (`by(g) missing`): `.` -> `_missing_`, `.a` -> `_missing_a`.
        GroupKey::Missing(m) => format!("_missing_{}", m.as_str().trim_start_matches('.')),
        GroupKey::Num(v) => {
            let ds = session.dataset();
            if let Some(var) = ds.variable(byvar)
                && let Some(vl) = var.value_label_name.as_deref()
                && let Some(map) = ds.value_labels().get(vl)
                && v.fract() == 0.0
                && let Ok(k) = i32::try_from(*v as i64)
                && let Some(text) = map.get(&k)
            {
                return text.clone();
            }
            StataScalar::Float(*v).to_macro_string()
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum GroupKey {
    Num(f64),
    Missing(crate::session::StataMissing),
    Str(String),
}

fn estpost_tabstat(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut stats: Vec<String> = Vec::new();
    let mut by_stat_columns: Option<bool> = None;
    let mut byvar: Option<String> = None;
    let mut total = true;
    let mut listwise = false;
    let mut include_missing = false;
    let mut post_esample = false;
    for opt in parse_options(opts_raw)? {
        let lower = full_name(&opt.name);
        let arg = opt.arg.as_deref().unwrap_or("").trim();
        match lower.as_str() {
            "s" | "st" | "sta" | "stat" | "stats" | "stati" | "statis" | "statist" | "statisti"
            | "statistic" | "statistics" => {
                // Black-box Stata 19.5 (`estpost tabstat`): trailing/standalone commas and `,,`
                // separators are accepted (`s(mean, sd)`, `s(mean , sd)`, `s(mean,,sd)`), while a
                // single unspaced `mean,sd` remains `r(198)`.
                let mut saw_comma = false;
                let before = stats.len();
                for raw_tok in crate::commands::split_quoted_tokens(arg)? {
                    let unquoted = if raw_tok.starts_with('"') || raw_tok.starts_with("`\"") {
                        crate::commands::unquote_stata_string(&raw_tok)?
                    } else {
                        raw_tok
                    };
                    for piece in unquoted.split_whitespace() {
                        if piece.bytes().all(|b| b == b',') {
                            saw_comma = true;
                            continue;
                        }
                        for sub in piece.split(",,") {
                            let word = sub.trim_end_matches(',');
                            if word.is_empty() {
                                saw_comma = true;
                                continue;
                            }
                            stats.extend(canonical_stats(word)?);
                        }
                    }
                }
                if stats.len() == before && saw_comma {
                    return Err(SessionError::runtime(198, ", invalid statistic"));
                }
            }
            "c" | "co" | "col" | "colu" | "colum" | "column" | "columns" => {
                if arg == "stats" || !arg.is_empty() && "statistics".starts_with(arg) {
                    by_stat_columns = Some(true);
                } else if !arg.is_empty() && "variables".starts_with(arg) {
                    by_stat_columns = Some(false);
                } else if !arg.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        format!("columns({arg}) invalid"),
                    ));
                }
            }
            "by" => byvar = Some(arg.to_string()),
            "nototal" | "nototals" => total = false,
            "listwise" | "casewise" => listwise = true,
            "esample" if opt.arg.is_none() => post_esample = true,
            "m" | "mi" | "mis" | "miss" | "missi" | "missin" | "missing" => {
                include_missing = true;
            }
            "q" | "qui" | "quietly" | "elabels" => {}
            _ => {
                return Err(SessionError::not_implemented(format!(
                    "estpost tabstat option {}()",
                    opt.name
                )));
            }
        }
    }
    if stats.is_empty() {
        stats.push("mean".to_string());
    }
    let (body, weight) = extract_weight_clause(main_raw)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    // Black-box Stata 19.5: a single variable defaults to columns(statistics) (e(mean), e(sd)).
    let by_stat_columns = by_stat_columns.unwrap_or(vars.len() == 1);
    let kind = weight.as_ref().map(|w| w.kind);
    // Black-box Stata 19.5 (`estout` `estpost tabstat`): only `fweight`s and `aweight`s.
    if matches!(kind, Some(WeightKind::Probability | WeightKind::Importance)) {
        return Err(SessionError::runtime(
            101,
            format!("{}s not allowed", kind.map_or("", |k| k.stata_name())),
        ));
    }
    let weight_ast = weight.as_ref().map(|w| parse_expr(&w.expr)).transpose()?;

    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let n_obs = ds.n_obs();
    let num_value = |col: &ColumnData, row: usize| col.get_num(row).and_then(StataNum::finite);
    let mut cols = Vec::with_capacity(vars.len());
    for name in &vars {
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {name} is string; numeric variable required"
            )));
        }
        cols.push(var.data());
    }
    let by_col = match &byvar {
        Some(b) => Some(
            ds.variable(b)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {b} not found")))?
                .data(),
        ),
        None => None,
    };
    let group_of = |row: usize| -> Option<GroupKey> {
        let col = by_col?;
        match col.get(row) {
            Some(StataValue::Numeric(StataNum::Finite(x))) => Some(GroupKey::Num(x)),
            Some(StataValue::Numeric(StataNum::Missing(m))) => Some(GroupKey::Missing(m)),
            Some(StataValue::Str(s)) => Some(GroupKey::Str(s)),
            Some(StataValue::StrBytes(b)) => Some(GroupKey::Str(
                crate::byte_text::bytes_to_text(&b).into_owned(),
            )),
            Some(StataValue::StrL(v)) => Some(GroupKey::Str(
                crate::byte_text::bytes_to_text(v.as_bytes()).into_owned(),
            )),
            _ => None,
        }
    };
    // Black-box Stata 19.5: the weights are validated on every `if`/`in` row, before rows are
    // dropped for a missing `by()` group, `listwise`, or missing every requested variable (a
    // negative `fweight` on a row where `x` is missing is still `r(402)`); a zero or missing
    // weight drops the row.
    let weights = match &weight_ast {
        Some(ast) => row_weights(session, kind, ast, &mut mask)?,
        None => vec![1.0; n_obs],
    };
    if let Some(column) = by_col.filter(|_| !include_missing) {
        column.unselect_missing(&mut mask);
    }
    // Black-box Stata 19.5: an observation missing on every requested variable is not in the
    // sample (`e(N)`, groups), e.g. `x` only in row 1, `y` only in row 2 -> `e(N) = 2`.
    unselect_empty_rows(&cols, listwise, &mut mask);
    let n_sample = mask.iter().filter(|m| **m).count();
    if n_sample == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let sample_rows: Vec<usize> = (0..n_obs).filter(|r| mask[*r]).collect();
    // (label, rows) per column group: in sorted order, then the total.
    let mut col_groups: Vec<(String, Vec<usize>)> = Vec::new();
    if let Some(b) = &byvar {
        let column = ds.variable_index(b).expect("the variable of by()");
        let found = ds.group_rows_sorted(&[column], &sample_rows);
        let keyed = found
            .iter()
            .filter_map(|rows| Some((group_of(*rows.first()?)?, rows.to_vec())));
        let mut groups: Vec<(GroupKey, Vec<usize>)> = keyed.collect();
        // Numeric ascending, then the missing codes `. < .a < ... < .z`, then strings.
        let rank = |k: &GroupKey| match k {
            GroupKey::Num(_) => 0,
            GroupKey::Missing(_) => 1,
            GroupKey::Str(_) => 2,
        };
        groups.sort_by(|a, b| match (&a.0, &b.0) {
            (GroupKey::Num(x), GroupKey::Num(y)) => x.total_cmp(y),
            (GroupKey::Missing(x), GroupKey::Missing(y)) => x.cmp(y),
            (GroupKey::Str(x), GroupKey::Str(y)) => x.as_bytes().cmp(y.as_bytes()),
            (a, b) => rank(a).cmp(&rank(b)),
        });
        // Texts that are stored in another way can still read the same.
        join_equal_keys(&mut groups);
        for (key, rows) in groups {
            col_groups.push((group_label(session, b, &key), rows));
        }
        if total {
            col_groups.push(("Total".to_string(), sample_rows));
        }
    } else {
        col_groups.push((String::new(), sample_rows));
    }

    // values[v][g][s]
    let values: Vec<Vec<Vec<Option<f64>>>> = cols
        .iter()
        .map(|col| {
            col_groups
                .iter()
                .map(|(_, rows)| {
                    let pairs: Vec<(f64, f64)> = rows
                        .iter()
                        .filter_map(|&r| num_value(col, r).map(|x| (x, weights[r])))
                        .collect();
                    tabstat_stats(&stats, &pairs, kind)
                })
                .collect()
        })
        .collect();

    let has_by = byvar.is_some();
    let mut matrices: Vec<(String, StataMatrix)> = Vec::new();
    if by_stat_columns {
        for (si, s) in stats.iter().enumerate() {
            let mut stripes = Vec::new();
            let mut vals = Vec::new();
            for (gi, (glabel, _)) in col_groups.iter().enumerate() {
                for (vi, v) in vars.iter().enumerate() {
                    let stripe = match (has_by, vars.len() == 1) {
                        (false, _) => (String::new(), v.clone()),
                        (true, true) => (String::new(), glabel.clone()),
                        (true, false) => (glabel.clone(), v.clone()),
                    };
                    stripes.push(stripe);
                    vals.push(values[vi][gi][si]);
                }
            }
            matrices.push((s.clone(), row_vector(s, stripes, vals)));
        }
    } else {
        for (vi, v) in vars.iter().enumerate() {
            let mut stripes = Vec::new();
            let mut vals = Vec::new();
            for (gi, (glabel, _)) in col_groups.iter().enumerate() {
                for (si, s) in stats.iter().enumerate() {
                    let stripe = match (has_by, stats.len() == 1) {
                        (false, _) => (String::new(), s.clone()),
                        (true, true) => (String::new(), glabel.clone()),
                        (true, false) => (glabel.clone(), s.clone()),
                    };
                    stripes.push(stripe);
                    vals.push(values[vi][gi][si]);
                }
            }
            matrices.push((v.clone(), row_vector(v, stripes, vals)));
        }
    }

    let e = session.e_returns_mut();
    e.clear();
    e.set_scalar("N", StataScalar::Float(n_sample as f64));
    e.set_macro("cmd", "estpost".to_string());
    e.set_macro("subcmd", "tabstat".to_string());
    if let Some(w) = &weight {
        e.set_macro("wtype", w.kind.stata_name().to_string());
        e.set_macro("wexp", w.stata_wexp());
    }
    e.set_macro("stats", stats.join(" "));
    e.set_macro("vars", vars.join(" "));
    if let Some(b) = &byvar {
        e.set_macro("byvar", b.clone());
    }
    for (name, m) in matrices {
        e.set_matrix(name, m);
    }
    session.set_active_estimation(None);
    // Without `esample`, `e(sample)` exists and is 0 everywhere.
    mask.iter_mut().for_each(|used| *used &= post_esample);
    session.set_e_sample(Some(mask))?;
    Ok(())
}

/// Evaluate `[fw|aw]` weight vector over `mask`, validating non-negativity and integer `fw`.
fn eval_estpost_weights(
    session: &StataSession,
    weight: Option<&crate::estimation::sample::WeightSpec>,
    mask: &mut [bool],
) -> Result<Vec<f64>, SessionError> {
    let n_obs = session.dataset().n_obs();
    let kind = weight.map(|w| w.kind);
    if matches!(kind, Some(WeightKind::Probability | WeightKind::Importance)) {
        return Err(SessionError::runtime(
            101,
            format!("{}s not allowed", kind.map_or("", |k| k.stata_name())),
        ));
    }
    match weight {
        Some(weight) => row_weights(session, kind, &parse_expr(&weight.expr)?, mask),
        None => Ok(vec![1.0; n_obs]),
    }
}

/// Leaves out the rows without a value in one of `columns` (`listwise`), or else in all of them.
fn unselect_empty_rows(columns: &[&ColumnData], listwise: bool, mask: &mut [bool]) {
    if listwise {
        columns.iter().for_each(|c| c.unselect_missing(mask));
        return;
    }
    let Some((first, others)) = columns.split_first() else {
        return;
    };
    let before = mask.to_vec();
    first.unselect_missing(mask);
    for column in others {
        if *mask == before {
            return;
        }
        let mut known = before.clone();
        column.unselect_missing(&mut known);
        mask.iter_mut().zip(known).for_each(|(on, k)| *on |= k);
    }
}

/// One group for all that has the same key, with its rows in the order of the data. Equal keys
/// follow each other.
fn join_equal_keys<K: PartialEq>(groups: &mut Vec<(K, Vec<usize>)>) {
    groups.dedup_by(|next, group| {
        let same = next.0 == group.0;
        if same {
            group.1.append(&mut next.1);
            group.1.sort_unstable();
        }
        same
    });
}

/// The two groups of `by_name`, `mask` leaves the rows of neither: whether each row is in the
/// second one. `r(420)` for another number of groups.
fn two_groups(
    ds: &StataDataset,
    by_name: &str,
    mask: &mut [bool],
) -> Result<Vec<bool>, SessionError> {
    let column = ds.variable_index(by_name).expect("the variable of by()");
    let data = ds.variables()[column].data();
    let rows: Vec<usize> = (0..mask.len()).filter(|&row| mask[row]).collect();
    let found = ds.group_rows_sorted(&[column], &rows);
    let is_group = |rows: &&[usize]| match rows.first().and_then(|&row| data.get(row)) {
        Some(StataValue::Numeric(value)) => value.finite().is_some(),
        Some(StataValue::Str(text)) => !text.is_empty(),
        _ => false,
    };
    let (groups, others): (Vec<&[usize]>, Vec<&[usize]>) = found.iter().partition(is_group);
    others.concat().iter().for_each(|&row| mask[row] = false);
    let [_, second] = groups[..] else {
        return Err(SessionError::runtime(
            420,
            format!("more or fewer than 2 groups found in {by_name}"),
        ));
    };
    let mut is_second = vec![false; mask.len()];
    second.iter().for_each(|&row| is_second[row] = true);
    Ok(is_second)
}

/// The weight of each row of `mask`. Rows whose weight is zero or missing leave it.
fn row_weights(
    session: &StataSession,
    kind: Option<WeightKind>,
    weight: &Expr,
    mask: &mut [bool],
) -> Result<Vec<f64>, SessionError> {
    // Mostly a variable.
    let column = match weight {
        Expr::Ident(name) => session.dataset().variable(name).map(StataVariable::data),
        _ => None,
    };
    let column = column.filter(|column| column.storage_type().is_numeric());
    let mut weights = vec![1.0; session.dataset().n_obs()];
    for (row, on) in mask.iter_mut().enumerate().filter(|(_, on)| **on) {
        let value = match column.and_then(|column| column.get_num(row)) {
            Some(value) => value,
            None => eval_expr(weight, session, Some(row))?.as_num()?,
        };
        match value {
            StataNum::Finite(w) if w < 0.0 => {
                return Err(SessionError::runtime(402, "negative weights encountered"));
            }
            StataNum::Finite(w) if kind == Some(WeightKind::Frequency) && w.fract() != 0.0 => {
                return Err(SessionError::runtime(
                    401,
                    "may not use noninteger frequency weights",
                ));
            }
            StataNum::Finite(w) if w > 0.0 => weights[row] = w,
            _ => *on = false,
        }
    }
    Ok(weights)
}

/// Execute `estpost summarize [varlist] [if] [in] [weight] [, detail listwise casewise quietly esample]`.
fn estpost_summarize(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut detail = false;
    let mut listwise = false;
    let mut post_esample = false;
    for opt in parse_options(opts_raw)? {
        let lower = full_name(&opt.name);
        match lower.as_str() {
            "d" | "de" | "det" | "deta" | "detai" | "detail" => detail = true,
            "listwise" | "casewise" => listwise = true,
            "q" | "qu" | "qui" | "quie" | "quiet" | "quietl" | "quietly" | "elabels"
            | "meanonly" => {}
            "esample" => post_esample = true,
            _ => {
                return Err(SessionError::not_implemented(format!(
                    "estpost summarize option {}()",
                    opt.name
                )));
            }
        }
    }
    let (body, weight) = extract_weight_clause(main_raw)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = if varlist_raw.trim().is_empty() {
        session
            .dataset()
            .variables()
            .iter()
            .filter(|v| v.storage_type().is_numeric())
            .map(|v| v.name.clone())
            .collect::<Vec<_>>()
    } else {
        // Black-box Stata 19.5 `estpost correlate`: repeated variable tokens (e.g.
        // `estpost correlate x1 x1` or `estpost correlate x1 x2 x1`) are preserved rather than
        // deduplicated so pair loops like `estpost correlate `v' `lower'` succeed on the diagonal.
        let normalized =
            crate::commands::join_range_spacing(&varlist_raw.trim().replace(['(', ')'], " "));
        let mut out = Vec::new();
        for tok in normalized.split_whitespace() {
            out.extend(resolve_varlist(session.dataset(), tok, false)?);
        }
        out
    };
    let kind = weight.as_ref().map(|w| w.kind);
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();
    // The rows of the sample, in a loop over groups a few of many.
    let mut rows: Vec<usize>;
    let mut weights = None;
    if weight.is_some() {
        let mut mask = sample.into_mask(n_obs);
        weights = Some(eval_estpost_weights(session, weight.as_ref(), &mut mask)?);
        rows = SelectedRows::Flags(&mask, 0).collect();
    } else {
        rows = sample.rows().collect();
    }
    let weight_of = |row: usize| weights.as_ref().map_or(1.0, |weights| weights[row]);
    let ds = session.dataset();

    let mut cols = Vec::with_capacity(vars.len());
    let mut raw_cols = Vec::with_capacity(vars.len());
    for name in &vars {
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        raw_cols.push(var.data());
        cols.push(if var.storage_type().is_numeric() {
            Some(var.data())
        } else {
            None
        });
    }

    if listwise {
        if cols.iter().any(Option::is_none) {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        rows.retain(|&row| {
            cols.iter()
                .flatten()
                .all(|col| matches!(col.get_num(row), Some(StataNum::Finite(_))))
        });
    } else if !raw_cols.is_empty() {
        rows.retain(|&row| {
            raw_cols.iter().any(|col| match col {
                ColumnData::Str(texts) => !texts.is_row_empty(row),
                ColumnData::StrL(texts) => !texts[row].as_bytes().is_empty(),
                numbers => matches!(numbers.get_num(row), Some(StataNum::Finite(_))),
            })
        });
    }

    // Black-box Stata 19.5: `estpost summarize [fw=w]` posts unweighted observation count in `e(N)`
    // while `e(count)` holds the frequency-weighted count.
    let n_sample = rows.len() as f64;

    let stat_specs: Vec<(&str, &str)> = if detail {
        vec![
            ("count", "count"),
            ("sum_w", "sum_w"),
            ("mean", "mean"),
            ("Var", "variance"),
            ("sd", "sd"),
            ("skewness", "skewness"),
            ("kurtosis", "kurtosis"),
            ("sum", "sum"),
            ("min", "min"),
            ("max", "max"),
            ("p1", "p1"),
            ("p5", "p5"),
            ("p10", "p10"),
            ("p25", "p25"),
            ("p50", "p50"),
            ("p75", "p75"),
            ("p90", "p90"),
            ("p95", "p95"),
            ("p99", "p99"),
        ]
    } else {
        vec![
            ("count", "count"),
            ("sum_w", "sum_w"),
            ("mean", "mean"),
            ("Var", "variance"),
            ("sd", "sd"),
            ("min", "min"),
            ("max", "max"),
            ("sum", "sum"),
        ]
    };

    let calc_names: Vec<&str> = stat_specs.iter().map(|spec| spec.1).collect();
    // The statistics of each variable. A text has none, but a count of 0.
    let per_var: Vec<Vec<Option<f64>>> = cols
        .iter()
        .map(|col| {
            let mut pairs = Vec::new();
            if let Some(col) = col {
                for &row in &rows {
                    if let Some(StataNum::Finite(x)) = col.get_num(row) {
                        pairs.push((x, weight_of(row)));
                    }
                }
            }
            tabstat_stats(&calc_names, &pairs, kind)
        })
        .collect();

    let stripes: Vec<(String, String)> = vars.iter().map(|v| (String::new(), v.clone())).collect();
    let mut matrices: Vec<(String, StataMatrix)> = Vec::with_capacity(stat_specs.len());
    for (at, &(mat_name, _)) in stat_specs.iter().enumerate() {
        let vals: Vec<Option<f64>> = per_var.iter().map(|stats| stats[at]).collect();
        matrices.push((
            mat_name.to_string(),
            row_vector("r1", stripes.clone(), vals),
        ));
    }

    let e = session.e_returns_mut();
    e.clear();
    e.set_scalar("N", StataScalar::Float(n_sample));
    e.set_macro("cmd", "estpost".to_string());
    e.set_macro("subcmd", "summarize".to_string());
    e.set_macro("vars", vars.join(" "));
    if let Some(w) = &weight {
        e.set_macro("wtype", w.kind.stata_name().to_string());
        e.set_macro("wexp", w.stata_wexp());
    }
    for (name, m) in matrices {
        e.set_matrix(name, m);
    }
    session.set_active_estimation(None);
    let mut sample_vec = vec![false; n_obs];
    if post_esample {
        rows.iter().for_each(|&row| sample_vec[row] = true);
    }
    session.set_e_sample(Some(sample_vec))?;
    Ok(())
}

/// Execute `estpost correlate varlist [if] [in] [weight] [, matrix listwise casewise quietly esample]`.
fn estpost_correlate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut full_matrix = false;
    let mut listwise = false;
    let mut post_esample = false;
    let mut bonferroni = false;
    let mut sidak = false;
    for opt in parse_options(opts_raw)? {
        let lower = full_name(&opt.name);
        match lower.as_str() {
            "m" | "ma" | "mat" | "matr" | "matri" | "matrix" => full_matrix = true,
            "listwise" | "casewise" => listwise = true,
            "bon" | "bonf" | "bonfe" | "bonfer" | "bonferr" | "bonferro" | "bonferron"
            | "bonferroni" => bonferroni = true,
            "sid" | "sida" | "sidak" => sidak = true,
            "q" | "qu" | "qui" | "quie" | "quiet" | "quietl" | "quietly" | "elabels" | "print"
            | "star" => {}
            "esample" => post_esample = true,
            _ => {
                return Err(SessionError::not_implemented(format!(
                    "estpost correlate option {}()",
                    opt.name
                )));
            }
        }
    }
    if bonferroni && sidak {
        return Err(SessionError::syntax(
            "bonferroni and sidak may not be combined",
        ));
    }
    let (body, weight) = extract_weight_clause(main_raw)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = if varlist_raw.trim().is_empty() {
        session
            .dataset()
            .variables()
            .iter()
            .filter(|v| v.storage_type().is_numeric())
            .map(|v| v.name.clone())
            .collect::<Vec<_>>()
    } else {
        // Black-box Stata 19.5 `estpost correlate`: repeated variable tokens (e.g.
        // `estpost correlate x1 x1` or `estpost correlate x1 x2 x1`) are preserved rather than
        // deduplicated so pair loops like `estpost correlate `v' `lower'` succeed on the diagonal.
        let normalized =
            crate::commands::join_range_spacing(&varlist_raw.trim().replace(['(', ')'], " "));
        let mut out = Vec::new();
        for tok in normalized.split_whitespace() {
            out.extend(resolve_varlist(session.dataset(), tok, false)?);
        }
        out
    };
    if vars.is_empty() || (!full_matrix && vars.len() < 2) {
        return Err(SessionError::runtime(
            102,
            "too few variables specified for estpost correlate",
        ));
    }
    let kind = weight.as_ref().map(|w| w.kind);
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = eval_estpost_weights(session, weight.as_ref(), &mut mask)?;
    let ds = session.dataset();
    let n_obs = ds.n_obs();

    let mut cols = Vec::with_capacity(vars.len());
    for name in &vars {
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {name} is string; numeric variable required"
            )));
        }
        cols.push(var.data());
    }

    unselect_empty_rows(&cols, listwise, &mut mask);
    let n_sample: f64 = mask.iter().take(n_obs).filter(|&&on| on).count() as f64;

    let mut pairs_idx: Vec<(usize, usize)> = Vec::new();
    let mut stripes: Vec<(String, String)> = Vec::new();
    if full_matrix {
        for i in 0..vars.len() {
            for j in i..vars.len() {
                pairs_idx.push((i, j));
                stripes.push((vars[i].clone(), vars[j].clone()));
            }
        }
    } else {
        for (j, var) in vars.iter().enumerate().skip(1) {
            pairs_idx.push((0, j));
            stripes.push((String::new(), var.clone()));
        }
    }

    let mut rho_vals = Vec::with_capacity(pairs_idx.len());
    let mut p_cells: Vec<MatrixCell> = Vec::with_capacity(pairs_idx.len());
    let mut cnt_vals = Vec::with_capacity(pairs_idx.len());

    // The weight goes to the first variable of a pair, in `sums_of_pairs` to the later column.
    let threads = session.processors();
    let reversed: Vec<&ColumnData> = cols.iter().rev().copied().collect();
    let numbers = numbers_of_columns(threads, &reversed, &mask);
    let weights = weight.as_ref().map(|_| weights.as_slice());
    let last = vars.len() - 1;
    let sums: Vec<Both> = if full_matrix {
        let all = sums_of_pairs(threads, &numbers, weights);
        let of_pair = |&(i, j): &(usize, usize)| all[place_of_pair(last - i, last - j)];
        pairs_idx.iter().map(of_pair).collect()
    } else {
        let partners: Vec<&[f64]> = numbers[..last].iter().rev().map(Vec::as_slice).collect();
        let first = vec![numbers[last].as_slice(); last];
        sums_side_by_side(threads, &first, &partners, weights)
    };
    let varies = |x: &[f64]| {
        let mut numbers = x.iter().filter(|x| !x.is_nan());
        let first = numbers.next();
        numbers.any(|x| Some(x) != first)
    };

    for (&(i, j), both) in pairs_idx.iter().zip(&sums) {
        let n_eff = match kind {
            Some(WeightKind::Frequency) => both.weight,
            _ => both.rows as f64,
        };
        cnt_vals.push(Some(n_eff));
        if both.rows < 2 {
            rho_vals.push(None);
            p_cells.push(MatrixCell::Missing(StataMissing::Dot));
            continue;
        }
        if i == j || vars[i] == vars[j] {
            let has_var = varies(&numbers[last - i]);
            rho_vals.push(has_var.then_some(1.0));
            p_cells.push(MatrixCell::Missing(if has_var {
                StataMissing::Z
            } else {
                StataMissing::Dot
            }));
            continue;
        }
        let (sxx, syy, sxy) = (both.xx, both.yy, both.xy);
        if sxx <= 0.0 || syy <= 0.0 {
            rho_vals.push(None);
            p_cells.push(MatrixCell::Missing(StataMissing::Dot));
            continue;
        }
        let r = (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0);
        rho_vals.push(Some(r));
        let m_pairs = vars.len() * vars.len().saturating_sub(1) / 2;
        let pv = if n_eff > 2.0 {
            let denom = (1.0 - r * r).max(0.0);
            let raw_p = if denom == 0.0 {
                0.0
            } else {
                let t_stat = r.abs() * ((n_eff - 2.0) / denom).sqrt();
                crate::estimation::result::two_sided_tail(t_stat, Some(n_eff - 2.0))
            };
            let adj_p = if bonferroni {
                (raw_p * m_pairs as f64).min(1.0)
            } else if sidak {
                (1.0 - (1.0 - raw_p).powi(m_pairs as i32)).min(1.0)
            } else {
                raw_p
            };
            MatrixCell::Finite(adj_p)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        };
        p_cells.push(pv);
    }

    let e = session.e_returns_mut();
    e.clear();
    e.set_scalar("N", StataScalar::Float(n_sample));
    e.set_macro("cmd", "estpost".to_string());
    e.set_macro("subcmd", "correlate".to_string());
    if !full_matrix {
        e.set_macro("depvar", vars[0].clone());
    }
    e.set_macro("vars", vars.join(" "));
    if let Some(w) = &weight {
        e.set_macro("wtype", w.kind.stata_name().to_string());
        e.set_macro("wexp", w.stata_wexp());
    }
    e.set_matrix("b", row_vector("y1", stripes.clone(), rho_vals.clone()));
    e.set_matrix("rho", row_vector("r1", stripes.clone(), rho_vals));
    e.set_matrix(
        "p",
        StataMatrix {
            rows: 1,
            cols: stripes.len(),
            row_stripes: vec![(String::new(), "r1".to_string())],
            col_stripes: stripes.clone(),
            values: p_cells,
            notes: Default::default(),
        },
    );
    e.set_matrix("count", row_vector("r1", stripes, cnt_vals));
    session.set_active_estimation(None);
    let sample_vec = if post_esample {
        mask
    } else {
        vec![false; n_obs]
    };
    session.set_e_sample(Some(sample_vec))?;
    Ok(())
}

/// Execute `estpost ttest varlist [if] [in], by(groupvar) [unequal welch listwise casewise quietly esample]`.
fn estpost_ttest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut byvar: Option<String> = None;
    let mut unequal = false;
    let mut welch = false;
    let mut listwise = false;
    let mut post_esample = false;
    for opt in parse_options(opts_raw)? {
        let lower = full_name(&opt.name);
        match lower.as_str() {
            "by" => {
                let a = opt.arg.as_deref().unwrap_or("").trim();
                if a.is_empty() {
                    return Err(SessionError::syntax("by() requires a group variable"));
                }
                byvar = Some(a.to_string());
            }
            "unequal" | "uneq" | "une" => unequal = true,
            "welch" => {
                unequal = true;
                welch = true;
            }
            "listwise" | "casewise" => listwise = true,
            "q" | "qu" | "qui" | "quie" | "quiet" | "quietl" | "quietly" | "elabels" => {}
            "esample" => post_esample = true,
            _ => {
                return Err(SessionError::not_implemented(format!(
                    "estpost ttest option {}()",
                    opt.name
                )));
            }
        }
    }
    let by_name = byvar.ok_or_else(|| SessionError::syntax("option by() required"))?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let n_obs = ds.n_obs();

    if ds.variable(&by_name).is_none() {
        let message = format!("variable {by_name} not found");
        return Err(SessionError::runtime(111, message));
    }
    let mut cols = Vec::with_capacity(vars.len());
    for name in &vars {
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {name} is string; numeric variable required"
            )));
        }
        cols.push(var.data());
    }

    let is_second = two_groups(ds, &by_name, &mut mask)?;
    unselect_empty_rows(&cols, listwise, &mut mask);

    let n_sample = mask.iter().filter(|&&m| m).count() as f64;
    let stripes: Vec<(String, String)> = vars.iter().map(|v| (String::new(), v.clone())).collect();
    let (mut vb, mut vcnt, mut vse, mut vt, mut vdf) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut vpl, mut vp, mut vpu) = (Vec::new(), Vec::new(), Vec::new());
    let (mut vn1, mut vm1, mut vn2, mut vm2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for col in &cols {
        let mut g1 = Vec::new();
        let mut g2 = Vec::new();
        for (x, &is_second) in col.values_or_nan(&mask).into_iter().zip(&is_second) {
            if !x.is_nan() {
                if is_second { &mut g2 } else { &mut g1 }.push(x);
            }
        }
        let n1 = g1.len() as f64;
        let n2 = g2.len() as f64;
        vn1.push(Some(n1));
        vn2.push(Some(n2));
        vcnt.push(Some(n1 + n2));
        if g1.is_empty() || g2.is_empty() {
            vm1.push(None);
            vm2.push(None);
            vb.push(None);
            vse.push(None);
            vt.push(None);
            vdf.push(None);
            vpl.push(None);
            vp.push(None);
            vpu.push(None);
            continue;
        }
        let m1 = g1.iter().sum::<f64>() / n1;
        let m2 = g2.iter().sum::<f64>() / n2;
        let diff = m1 - m2;
        vm1.push(Some(m1));
        vm2.push(Some(m2));
        vb.push(Some(diff));
        if n1 < 2.0 || n2 < 2.0 {
            vse.push(None);
            vt.push(None);
            vdf.push(None);
            vpl.push(None);
            vp.push(None);
            vpu.push(None);
            continue;
        }
        let s1 = g1.iter().map(|x| (x - m1).powi(2)).sum::<f64>() / (n1 - 1.0);
        let s2 = g2.iter().map(|x| (x - m2).powi(2)).sum::<f64>() / (n2 - 1.0);
        let (se, df) = if unequal {
            let v1 = s1 / n1;
            let v2 = s2 / n2;
            let se = (v1 + v2).sqrt();
            let df = if welch {
                let num = (v1 + v2).powi(2);
                let den = v1 * v1 / (n1 + 1.0) + v2 * v2 / (n2 + 1.0);
                if den > 0.0 { num / den - 2.0 } else { 0.0 }
            } else {
                let num = (v1 + v2).powi(2);
                let den = v1 * v1 / (n1 - 1.0) + v2 * v2 / (n2 - 1.0);
                if den > 0.0 { num / den } else { 0.0 }
            };
            (se, df)
        } else {
            let df = n1 + n2 - 2.0;
            let sp2 = ((n1 - 1.0) * s1 + (n2 - 1.0) * s2) / df;
            let se = (sp2 * (1.0 / n1 + 1.0 / n2)).sqrt();
            (se, df)
        };
        vse.push(Some(se));
        vdf.push(Some(df));
        if se > 0.0 && df > 0.0 {
            let t = diff / se;
            let p_two = crate::estimation::result::two_sided_tail(t, Some(df));
            let p_u = if t >= 0.0 {
                0.5 * p_two
            } else {
                1.0 - 0.5 * p_two
            };
            let p_l = 1.0 - p_u;
            vt.push(Some(t));
            vpl.push(Some(p_l));
            vp.push(Some(p_two));
            vpu.push(Some(p_u));
        } else {
            vt.push(None);
            vpl.push(None);
            vp.push(None);
            vpu.push(None);
        }
    }

    let e = session.e_returns_mut();
    e.clear();
    e.set_scalar("N", StataScalar::Float(n_sample));
    e.set_macro("cmd", "estpost".to_string());
    e.set_macro("subcmd", "ttest".to_string());
    e.set_macro("byvar", by_name);
    e.set_macro("vars", vars.join(" "));
    for (name, vals) in [
        ("b", vb),
        ("count", vcnt),
        ("se", vse),
        ("t", vt),
        ("df_t", vdf),
        ("p_l", vpl),
        ("p", vp),
        ("p_u", vpu),
        ("N_1", vn1),
        ("mu_1", vm1),
        ("N_2", vn2),
        ("mu_2", vm2),
    ] {
        let row_name = if name == "b" { "y1" } else { "r1" };
        e.set_matrix(name, row_vector(row_name, stripes.clone(), vals));
    }
    session.set_active_estimation(None);
    let sample_vec = if post_esample {
        mask
    } else {
        vec![false; n_obs]
    };
    session.set_e_sample(Some(sample_vec))?;
    Ok(())
}

/// `estpost prtest varlist [if] [in], by(groupvar) [listwise casewise esample quietly elabels]`:
/// two-sample proportion tests across a 2-level group variable.
fn estpost_prtest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut byvar: Option<String> = None;
    let mut listwise = false;
    let mut post_esample = false;
    for opt in parse_options(opts_raw)? {
        match full_name(&opt.name).as_str() {
            "by" => {
                let a = opt.arg.as_deref().unwrap_or("").trim();
                if a.is_empty() {
                    return Err(SessionError::syntax("by() requires a group variable"));
                }
                byvar = Some(a.to_string());
            }
            "listwise" | "casewise" => listwise = true,
            "q" | "qu" | "qui" | "quie" | "quiet" | "quietl" | "quietly" | "elabels" => {}
            "esample" => post_esample = true,
            _ => {
                return Err(SessionError::not_implemented(format!(
                    "estpost prtest option {}()",
                    opt.name
                )));
            }
        }
    }
    let by_name = byvar.ok_or_else(|| SessionError::syntax("option by() required"))?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let n_obs = ds.n_obs();

    if ds.variable(&by_name).is_none() {
        let message = format!("variable {by_name} not found");
        return Err(SessionError::runtime(111, message));
    }
    let mut cols = Vec::with_capacity(vars.len());
    for name in &vars {
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {name} is string; numeric variable required"
            )));
        }
        cols.push(var.data());
    }

    let refused = |rc, what: String| Err(SessionError::runtime(rc, what));
    let no_rows = |mask: &[bool]| !mask.contains(&true);
    if no_rows(&mask) {
        return refused(2000, "no observations".to_string());
    }
    let Ok(is_second) = two_groups(ds, &by_name, &mut mask) else {
        return refused(
            450,
            format!("more or fewer than 2 groups found in {by_name}"),
        );
    };
    unselect_empty_rows(&cols, listwise, &mut mask);
    if no_rows(&mask) {
        return refused(2000, "no observations".to_string());
    }

    let n_sample = mask.iter().filter(|&&m| m).count() as f64;
    let stripes: Vec<(String, String)> = vars.iter().map(|v| (String::new(), v.clone())).collect();
    let (mut vb, mut vcnt, mut vse, mut vse0, mut vz) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut vpl, mut vp, mut vpu) = (Vec::new(), Vec::new(), Vec::new());
    let (mut vn1, mut vp1, mut vn2, mut vp2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for (vi, col) in cols.iter().enumerate() {
        let mut g1 = Vec::new();
        let mut g2 = Vec::new();
        for (x, &is_second) in col.values_or_nan(&mask).into_iter().zip(&is_second) {
            if x.is_nan() {
                continue;
            }
            if x != 0.0 && x != 1.0 {
                return Err(SessionError::runtime(
                    450,
                    format!("{} is not a 0/1 variable", vars[vi]),
                ));
            }
            if is_second { &mut g2 } else { &mut g1 }.push(x);
        }
        let n1 = g1.len() as f64;
        let n2 = g2.len() as f64;
        vn1.push(Some(n1));
        vn2.push(Some(n2));
        vcnt.push(Some(n1 + n2));
        // `prtest` has no result for such a variable, and `estpost` stops as `prtest` does.
        let ones = g1.iter().chain(&g2).filter(|&&x| x == 1.0).count() as f64;
        let name = &vars[vi];
        if ones == 0.0 || ones == n1 + n2 {
            return refused(450, format!("{name} does not take both values 0 and 1"));
        }
        if g1.is_empty() || g2.is_empty() {
            return refused(450, format!("{name} has values in one group only"));
        }
        crate::commands::nonparam::refuse_single_row(n1)?;
        let p1 = g1.iter().sum::<f64>() / n1;
        let p2 = g2.iter().sum::<f64>() / n2;
        let diff = p1 - p2;
        vp1.push(Some(p1));
        vp2.push(Some(p2));
        vb.push(Some(diff));
        let se = (p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2).sqrt();
        vse.push(Some(se));
        let p_pool = (n1 * p1 + n2 * p2) / (n1 + n2);
        let se_pool = (p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)).sqrt();
        if se_pool > 0.0 {
            let z = diff / se_pool;
            let p_two = crate::estimation::result::two_sided_tail(z, None);
            let p_u = if z >= 0.0 {
                0.5 * p_two
            } else {
                1.0 - 0.5 * p_two
            };
            let p_l = 1.0 - p_u;
            vse0.push((diff.abs() > 0.0).then_some(se_pool));
            vz.push(Some(z));
            vpl.push(Some(p_l));
            vp.push(Some(p_two));
            vpu.push(Some(p_u));
        } else {
            vse0.push(None);
            vz.push(None);
            vpl.push(None);
            vp.push(None);
            vpu.push(None);
        }
    }

    let e = session.e_returns_mut();
    e.clear();
    e.set_scalar("N", StataScalar::Float(n_sample));
    e.set_scalar("k", StataScalar::Float(vars.len() as f64));
    e.set_macro("cmd", "estpost".to_string());
    e.set_macro("subcmd", "prtest".to_string());
    e.set_macro("byvar", by_name);
    e.set_macro("properties", "b".to_string());
    for (name, vals) in [
        ("b", vb),
        ("count", vcnt),
        ("se", vse),
        ("se0", vse0),
        ("z", vz),
        ("p_l", vpl),
        ("p", vp),
        ("p_u", vpu),
        ("N_1", vn1),
        ("P_1", vp1),
        ("N_2", vn2),
        ("P_2", vp2),
    ] {
        let row_name = if name == "b" { "y1" } else { "r1" };
        e.set_matrix(name, row_vector(row_name, stripes.clone(), vals));
    }
    session.set_active_estimation(None);
    let sample_vec = if post_esample {
        mask
    } else {
        vec![false; n_obs]
    };
    session.set_e_sample(Some(sample_vec))?;
    Ok(())
}

/// Level key for `estpost tabulate`, with canonical Stata sort order.
#[derive(Debug, Clone, PartialEq)]
enum TabLevel {
    Num(f64),
    Missing(StataMissing),
    Str(String),
}

impl TabLevel {
    fn cmp_stata(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => a.total_cmp(b),
            (Self::Num(_), Self::Missing(_)) => std::cmp::Ordering::Less,
            (Self::Missing(_), Self::Num(_)) => std::cmp::Ordering::Greater,
            (Self::Missing(a), Self::Missing(b)) => a.cmp(b),
            (Self::Str(a), Self::Str(b)) => a.as_bytes().cmp(b.as_bytes()),
            (Self::Num(_), Self::Str(_)) | (Self::Missing(_), Self::Str(_)) => {
                std::cmp::Ordering::Less
            }
            (Self::Str(_), Self::Num(_)) | (Self::Str(_), Self::Missing(_)) => {
                std::cmp::Ordering::Greater
            }
        }
    }

    fn display_text(&self, session: &StataSession, var_name: &str, nolabel: bool) -> String {
        match self {
            Self::Str(s) => s.clone(),
            Self::Missing(m) => m.as_str().to_string(),
            Self::Num(v) => {
                if !nolabel {
                    let ds = session.dataset();
                    if let Some(var) = ds.variable(var_name)
                        && let Some(vl) = var.value_label_name.as_deref()
                        && let Some(map) = ds.value_labels().get(vl)
                        && v.fract() == 0.0
                        && let Ok(k) = i32::try_from(*v as i64)
                        && let Some(text) = map.get(&k)
                    {
                        return text.clone();
                    }
                }
                StataScalar::Float(*v).to_macro_string()
            }
        }
    }

    fn fallback_code(&self, idx_1based: usize) -> String {
        match self {
            Self::Num(v) => StataScalar::Float(*v).to_macro_string(),
            Self::Missing(m) => format!("_missing_{}", m.as_str().trim_start_matches('.')),
            Self::Str(_) => idx_1based.to_string(),
        }
    }
}

fn is_valid_tab_stripe(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 32
        && !text.contains('.')
        && !text.contains(':')
        && !text.contains('"')
        && !text.contains('\'')
        && !text.contains('`')
}

/// Resolve matrix stripe names, optional `e(labels)` macro (`code `"label"' ...`), and optional
/// `e(eqlabels)` macro (` `"label"' ...`, without numeric codes) for `estpost tab`.
fn resolve_tab_stripes(
    session: &StataSession,
    var_name: &str,
    levels: &[TabLevel],
    nolabel: bool,
    force_elabels: bool,
) -> (Vec<String>, Option<String>, Option<String>) {
    let is_str = session
        .dataset()
        .variable(var_name)
        .is_some_and(|v| !v.storage_type().is_numeric());
    let displays: Vec<String> = levels
        .iter()
        .map(|lv| lv.display_text(session, var_name, nolabel))
        .collect();
    let all_valid = !(force_elabels || (is_str && nolabel))
        && displays.iter().all(|d| is_valid_tab_stripe(d))
        && {
            let mut seen = std::collections::HashSet::new();
            displays.iter().all(|d| seen.insert(d.as_str()))
        };
    if all_valid {
        return (displays, None, None);
    }
    let codes: Vec<String> = levels
        .iter()
        .enumerate()
        .map(|(i, lv)| lv.fallback_code(i + 1))
        .collect();
    let any_diff = codes.iter().zip(&displays).any(|(c, d)| c != d);
    if any_diff || force_elabels {
        let mut label_parts = Vec::with_capacity(levels.len());
        let mut eq_parts = Vec::with_capacity(levels.len());
        for (c, lv) in codes.iter().zip(levels) {
            let lbl = lv.display_text(session, var_name, false);
            label_parts.push(format!("{c} `\"{lbl}\"'"));
            eq_parts.push(format!("`\"{lbl}\"'"));
        }
        (codes, Some(label_parts.join(" ")), Some(eq_parts.join(" ")))
    } else {
        (codes, None, None)
    }
}

fn ln_gamma_tab(z: f64) -> f64 {
    // Lanczos approximation (g = 7, n = 9) accurate to ~1e-15 for z > 0.
    const P: [f64; 9] = [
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
    let mut x = P[0];
    for (i, &coeff) in P.iter().enumerate().skip(1) {
        x += coeff / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn ln_comb_tab(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    ln_gamma_tab((n + 1) as f64) - ln_gamma_tab((k + 1) as f64) - ln_gamma_tab((n - k + 1) as f64)
}

/// Exact two-sided and one-sided Fisher's exact test for a 2x2 integer contingency table.
fn fisher_exact_2x2(a: u64, b: u64, c: u64, d: u64) -> (f64, f64) {
    let r0 = a + b;
    let r1 = c + d;
    let c0 = a + c;
    let n = r0 + r1;
    if n == 0 {
        return (1.0, 1.0);
    }
    let lo = c0.saturating_sub(r1);
    let hi = r0.min(c0);
    let denom = ln_comb_tab(n, c0);
    let prob = |k: u64| -> f64 { (ln_comb_tab(r0, k) + ln_comb_tab(r1, c0 - k) - denom).exp() };
    let p_obs = prob(a);
    let threshold = p_obs * (1.0 + 1e-12);
    let mut p_two = 0.0;
    let mut p_one = 0.0;
    let right_tail = (a as u128) * (d as u128) >= (b as u128) * (c as u128);
    for k in lo..=hi {
        let pk = prob(k);
        if pk <= threshold {
            p_two += pk;
        }
        if (right_tail && k >= a) || (!right_tail && k <= a) {
            p_one += pk;
        }
    }
    (p_two.min(1.0), p_one.min(1.0))
}

fn read_tab_level(col: &ColumnData, row: usize) -> Option<TabLevel> {
    match col.get(row)? {
        StataValue::Numeric(StataNum::Finite(v)) => Some(TabLevel::Num(v)),
        StataValue::Numeric(StataNum::Missing(m)) => Some(TabLevel::Missing(m)),
        StataValue::Str(s) => Some(TabLevel::Str(s)),
        StataValue::StrBytes(b) => Some(TabLevel::Str(
            crate::byte_text::bytes_to_text(&b).into_owned(),
        )),
        StataValue::StrL(l) => Some(TabLevel::Str(
            crate::byte_text::bytes_to_text(l.as_bytes()).into_owned(),
        )),
    }
}

/// The levels of the variable `name` in `rows`, in Stata's order, each with its rows.
fn levels_with_rows(ds: &StataDataset, name: &str, rows: &[usize]) -> Vec<(TabLevel, Vec<usize>)> {
    let column = ds.variable_index(name).expect("a variable of the table");
    let data = ds.variables()[column].data();
    let found = ds.group_rows_sorted(&[column], rows);
    let level = |rows: &[usize]| Some((read_tab_level(data, *rows.first()?)?, rows.to_vec()));
    let mut levels: Vec<(TabLevel, Vec<usize>)> = found.iter().filter_map(level).collect();
    levels.sort_by(|a, b| a.0.cmp_stata(&b.0));
    join_equal_keys(&mut levels);
    levels
}

/// The levels of [`levels_with_rows`], and which of them each row of the data has.
fn levels_of_rows(ds: &StataDataset, name: &str, rows: &[usize]) -> (Vec<TabLevel>, Vec<usize>) {
    let mut level_of_row = vec![0; ds.n_obs()];
    let number = |(at, (level, rows)): (usize, (TabLevel, Vec<usize>))| {
        rows.iter().for_each(|&row| level_of_row[row] = at);
        level
    };
    let levels = levels_with_rows(ds, name, rows);
    let levels = levels.into_iter().enumerate().map(number).collect();
    (levels, level_of_row)
}

/// Execute `estpost tabulate var1 [var2] [if] [in] [weight] [, nototal missing nolabel esample quietly elabels chi2 exact lrchi2 gamma taub v]`.
fn estpost_tabulate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut nototal = false;
    let mut include_missing = false;
    let mut nolabel = false;
    let mut post_esample = false;
    let mut elabels = false;
    let mut sort_freq = false;
    let mut want_chi2 = false;
    let mut want_exact = false;
    let mut want_lrchi2 = false;
    let mut want_gamma = false;
    let mut want_taub = false;
    let mut want_v = false;
    let mut first_twoway_opt: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let lower = full_name(&opt.name);
        match lower.as_str() {
            "nototal" | "nototals" => nototal = true,
            "m" | "mi" | "mis" | "miss" | "missi" | "missin" | "missing" => {
                include_missing = true;
            }
            "nol" | "nola" | "nolab" | "nolabe" | "nolabel" => nolabel = true,
            "esample" => post_esample = true,
            "elabels" => elabels = true,
            "sort" => sort_freq = true,
            "chi2" => {
                want_chi2 = true;
                first_twoway_opt.get_or_insert_with(|| opt.name.clone());
            }
            "exact" => {
                want_exact = true;
                first_twoway_opt.get_or_insert_with(|| opt.name.clone());
            }
            "lrchi2" => {
                want_lrchi2 = true;
                first_twoway_opt.get_or_insert_with(|| opt.name.clone());
            }
            "gamma" => {
                want_gamma = true;
                first_twoway_opt.get_or_insert_with(|| opt.name.clone());
            }
            "taub" => {
                want_taub = true;
                first_twoway_opt.get_or_insert_with(|| opt.name.clone());
            }
            "v" => {
                want_v = true;
                first_twoway_opt.get_or_insert_with(|| opt.name.clone());
            }
            "q" | "qu" | "qui" | "quie" | "quiet" | "quietl" | "quietly" | "listwise"
            | "casewise" => {}
            _ => {
                return Err(SessionError::not_implemented(format!(
                    "estpost tabulate option {}()",
                    opt.name
                )));
            }
        }
    }
    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if vars.len() > 2 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    if vars.len() == 1
        && let Some(opt_name) = first_twoway_opt
    {
        return Err(SessionError::option_not_allowed(&opt_name));
    }

    let kind = weight.as_ref().map(|w| w.kind);
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();
    let weights = match &weight {
        Some(_) if kind == Some(WeightKind::Probability) => {
            return Err(SessionError::runtime(101, "pweights not allowed"));
        }
        Some(weight) => row_weights(session, kind, &parse_expr(&weight.expr)?, &mut mask)?,
        None => vec![1.0; n_obs],
    };

    if vars.len() == 1 {
        let var_name = &vars[0];
        let col = session
            .dataset()
            .variable(var_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?
            .data();
        if !include_missing {
            col.unselect_missing(&mut mask);
        }
        let rows: Vec<usize> = (0..n_obs).filter(|&row| mask[row]).collect();
        if rows.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        let n_unweighted = rows.len() as f64;
        let raw_wsum: f64 = rows.iter().map(|&row| weights[row]).sum();
        let w_scale = if kind == Some(WeightKind::Analytic) {
            n_unweighted / raw_wsum
        } else {
            1.0
        };
        let sum_of = |rows: &[usize]| -> f64 { rows.iter().map(|&r| weights[r] * w_scale).sum() };
        let total_n = sum_of(&rows);

        let levels = levels_with_rows(session.dataset(), var_name, &rows);
        let mut levels: Vec<(TabLevel, f64)> = (levels.into_iter())
            .map(|(level, rows)| (level, sum_of(&rows)))
            .collect();
        if sort_freq {
            levels.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        let (sorted_levels, sorted_counts): (Vec<TabLevel>, Vec<f64>) = levels.into_iter().unzip();
        let r_count = sorted_levels.len();

        let (mut names, labels_macro, _) =
            resolve_tab_stripes(session, var_name, &sorted_levels, nolabel, elabels);
        let mut b_vals: Vec<MatrixCell> = Vec::with_capacity(r_count + 1);
        let mut pct_vals: Vec<MatrixCell> = Vec::with_capacity(r_count + 1);
        let mut cumpct_vals: Vec<MatrixCell> = Vec::with_capacity(r_count + 1);
        let mut cum = 0.0;
        for &cnt in &sorted_counts {
            let pct = 100.0 * cnt / total_n;
            cum += pct;
            b_vals.push(MatrixCell::Finite(cnt));
            pct_vals.push(MatrixCell::Finite(pct));
            cumpct_vals.push(MatrixCell::Finite(cum));
        }
        if !nototal {
            names.push("Total".to_string());
            b_vals.push(MatrixCell::Finite(total_n));
            pct_vals.push(MatrixCell::Finite(100.0));
            cumpct_vals.push(MatrixCell::Missing(StataMissing::Z));
        }
        let stripes: Vec<(String, String)> =
            names.into_iter().map(|n| (String::new(), n)).collect();
        let make_mat = |row_name: &str, vals: Vec<MatrixCell>| StataMatrix {
            rows: 1,
            cols: stripes.len(),
            row_stripes: vec![(String::new(), row_name.to_string())],
            col_stripes: stripes.clone(),
            values: vals,
            notes: Default::default(),
        };

        let e = session.e_returns_mut();
        e.clear();
        e.set_scalar("N", StataScalar::Float(total_n));
        e.set_scalar("r", StataScalar::Float(r_count as f64));
        e.set_macro("cmd", "estpost".to_string());
        e.set_macro("subcmd", "tabulate".to_string());
        e.set_macro("depvar", var_name.clone());
        e.set_macro("properties", "b".to_string());
        if let Some(lm) = labels_macro {
            e.set_macro("labels", lm);
        }
        if let Some(w) = &weight {
            e.set_macro("wtype", w.kind.stata_name().to_string());
            e.set_macro("wexp", w.stata_wexp());
        }
        e.set_matrix("b", make_mat("y1", b_vals));
        e.set_matrix("pct", make_mat("c1", pct_vals));
        e.set_matrix("cumpct", make_mat("r1", cumpct_vals));
    } else {
        let row_var = &vars[0];
        let col_var = &vars[1];
        let rcol = session
            .dataset()
            .variable(row_var)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {row_var} not found")))?
            .data();
        let ccol = session
            .dataset()
            .variable(col_var)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {col_var} not found")))?
            .data();
        if !include_missing {
            rcol.unselect_missing(&mut mask);
            ccol.unselect_missing(&mut mask);
        }
        let rows: Vec<usize> = (0..n_obs).filter(|&row| mask[row]).collect();
        if rows.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        if first_twoway_opt.is_some()
            && let Some(error) = kind.and_then(crate::commands::vars_egen::weight_without_tests)
        {
            return Err(error);
        }
        let n_unweighted = rows.len() as f64;
        let raw_wsum: f64 = rows.iter().map(|&row| weights[row]).sum();
        let w_scale = if kind == Some(WeightKind::Analytic) {
            n_unweighted / raw_wsum
        } else {
            1.0
        };
        let total_n: f64 = rows.iter().map(|&row| weights[row] * w_scale).sum();

        let (row_levels, row_level) = levels_of_rows(session.dataset(), row_var, &rows);
        let (col_levels, col_level) = levels_of_rows(session.dataset(), col_var, &rows);
        let r_count = row_levels.len();
        let c_count = col_levels.len();

        let mut grid = vec![vec![0.0; c_count]; r_count];
        let mut row_totals = vec![0.0; r_count];
        let mut col_totals = vec![0.0; c_count];
        for &row in &rows {
            let (ri, ci) = (row_level[row], col_level[row]);
            let ww = weights[row] * w_scale;
            grid[ri][ci] += ww;
            row_totals[ri] += ww;
            col_totals[ci] += ww;
        }

        // Compute requested two-way association / independence tests before mutating `e()`.
        let mut test_scalars: Vec<(&'static str, f64)> = Vec::new();
        if want_exact {
            if r_count > 2 || c_count > 2 {
                return Err(SessionError::not_implemented(
                    "estpost tabulate, exact on tables larger than 2x2",
                ));
            }
            if r_count == 2 && c_count == 2 {
                let (p_ex, p1_ex) = fisher_exact_2x2(
                    grid[0][0].round() as u64,
                    grid[0][1].round() as u64,
                    grid[1][0].round() as u64,
                    grid[1][1].round() as u64,
                );
                test_scalars.push(("p_exact", p_ex));
                test_scalars.push(("p1_exact", p1_ex));
            } else {
                test_scalars.push(("p_exact", 1.0));
            }
        }
        if r_count >= 2 && c_count >= 2 && total_n > 0.0 {
            let df = ((r_count - 1) * (c_count - 1)) as f64;
            let mut chi2 = 0.0;
            if want_chi2 || want_v {
                for ri in 0..r_count {
                    for ci in 0..c_count {
                        let exp = row_totals[ri] * col_totals[ci] / total_n;
                        if exp > 0.0 {
                            let diff = grid[ri][ci] - exp;
                            chi2 += (diff * diff) / exp;
                        }
                    }
                }
            }
            if want_chi2 {
                test_scalars.push(("chi2", chi2));
                test_scalars.push(("p", crate::estimation::ml_common::chi2_tail(df, chi2)));
            }
            if want_lrchi2 {
                let mut lr = 0.0;
                for ri in 0..r_count {
                    for ci in 0..c_count {
                        let obs_ij = grid[ri][ci];
                        if obs_ij > 0.0 {
                            let exp = row_totals[ri] * col_totals[ci] / total_n;
                            if exp > 0.0 {
                                lr += 2.0 * obs_ij * (obs_ij / exp).ln();
                            }
                        }
                    }
                }
                test_scalars.push(("chi2_lr", lr));
                test_scalars.push(("p_lr", crate::estimation::ml_common::chi2_tail(df, lr)));
            }
            if want_v {
                let cramers_v = if r_count == 2 && c_count == 2 {
                    let denom =
                        (row_totals[0] * row_totals[1] * col_totals[0] * col_totals[1]).sqrt();
                    if denom > 0.0 {
                        (grid[0][0] * grid[1][1] - grid[0][1] * grid[1][0]) / denom
                    } else {
                        0.0
                    }
                } else {
                    let m = (r_count.min(c_count) - 1) as f64;
                    (chi2 / (total_n * m)).sqrt()
                };
                test_scalars.push(("CramersV", cramers_v));
            }
            if want_gamma || want_taub {
                let sums = crate::commands::vars_egen::concordance_sums(&grid);
                let (concordant, discordant): (Vec<f64>, Vec<f64>) = sums.into_iter().unzip();
                let mut p_conc = 0.0;
                let mut q_disc = 0.0;
                for (slot, count) in grid.iter().flatten().enumerate() {
                    p_conc += count * concordant[slot];
                    q_disc += count * discordant[slot];
                }
                if want_gamma && (p_conc + q_disc) > 0.0 {
                    let pq = p_conc + q_disc;
                    let gamma = (p_conc - q_disc) / pq;
                    let mut sum_sq = 0.0;
                    for (slot, count) in grid.iter().flatten().enumerate() {
                        let term = q_disc * concordant[slot] - p_conc * discordant[slot];
                        sum_sq += count * term * term;
                    }
                    let ase_gam = (4.0 / (pq * pq)) * sum_sq.sqrt();
                    test_scalars.push(("gamma", gamma));
                    test_scalars.push(("ase_gam", ase_gam));
                }
                if want_taub {
                    let dr = total_n * total_n - row_totals.iter().map(|r| r * r).sum::<f64>();
                    let dc = total_n * total_n - col_totals.iter().map(|c| c * c).sum::<f64>();
                    let w = (dr * dc).sqrt();
                    if w > 0.0 {
                        let taub = (p_conc - q_disc) / w;
                        let mut phi = vec![vec![0.0; c_count]; r_count];
                        let mut phi_sum = 0.0;
                        for i in 0..r_count {
                            for j in 0..c_count {
                                let slot = i * c_count + j;
                                let p_ij = 2.0 * w * (concordant[slot] - discordant[slot])
                                    + taub * (row_totals[i] * dc + col_totals[j] * dr);
                                phi[i][j] = p_ij;
                                phi_sum += grid[i][j] * p_ij;
                            }
                        }
                        let phi_bar = phi_sum / total_n;
                        let mut var_num = 0.0;
                        for i in 0..r_count {
                            for j in 0..c_count {
                                let d = phi[i][j] - phi_bar;
                                var_num += grid[i][j] * d * d;
                            }
                        }
                        let ase_taub = var_num.sqrt() / (w * w);
                        test_scalars.push(("taub", taub));
                        test_scalars.push(("ase_taub", ase_taub));
                    }
                }
            }
        }

        let (row_names, row_labels_macro, _) =
            resolve_tab_stripes(session, row_var, &row_levels, nolabel, elabels);
        let (col_names, _, col_eqlabels_macro) =
            resolve_tab_stripes(session, col_var, &col_levels, nolabel, elabels);

        let r_span = r_count + usize::from(!nototal);
        let c_span = c_count + usize::from(!nototal);
        let mut stripes: Vec<(String, String)> = Vec::with_capacity(r_span * c_span);
        let mut b_vals: Vec<MatrixCell> = Vec::with_capacity(r_span * c_span);
        let mut pct_vals: Vec<MatrixCell> = Vec::with_capacity(r_span * c_span);
        let mut colpct_vals: Vec<MatrixCell> = Vec::with_capacity(r_span * c_span);
        let mut rowpct_vals: Vec<MatrixCell> = Vec::with_capacity(r_span * c_span);

        for ci in 0..c_span {
            let is_col_tot = ci == c_count;
            let eq = if is_col_tot {
                "Total".to_string()
            } else {
                col_names[ci].clone()
            };
            let c_tot = if is_col_tot { total_n } else { col_totals[ci] };
            for ri in 0..r_span {
                let is_row_tot = ri == r_count;
                let rn = if is_row_tot {
                    "Total".to_string()
                } else {
                    row_names[ri].clone()
                };
                let r_tot = if is_row_tot { total_n } else { row_totals[ri] };
                let cell = match (is_row_tot, is_col_tot) {
                    (false, false) => grid[ri][ci],
                    (true, false) => col_totals[ci],
                    (false, true) => row_totals[ri],
                    (true, true) => total_n,
                };
                stripes.push((eq.clone(), rn));
                b_vals.push(MatrixCell::Finite(cell));
                pct_vals.push(if total_n > 0.0 {
                    MatrixCell::Finite(100.0 * cell / total_n)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                });
                colpct_vals.push(if c_tot > 0.0 {
                    MatrixCell::Finite(100.0 * cell / c_tot)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                });
                rowpct_vals.push(if r_tot > 0.0 {
                    MatrixCell::Finite(100.0 * cell / r_tot)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                });
            }
        }
        let make_mat = |row_name: &str, vals: Vec<MatrixCell>| StataMatrix {
            rows: 1,
            cols: stripes.len(),
            row_stripes: vec![(String::new(), row_name.to_string())],
            col_stripes: stripes.clone(),
            values: vals,
            notes: Default::default(),
        };

        let e = session.e_returns_mut();
        e.clear();
        e.set_scalar("N", StataScalar::Float(total_n));
        e.set_scalar("r", StataScalar::Float(r_count as f64));
        e.set_scalar("c", StataScalar::Float(c_count as f64));
        for (name, val) in test_scalars {
            e.set_scalar(name, StataScalar::Float(val));
        }
        e.set_macro("cmd", "estpost".to_string());
        e.set_macro("subcmd", "tabulate".to_string());
        e.set_macro("rowvar", row_var.clone());
        e.set_macro("colvar", col_var.clone());
        e.set_macro("properties", "b".to_string());
        if let Some(lm) = row_labels_macro {
            e.set_macro("labels", lm);
        }
        if let Some(clm) = col_eqlabels_macro {
            e.set_macro("eqlabels", clm);
        }
        if let Some(w) = &weight {
            e.set_macro("wtype", w.kind.stata_name().to_string());
            e.set_macro("wexp", w.stata_wexp());
        }
        e.set_matrix("b", make_mat("y1", b_vals));
        e.set_matrix("pct", make_mat("c1", pct_vals));
        e.set_matrix("colpct", make_mat("c1", colpct_vals));
        e.set_matrix("rowpct", make_mat("c1", rowpct_vals));
    }

    session.set_active_estimation(None);
    let sample_vec = if post_esample {
        mask
    } else {
        vec![false; n_obs]
    };
    session.set_e_sample(Some(sample_vec))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Black-box Stata 19: `estpost` leaves `r()` empty and posts an all-zero `e(sample)`.
    #[test]
    fn estpost_tabstat_clears_r_and_posts_an_empty_sample() {
        let mut session = StataSession::new(".");
        session
            .run_script(
                "set obs 12\ngen double x = _n\ngen int g = mod(_n, 3)\nsummarize x\nquietly estpost tabstat x, by(g) stat(count)\n",
            )
            .unwrap();
        assert!(session.r_returns().scalars.is_empty());
        let sample = session.e_sample().expect("e(sample) is posted");
        assert_eq!(sample.len(), 12);
        assert!(sample.iter().all(|s| !s));
    }

    /// One statistic on its own, by its formula.
    fn alone(name: &str, vals: &[(f64, f64)], kind: Option<WeightKind>) -> Option<f64> {
        let w_sum: f64 = vals.iter().map(|(_, w)| w).sum();
        let sum: f64 = vals.iter().map(|(x, w)| x * w).sum();
        let n = vals.len() as f64;
        let frequency = kind == Some(WeightKind::Frequency);
        let (count, scale) = if frequency {
            (w_sum, 1.0)
        } else {
            (n, n / w_sum)
        };
        let mean = sum / w_sum;
        let moment = |k: i32| {
            let term = |(x, w): &(f64, f64)| w * scale * (x - mean).powi(k);
            vals.iter().map(term).sum::<f64>()
        };
        let variance = || (count > 1.0).then(|| moment(2) / (count - 1.0));
        let cut = |p: f64| {
            let mut sorted = vals.to_vec();
            sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
            pctile_cuts(&sorted, &[p], kind.is_some())[0]
        };
        let m2 = moment(2) / count;
        match name {
            "count" => Some(count),
            "sum" => Some(sum),
            "sum_w" => Some(w_sum),
            _ if vals.is_empty() => None,
            "mean" => Some(mean),
            "max" => vals.iter().map(|v| v.0).max_by(f64::total_cmp),
            "min" => vals.iter().map(|v| v.0).min_by(f64::total_cmp),
            "variance" => variance(),
            "sd" => variance().map(f64::sqrt),
            "cv" => variance().map(|v| v.sqrt() / mean),
            "semean" => variance().map(|v| (v / count).sqrt()),
            "skewness" => Some(moment(3) / count / m2.powf(1.5)),
            "kurtosis" => Some(moment(4) / count / (m2 * m2)),
            "iqr" => Some(cut(75.0) - cut(25.0)),
            _ => Some(cut(name[1..].parse().unwrap())),
        }
    }

    #[test]
    fn statistics_together_are_those_of_each_alone() {
        const NAMES: [&str; 22] = [
            "count", "sum", "sum_w", "mean", "max", "min", "variance", "sd", "cv", "semean",
            "skewness", "kurtosis", "iqr", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95",
            "p99",
        ];
        let mut state = 11_u64;
        let mut draw = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 40) as f64 / 1e5
        };
        for n in [0, 1, 2, 3, 7, 64, 65, 100, 1000] {
            for kind in [
                None,
                Some(WeightKind::Frequency),
                Some(WeightKind::Analytic),
            ] {
                for ties in [false, true] {
                    let pair = |_| {
                        let x = if ties {
                            (draw() % 5.0).floor() - 2.0
                        } else {
                            draw() - 80.0
                        };
                        let x = if x == 0.0 && draw() > 80.0 { -0.0 } else { x };
                        let w = (draw() % 4.0).floor() + 1.0;
                        match kind {
                            None => (x, 1.0),
                            Some(WeightKind::Frequency) => (x, w),
                            Some(_) => (x, w / 3.0),
                        }
                    };
                    let vals: Vec<(f64, f64)> = (0..n).map(pair).collect();
                    let bits = |x: Option<f64>| x.map(|x| if x.is_nan() { 1 } else { x.to_bits() });
                    let together = tabstat_stats(&NAMES, &vals, kind);
                    for (name, value) in NAMES.iter().zip(together) {
                        let wanted = alone(name, &vals, kind);
                        assert_eq!(bits(value), bits(wanted), "{name} of {n} {kind:?}");
                        let single = tabstat_stats(&[name], &vals, kind)[0];
                        assert_eq!(bits(single), bits(wanted), "{name} of {n} {kind:?}");
                    }
                }
            }
        }
    }
}
