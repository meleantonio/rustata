//! `bsample` (bootstrap sampling with replacement) and the `bootstrap` prefix.
//!
//! The sampling stream is black-box derived from Stata 19.5 (`runiform()` draws only, verified
//! draw-for-draw against `bsample, weight()` frequencies and `bootstrap ..., saving()`
//! replicates):
//!
//! - every batch draws one uniform per *sampling unit slot*: all observations for unclustered
//!   sampling (eligible `if`/`in` rows first, so they take the leading draws of each batch), or
//!   one per cluster;
//! - batch 1 gives every unit the index `j = floor(N_s * u) + 1` (`N_s` the unit count of its
//!   stratum), batch 2 a tie-breaker `t`; units are ordered by `(stratum, j, t)` and the *last*
//!   unit of every `(stratum, j)` group receives the group size as its frequency;
//! - clusters receive the frequency of the position given by their own sorted rank: cluster `k`
//!   (in cluster-value order) gets the frequency at position `order[k]`;
//! - a sample smaller than the unit count (`bsample #`) draws a third batch over the expanded
//!   sample and keeps the `#` items with the smallest draws, in draw order: unclustered items are
//!   the kept units in position order followed by their extra copies (one draw each); cluster
//!   copies are laid out in cluster order with copies adjacent, one draw per expanded
//!   *observation*, and every copy is keyed by the draw of its first row;
//! - with `strata()` the size counts for each stratum, and the third batch orders the items inside
//!   their stratum. A sample of rows in place always draws it, and the rows outside the sample form
//!   strata of their own, whose items are thrown away. But if the first two batches draw every row
//!   once and no size is smaller than its stratum, nothing more is drawn and all rows stay.
//!
//! The `bootstrap` prefix runs the command once on the full data, keeps only `e(sample)` (for
//! estimation commands), then for every replication restores the data, draws one `bsample`
//! and re-runs the command. Replicates are stored as `float` (as `postfile` does by default)
//! and every summary (`e(b_bs)`, `e(V)`, confidence intervals) is computed from the rounded
//! replicates.

mod draws;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use regex::Regex;

use crate::commands::data_glue::{eval_numeric, norm_cdf, norm_inv};
use crate::commands::{
    InRange, ParsedOption, eval_row_mask, extract_if_in, parse_options, resolve_varlist_repeats,
    split_options,
};
use crate::dataset::{
    ColumnData, PackedCol, PackedDouble, PackedLong, SortStream, StataDataset, StataNum,
    StataStorageType, StataValue, StataVariable,
};
use crate::estimation::fixreg_bridge::scale_invariant_rank_row_major;
use crate::estimation::mean::{default_citype, publish_proportion_r_table};
use crate::estimation::ml_common::{abbrev, chi2_tail, f_tail};
use crate::estimation::postest::rewrite_row_expression;
use crate::estimation::result::{
    DisplayOptions, EstimationResult, PredictionLink, is_level_option, parse_level_option,
};
use crate::estimation::sample::{
    WeightKind, extract_raw_weight_clause, extract_weight_clause,
    extract_weight_clause_with_default,
};
use crate::estimation::simulate::Repeat;
use crate::estimation::survival::{StregDist, post_streg_r_table};
use crate::estimation::xtreg::valid_panel_time;
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::runtime::ado_spine::is_numeric_display_format;
use crate::runtime::expr::{ByGroupContext, Expr, parse_expr};
use crate::runtime::repetitions::{SharedData, repeat_all};
use crate::runtime::version_number;
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

// =============================================================================================
// Sampling core
// =============================================================================================

/// One drawn bootstrap sample over sampling units (`0..n_units`, in unit order).
#[derive(Debug, Clone, PartialEq, Eq)]
struct UnitSample {
    /// Frequency of every unit (`0..n_units`).
    weights: Vec<usize>,
    /// Units in the order the sample lays them out (with repeats), for in-place sampling.
    layout: Vec<usize>,
    /// Units sorted by `(stratum, index, tie)` (the data order `bsample, weight()` leaves).
    order: Vec<usize>,
}

/// Fill `out` with uniforms.
fn draw_batch(session: &StataSession, out: &mut [f64]) -> Result<(), SessionError> {
    session.rng_fill_uniform(out);
    if out.iter().any(|u| !u.is_finite()) {
        return Err(SessionError::not_implemented(
            rustata_mata::stdlib::random::NO_DRAWS,
        ));
    }
    Ok(())
}

/// Give every unit the index `floor(N_s * u) + 1`, sort the units by `(stratum, index, tie)` and
/// give each `(stratum, index)` group's last unit the group size. Returns `(order, weight by
/// position)`. `strata` does not decrease.
fn group_last_positions(strata: &[usize], u: &[f64], tie: &[f64]) -> (Vec<usize>, Vec<usize>) {
    let n = strata.len();
    // The groups in order: `N_s` for stratum `s`, and one for a product rounded up to `N_s`.
    let mut group_of = Vec::with_capacity(n);
    let mut n_groups = 0usize;
    for units in strata.chunk_by(|a, b| a == b) {
        let draws = &u[group_of.len()..][..units.len()];
        let ns = units.len() as f64;
        group_of.extend(draws.iter().map(|u| n_groups + (ns * u).floor() as usize));
        n_groups += units.len() + 1;
    }
    // A counting sort by group: `next` holds the start of every group, then moves to its end.
    let mut next = vec![0usize; n_groups + 1];
    for &g in &group_of {
        next[g + 1] += 1;
    }
    for g in 0..n_groups {
        next[g + 1] += next[g];
    }
    let mut order = vec![0usize; n];
    for (unit, &g) in group_of.iter().enumerate() {
        order[next[g]] = unit;
        next[g] += 1;
    }
    let mut wp = vec![0usize; n];
    let mut start = 0usize;
    for &end in &next[..n_groups] {
        if end > start {
            // Equal ties stay in unit order.
            order[start..end].sort_by(|&a, &b| tie[a].total_cmp(&tie[b]));
            wp[end - 1] = end - start;
            start = end;
        }
    }
    (order, wp)
}

/// Draw one bootstrap sample over `n_units` units (already in sampling order), each tagged
/// with a stratum (non-decreasing). `batch` is the number of draws per batch (at least `n_units`).
/// `thin` gives the size of every stratum when a third batch thins them (0: none of its units may
/// stay). `clusters` (cluster sampling): see [`SamplingUnits::clusters`].
fn draw_units(
    session: &StataSession,
    strata: &[usize],
    batch: usize,
    clusters: Option<&[usize]>,
    thin: Option<&[usize]>,
) -> Result<UnitSample, SessionError> {
    let clustered = clusters.is_some();
    let n = strata.len();
    let batch = batch.max(n);
    let draws = |count| {
        let mut draws = vec![0.0; count];
        draw_batch(session, &mut draws).map(|()| draws)
    };
    let (u1, u2) = (draws(batch)?, draws(batch)?);
    let (order, wp) = group_last_positions(strata, &u1, &u2);

    let mut weights = vec![0usize; n];
    if clustered {
        for k in 0..n {
            weights[k] = wp[order[k]];
        }
    } else {
        for (p, &unit) in order.iter().enumerate() {
            weights[unit] = wp[p];
        }
    }

    // Expanded sample: cluster copies in cluster order (copies adjacent); else the kept units in
    // position order, then their extra copies.
    let mut items: Vec<usize> = Vec::with_capacity(n);
    if clustered {
        items.extend((0..n).flat_map(|k| std::iter::repeat_n(k, weights[k])));
    } else {
        items.extend(order.iter().filter(|&&u| weights[u] > 0));
        for p in 0..items.len() {
            let u = items[p];
            items.extend(std::iter::repeat_n(u, weights[u] - 1));
        }
    }
    // Nothing is left to thin when every unit was drawn once and each stratum may keep all.
    let once = weights.iter().all(|&w| w == 1);
    let full = |sizes: &[usize]| {
        let mut strata = strata.chunk_by(|a, b| a == b);
        strata.all(|units| [0, units.len()].contains(&sizes[units[0]]))
    };
    let Some(sizes) = thin.filter(|sizes| !(once && full(sizes))) else {
        return Ok(UnitSample {
            weights,
            layout: items,
            order,
        });
    };

    // One draw per item, or per row of the expanded clusters (the first row of a copy counts).
    let rows_of = |u: usize| clusters.map_or(1, |starts| starts[u + 1] - starts[u]);
    let draws = draws(items.iter().map(|&u| rows_of(u)).sum())?;
    let mut row = 0;
    let mut picks: Vec<Vec<(f64, usize)>> = vec![Vec::new(); sizes.len()];
    for u in items {
        picks[strata[u]].push((draws[row], u));
        row += rows_of(u);
    }
    let mut weights = vec![0usize; n];
    let mut layout = Vec::new();
    for (pick, &size) in picks.iter_mut().zip(sizes).filter(|(_, size)| **size > 0) {
        pick.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, u) in pick.iter().take(size) {
            weights[u] += 1;
            layout.push(u);
        }
    }
    Ok(UnitSample {
        weights,
        layout,
        order,
    })
}

/// Numeric or string key of one row over `vars` (missing keys allowed; they sort last).
pub(super) fn row_key(
    ds: &StataDataset,
    vars: &[String],
    row: usize,
) -> Result<Vec<KeyAtom>, SessionError> {
    let mut out = Vec::with_capacity(vars.len());
    for name in vars {
        let var = ds.variable(name).ok_or_else(|| not_there(name))?;
        match var.data().get(row) {
            Some(StataValue::Numeric(StataNum::Finite(v))) => out.push(KeyAtom::Num(v)),
            Some(StataValue::Str(s)) => out.push(KeyAtom::Str(s.into_bytes())),
            Some(StataValue::StrBytes(b)) => out.push(KeyAtom::Str(b)),
            Some(StataValue::StrL(v)) => out.push(KeyAtom::Str(v.as_bytes().to_vec())),
            Some(StataValue::Numeric(StataNum::Missing(code))) => out.push(KeyAtom::Missing(code)),
            None => out.push(KeyAtom::Missing(StataMissing::Dot)),
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum KeyAtom {
    Num(f64),
    Str(Vec<u8>),
    Missing(StataMissing),
}

impl KeyAtom {
    pub(super) fn is_missing(&self) -> bool {
        match self {
            KeyAtom::Num(_) => false,
            KeyAtom::Str(text) => text.is_empty(),
            KeyAtom::Missing(_) => true,
        }
    }
}

/// The `rows` that agree in `vars`, in the order of the values: one group without `vars`.
pub(super) fn group_rows(
    ds: &StataDataset,
    vars: &[String],
    rows: impl IntoIterator<Item = usize>,
) -> Result<Vec<Vec<usize>>, SessionError> {
    let rows: Vec<usize> = rows.into_iter().collect();
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    if vars.is_empty() {
        return Ok(vec![rows]);
    }
    let column = |name: &String| ds.variable_index(name).ok_or_else(|| not_there(name));
    let columns: Vec<usize> = vars.iter().map(column).collect::<Result<_, _>>()?;
    let groups = ds.group_rows_sorted(&columns, &rows);
    Ok(groups.iter().map(<[usize]>::to_vec).collect())
}

fn not_there(name: &str) -> SessionError {
    SessionError::runtime(111, format!("variable {name} not found"))
}

/// Whether each row has a value in all variables `vars`.
fn have_values(ds: &StataDataset, vars: &[String]) -> Result<Vec<bool>, SessionError> {
    let mut have = vec![true; ds.n_obs()];
    for name in vars {
        let variable = ds.variable(name).ok_or_else(|| not_there(name))?;
        variable.data().unselect_missing(&mut have);
    }
    Ok(have)
}

/// The `rows` of each stratum.
fn stratum_rows(
    ds: &StataDataset,
    design: &SamplingDesign,
    rows: impl IntoIterator<Item = usize>,
) -> Result<Vec<Vec<usize>>, SessionError> {
    let has = have_values(ds, &design.strata)?;
    let groups = group_rows(ds, &design.strata, rows)?.into_iter();
    let (mut groups, without): (Vec<_>, Vec<_>) = groups.partition(|rows| has[rows[0]]);
    // Black-box Stata 19.5: of the rows with the same missing values, `bootstrap` puts the first one
    // (by cluster) in the first stratum. All others are one more stratum, before that one.
    let (mut first, mut others) = (Vec::new(), Vec::new());
    for rows in without {
        let mut rows = group_rows(ds, &design.cluster, rows)?.concat().into_iter();
        first.extend(rows.next());
        others.extend(rows);
    }
    if !first.is_empty() {
        if !groups.is_empty() {
            first.extend(groups.remove(0));
        }
        groups.insert(0, first);
    }
    if !others.is_empty() {
        groups.insert(0, others);
    }
    Ok(groups)
}

/// How many units to draw in each stratum: the value of `exp`, one whole number for all rows of the
/// stratum, which `_N` and subscripts count there.
fn sample_sizes(
    session: &mut StataSession,
    exp: &str,
    eligible: &[bool],
    design: &SamplingDesign,
) -> Result<Vec<usize>, SessionError> {
    let expr = crate::runtime::expr::parse_expr(exp)?;
    let data = session.dataset().clone();
    let n_total = data.n_obs();
    let rows = (0..n_total).filter(|&r| eligible[r]);
    let strata = stratum_rows(&data, design, rows)?;
    if matches!(expr, crate::runtime::expr::Expr::Num(_)) {
        return strata
            .iter()
            .map(|_| constant_size(session, &expr, 0..1))
            .collect();
    }
    // The strata one after another, each a by-group, and then the rows outside the sample. Without
    // strata there are no by-groups, so `_N` counts all rows. `c(N)` always does.
    let mut rows = strata.concat();
    let mut starts: Vec<usize> = strata
        .iter()
        .scan(0, |end, rows| {
            Some(std::mem::replace(end, *end + rows.len()))
        })
        .collect();
    let sample = rows.len();
    let ranges: Vec<_> = (0..starts.len())
        .map(|s| starts[s]..starts.get(s + 1).copied().unwrap_or(sample))
        .collect();
    if sample < n_total {
        starts.push(sample);
        rows.extend((0..n_total).filter(|&r| !eligible[r]));
    }
    let by = ByGroupContext::from_group_starts(design.strata.clone(), n_total, &starts)?;
    // Rows that are in place keep the sort order, which `L.x` needs.
    if !rows.is_sorted() {
        let mut sorted = data.select_rows(&rows)?;
        if !data.is_dirty() {
            sorted.mark_clean(); // for `c(changed)`
        }
        session.set_dataset(sorted);
    }
    let before = session.set_by_group_context((!design.strata.is_empty()).then_some(by));
    let sizes = ranges
        .into_iter()
        .map(|rows| constant_size(session, &expr, rows))
        .collect();
    session.set_by_group_context(before);
    session.set_dataset(data);
    sizes
}

/// The value that `expr` has in each of the `rows`.
fn constant_size(
    session: &StataSession,
    expr: &crate::runtime::expr::Expr,
    rows: std::ops::Range<usize>,
) -> Result<usize, SessionError> {
    let mut size: Option<f64> = None;
    for row in rows {
        let value = crate::runtime::expr::eval_expr(expr, session, Some(row))?;
        match value.as_num()? {
            StataNum::Finite(v) if v.fract() == 0.0 && size.is_none_or(|s| s == v) => {
                size = Some(v)
            }
            _ => {
                return Err(SessionError::runtime(
                    198,
                    "the sample size must be one whole number",
                ));
            }
        }
    }
    let size = size.filter(|&v| v >= 1.0).map(|v| v as usize);
    size.ok_or_else(|| SessionError::runtime(498, "the sample size must be a positive number"))
}

/// Parsed `bsample` / `bootstrap` sampling design.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingDesign {
    pub strata: Vec<String>,
    pub cluster: Vec<String>,
    pub idcluster: Option<String>,
    /// The variable of `bsample, weight()`.
    pub weight: Option<String>,
}

/// The sampling units a design forms in one data set. Every sample of a `bootstrap` draws from
/// the same units.
struct SamplingUnits {
    /// Stratum of every unit (`0..`, not decreasing).
    strata: Vec<usize>,
    /// The rows of the units, one unit after the other.
    rows: Vec<usize>,
    /// Where each cluster starts in `rows`, and the end of the last; `None`: a unit is one row.
    clusters: Option<Vec<usize>>,
    /// Number of draws in each batch.
    batch: usize,
    /// The size of every stratum when a third batch thins the samples: see [`draw_units`].
    thin: Option<Vec<usize>>,
    /// Whether the data are sorted by the variables of `strata()` after a sample.
    sorted: bool,
    /// Whether unit `i` is row `i`, for all of them.
    in_order: bool,
}

impl SamplingUnits {
    /// The units that the rows flagged in `eligible` form under `design`. A sample has as many
    /// units as there are, or `sizes` of them in the strata (see [`sample_sizes`]).
    fn new(
        ds: &StataDataset,
        eligible: &[bool],
        design: &SamplingDesign,
        sizes: Option<&[usize]>,
    ) -> Result<Self, SessionError> {
        let n_total = ds.n_obs();
        let sampled = (0..n_total).filter(|&r| eligible[r]);
        let others = || (0..n_total).filter(|&r| !eligible[r]);
        let (stratified, clustered) = (!design.strata.is_empty(), !design.cluster.is_empty());
        // Units in (stratum, cluster key) order: the rows, or the rows of each cluster.
        let mut strata: Vec<usize> = Vec::with_capacity(n_total);
        let mut rows: Vec<usize> = Vec::with_capacity(n_total);
        let mut starts = Vec::new();
        let mut in_strata = Vec::new();
        for (s, members) in stratum_rows(ds, design, sampled)?.into_iter().enumerate() {
            let mut n = members.len();
            if clustered {
                let clusters = group_rows(ds, &design.cluster, members)?;
                n = clusters.len();
                for cluster in clusters {
                    starts.push(rows.len());
                    rows.extend(cluster);
                }
            } else {
                rows.extend(members);
            }
            if stratified && clustered && n == 1 {
                return Err(SessionError::runtime(
                    460,
                    "only one cluster in a stratum of strata()",
                ));
            }
            if sizes.is_some_and(|sizes| sizes[s] > n) {
                return Err(SessionError::runtime(
                    498,
                    "the sample size must not exceed the number of observations or clusters",
                ));
            }
            strata.resize(strata.len() + n, s);
            in_strata.push(n);
        }
        starts.push(rows.len());
        let mut sizes = sizes.unwrap_or(&in_strata).to_vec();
        let rows_in_place = stratified && !clustered && design.weight.is_none();
        let thin = rows_in_place || sizes != in_strata;
        if rows_in_place {
            // The other rows are drawn as well, in strata of their own, and then left out.
            for members in group_rows(ds, &design.strata, others())? {
                strata.resize(strata.len() + members.len(), sizes.len());
                rows.extend(members);
                sizes.push(0);
            }
        }
        let sorted = if clustered {
            thin && design.weight.is_none()
        } else {
            others().next().is_none()
        };
        Ok(Self {
            batch: if clustered { strata.len() } else { n_total },
            in_order: !clustered && rows.iter().enumerate().all(|(unit, &row)| unit == row),
            strata,
            rows,
            clusters: clustered.then_some(starts),
            thin: thin.then_some(sizes),
            sorted: sorted && stratified,
        })
    }

    /// Draw one bootstrap sample.
    fn draw(&self, session: &StataSession) -> Result<UnitSample, SessionError> {
        let (clusters, thin) = (self.clusters.as_deref(), self.thin.as_deref());
        draw_units(session, &self.strata, self.batch, clusters, thin)
    }

    /// [`UnitSample::layout`] of one bootstrap sample.
    fn draw_layout(&self, session: &StataSession) -> Result<Vec<usize>, SessionError> {
        let thin = self.thin.as_deref();
        let rows = (self.clusters.is_none())
            .then(|| draws::sampled_rows(session, &self.strata, self.batch, thin));
        match rows.flatten() {
            Some(rows) => rows,
            None => self.draw(session).map(|sample| sample.layout),
        }
    }

    fn rows_of(&self, unit: usize) -> &[usize] {
        match &self.clusters {
            Some(starts) => &self.rows[starts[unit]..starts[unit + 1]],
            None => &self.rows[unit..=unit],
        }
    }

    /// Rows of the resampled data (with repeats), and for clusters the number of the drawn copy
    /// (`1..`) each of them belongs to.
    fn sampled_rows(&self, layout: Vec<usize>) -> (Vec<usize>, Vec<i32>) {
        if self.in_order {
            return (layout, Vec::new());
        }
        let mut rows = Vec::with_capacity(self.rows.len());
        let mut copies = Vec::new();
        for (copy, &unit) in layout.iter().enumerate() {
            rows.extend_from_slice(self.rows_of(unit));
            if self.clusters.is_some() {
                copies.resize(rows.len(), copy as i32 + 1);
            }
        }
        (rows, copies)
    }
}

/// The `panel` (else that of `xtset`) and the time variable, if `xtset` would accept them.
fn declared(ds: &StataDataset, panel: Option<&str>) -> Option<(String, String)> {
    let delta = crate::dataset::ts_ops::ts_delta(ds);
    let pair = panel.or(ds.ts_panel()).zip(ds.ts_var());
    let pair = pair.filter(|(panel, time)| valid_panel_time(ds, panel, time, delta));
    pair.map(|(panel, time)| (panel.to_string(), time.to_string()))
}

/// Declare these panels and times, with the step between times that the data have.
fn declare(ds: &mut StataDataset, panel: Option<String>, time: Option<String>) {
    if (ds.ts_panel(), ds.ts_var()) == (panel.as_deref(), time.as_deref()) {
        return;
    }
    let (delta, was_dirty) = (crate::dataset::ts_ops::ts_delta(ds), ds.is_dirty());
    let timed = time.is_some();
    ds.set_ts_panel(panel);
    ds.set_ts_var(time);
    if timed {
        crate::dataset::ts_ops::set_ts_delta(ds, delta);
    }
    if !was_dirty {
        ds.mark_clean();
    }
}

/// Note that the data are in the order of panels and times, for `L.x`. Whether they are.
fn note_panel_order(ds: &mut StataDataset, keys: [&String; 2]) -> bool {
    let [ids, time] = keys.map(|name| ds.variable(name).map(StataVariable::data));
    let value = |data: Option<&ColumnData>, row| match data.and_then(|data| data.get_num(row)) {
        Some(StataNum::Finite(x)) => x,
        _ => f64::INFINITY,
    };
    let key = |row| (value(ids, row), value(time, row));
    let sorted = (1..ds.n_obs()).all(|row| key(row - 1) <= key(row));
    if sorted {
        ds.set_sort_keys(keys.map(String::clone).to_vec());
    }
    sorted
}

/// Add the variable `idcluster()` names to resampled data: the number of the drawn cluster copy.
fn add_cluster_ids(ds: &mut StataDataset, name: &str, copies: &[i32]) -> Result<(), SessionError> {
    let ids: PackedCol<PackedLong> = copies.iter().map(|&c| PackedLong::finite(c)).collect();
    if ds.variable(name).is_some() {
        ds.remove_variable(name)?;
    }
    ds.add_variable(StataVariable::new(name, ColumnData::Long(ids)))
}

/// The entry of `table` that `word` is short for. A colon ends the shortest form of a name.
fn full_name(table: &str, word: &str) -> Option<String> {
    table.split_whitespace().find_map(|entry| {
        let (least, more) = entry.split_once(':').unwrap_or((entry, ""));
        let end = word.strip_prefix(least)?;
        more.starts_with(end).then(|| format!("{least}{more}"))
    })
}

/// Take one of the options that [`DESIGN_OPTIONS`] names. Nothing in its parentheses is no option.
fn take_design_option(
    name: &str,
    arg: &str,
    design: &mut SamplingDesign,
) -> Result<(), SessionError> {
    let names: Vec<String> = arg.split_whitespace().map(str::to_string).collect();
    match name {
        "strata" => design.strata = names,
        "cluster" => design.cluster = names,
        _ if names.len() > 1 => {
            let text = format!("{name}() requires one variable name");
            return Err(SessionError::runtime(103, text));
        }
        "weight" => design.weight = names.into_iter().next(),
        _ => design.idcluster = names.into_iter().next(),
    }
    Ok(())
}

const DESIGN_OPTIONS: &str = "str:ata cl:uster id:cluster";

/// Check the design options and write out the abbreviations and patterns in their variable lists.
fn resolve_design_vars(
    session: &StataSession,
    design: &mut SamplingDesign,
) -> Result<(), SessionError> {
    for vars in [&mut design.strata, &mut design.cluster] {
        if !vars.is_empty() {
            *vars = resolve_varlist_repeats(session.dataset(), &vars.join(" "))?;
        }
    }
    let Some(ids) = &design.idcluster else {
        return Ok(());
    };
    if design.cluster.is_empty() {
        return Err(SessionError::runtime(
            198,
            "idcluster() can only be specified with the cluster() option",
        ));
    }
    if !crate::commands::is_valid_stata_name_syntax(ids) {
        return Err(SessionError::syntax(format!("{ids} invalid name")));
    }
    if design.cluster.contains(ids) {
        let text = format!("variable {ids} not found");
        return Err(SessionError::runtime(111, text));
    }
    Ok(())
}

/// What the samples of a `bootstrap` tell about its sorts.
struct Drawn<'a> {
    /// The rows the samples were drawn from.
    base: &'a StataDataset,
    /// How many rows each sample has.
    sizes: &'a [usize],
    /// Whether each drawn cluster got a number of its own.
    numbered: bool,
    /// What the command itself sorted by the clusters: the samples are not in their order.
    model: &'a ReturnStore,
}

/// `bootstrap` sorts the rows it draws from by strata and clusters. Returns the columns of these.
fn count_sort_by_units(
    session: &StataSession,
    base: &StataDataset,
    design: &SamplingDesign,
) -> Vec<usize> {
    let names = design.strata.iter().chain(&design.cluster);
    let keys: Vec<usize> = names.filter_map(|name| base.variable_index(name)).collect();
    session.inner_sort_of(base, &keys);
    keys
}

/// `bootstrap` sorts by random numbers for each sample.
fn count_sorts_of_samples(session: &StataSession, design: &SamplingDesign, drawn: &Drawn<'_>) {
    let keys = count_sort_by_units(session, drawn.base, design);
    let rows = drawn.base.n_obs();
    let units = if design.cluster.is_empty() {
        rows * if design.strata.is_empty() { 1 } else { 2 }
    } else {
        if drawn.numbered {
            session.skip_sort(2 * drawn.sizes.iter().sum::<usize>());
        }
        let is_cluster =
            |name: &str| drawn.model.get_macro(name) == Some(&design.cluster.join(" "));
        let command = drawn.model.get_macro("cmd").unwrap_or_default();
        for &size in drawn.sizes {
            if matches!(command, "regress" | "areg") && is_cluster("clustvar") {
                session.skip_sort(size / 2);
            }
            if command == "areg" && is_cluster("absvar") {
                session.skip_sort(size.saturating_sub(1) / 2);
            }
        }
        if design.strata.is_empty() {
            let threads = session.processors();
            (drawn.base)
                .group_all_rows_sorted_with_threads(&keys, threads)
                .len()
        } else {
            rows
        }
    };
    session.skip_sort(units * drawn.sizes.len());
}

/// `bootstrap` sorts the values of each statistic for each kind of percentiles, `kinds` of them.
/// For the acceleration (`bca`) it sorts the values of the jackknife too, twice when the statistics
/// were asked for one by one. Samples whose statistics count for nothing are missing.
fn count_sorts_of_statistics(
    session: &StataSession,
    kinds: impl Iterator<Item = usize>,
    replicates: &[Vec<f64>],
    jackknife: (&[Vec<f64>], usize),
) {
    let sort_values = |samples: &[Vec<f64>], statistic: usize, times: usize| {
        for _ in 0..times {
            let values = samples.iter().map(|values| values[statistic]);
            session.inner_value_sort(values.filter(|value| value.is_finite()));
        }
    };
    for (statistic, kinds) in kinds.enumerate() {
        sort_values(replicates, statistic, kinds);
        sort_values(jackknife.0, statistic, jackknife.1);
    }
}

/// `bsample` sorts by the variables of its options, the rows it draws from first, and then by
/// random numbers.
fn count_bsample_sorts(
    session: &StataSession,
    design: &SamplingDesign,
    eligible: &[bool],
    sized: bool,
) {
    let data = session.dataset();
    let rows = data.n_obs();
    if rows < 2 {
        return;
    }
    let groups = |names: &[String]| {
        let keys = names.iter().map(|name| data.variable_index(name));
        let keys: Vec<usize> = keys.flatten().collect();
        data.group_all_rows_sorted_with_threads(&keys, session.processors())
            .len()
    };
    let units = [design.strata.as_slice(), &design.cluster].concat();
    session.inner_sort_of_kept(eligible, &units);
    if design.cluster.is_empty() && design.strata.is_empty() {
        let drawn = eligible.iter().filter(|&&on| on).count();
        session.skip_sort(if sized { 2 } else { 1 } * drawn);
    } else if design.cluster.is_empty() {
        if groups(&design.strata) < rows {
            session.skip_sort(if design.weight.is_some() { 1 } else { 2 } * rows);
        }
    } else {
        session.skip_sort(match design.strata.is_empty() {
            true => groups(&design.cluster),
            false => rows,
        });
        let more = if sized { 3 } else { 0 } + if design.idcluster.is_some() { 2 } else { 0 };
        session.skip_sort(more * rows);
    }
}

/// Execute `bsample [exp] [if] [in] [, strata(varlist) cluster(varlist) idcluster(newvar)
/// weight(varname)]`.
pub fn exec_bsample(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut design = SamplingDesign::default();
    let mut given = BTreeSet::new();
    for opt in parse_options(opts_raw)? {
        let name = full_name(&format!("{DESIGN_OPTIONS} w:eight"), &opt.raw_name);
        let (Some(name), Some(arg)) = (name, &opt.arg) else {
            return Err(SessionError::option_not_allowed(&opt.raw_name));
        };
        take_design_option(&name, arg, &mut design)?;
        if !given.insert(name) {
            return Err(SessionError::option_not_allowed(&opt.raw_name));
        }
    }
    resolve_design_vars(session, &mut design)?;
    if design.weight.is_some() && design.idcluster.is_some() {
        return Err(SessionError::runtime(
            198,
            "options weight() and idcluster() may not be combined",
        ));
    }
    let (exp_text, if_expr, in_range) = extract_if_in(main)?;
    let mut eligible = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let have = have_values(session.dataset(), &design.strata)?;
    for (keep, have) in eligible.iter_mut().zip(have) {
        *keep &= have;
    }
    let size = exp_text.trim();
    let n = eligible.iter().filter(|&&keep| keep).count();
    // The size sees the new `r(N)`.
    let restricted = if_expr.is_some() || in_range.is_some();
    if restricted
        || n == 0
        || !(size.is_empty() && design.strata.is_empty() && design.cluster.is_empty())
    {
        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("N", StataScalar::from_f64(n as f64));
    }
    if n == 0 {
        return Err(SessionError::runtime(198, "no observations to sample from"));
    }
    let sizes = match size {
        "" => None,
        exp => Some(sample_sizes(session, exp, &eligible, &design)?),
    };
    if let Some(name) = &design.weight {
        let Some(var) = session.dataset().variable(name) else {
            return Err(SessionError::runtime(
                111,
                format!("variable {name} not found"),
            ));
        };
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {name} is string; numeric variable required"
            )));
        }
    }
    let units = SamplingUnits::new(session.dataset(), &eligible, &design, sizes.as_deref())?;
    let mut layout = Vec::new();
    let mut sample = None;
    if design.weight.is_some() {
        sample = Some(units.draw(session)?);
    } else {
        layout = units.draw_layout(session)?;
    }
    count_bsample_sorts(session, &design, &eligible, sizes.is_some());
    match design.weight.as_ref().zip(sample) {
        Some((name, sample)) => {
            // Frequency of every row (`0` for rows not drawn or not eligible).
            let mut row_weights = vec![0usize; eligible.len()];
            for (u, &w) in sample.weights.iter().enumerate() {
                for &r in units.rows_of(u) {
                    row_weights[r] = w;
                }
            }
            let original = session
                .dataset()
                .variable(name)
                .map(|v| v.storage_type())
                .expect("checked above");
            let values: PackedCol<PackedLong> = row_weights
                .iter()
                .map(|&w| PackedLong::finite(w as i32))
                .collect();
            let col = crate::dataset::cast_column(&ColumnData::Long(values), original)
                .unwrap_or_else(|_| {
                    ColumnData::Long(
                        row_weights
                            .iter()
                            .map(|&w| PackedLong::finite(w as i32))
                            .collect(),
                    )
                });
            session.dataset_mut().replace_variable_data(name, col)?;
            if units.clusters.is_none() {
                let mut order: Vec<usize> = sample.order.iter().map(|&u| units.rows[u]).collect();
                order.extend((0..eligible.len()).filter(|&r| !eligible[r]));
                let reordered = session.dataset().select_rows(&order)?;
                session.set_dataset(reordered);
            }
        }
        None => {
            let (rows, copies) = units.sampled_rows(layout);
            let mut ds = session.dataset().select_rows(&rows)?;
            if let Some(name) = &design.idcluster {
                add_cluster_ids(&mut ds, name, &copies)?;
            }
            session.set_dataset(ds);
        }
    }
    if units.sorted {
        session.dataset_mut().set_sort_keys(design.strata);
    }
    Ok(())
}

// =============================================================================================
// bootstrap prefix
// =============================================================================================

/// One element of the `bootstrap` expression list.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ExpItem {
    /// `_b` / `_se`: every coefficient of `e(b)` (`se = true` for standard errors), or `[eq]_b` /
    /// `[eq]_se`: those of one equation.
    Blanket { se: bool, eq: Option<String> },
    /// `[name=]exp` inside an optional `(eq: ...)` group.
    Expr {
        eq: Option<String>,
        name: Option<String>,
        text: String,
    },
}

/// One resolved statistic: equation/name stripe, saved variable name, and how to compute it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Stat {
    pub(crate) stripe: (String, String),
    pub(crate) var: String,
    pub(crate) source: StatSource,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum StatSource {
    Coef(usize),
    Se(usize),
    Expr(String),
}

/// Split `text` at whitespace outside parentheses, brackets and quotes.
pub(super) fn split_top_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_quote = false;
    for ch in text.chars() {
        match ch {
            '"' => {
                in_quote = !in_quote;
                cur.push(ch);
            }
            '(' | '[' if !in_quote => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' if !in_quote => {
                depth -= 1;
                cur.push(ch);
            }
            c if c.is_whitespace() && depth == 0 && !in_quote => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Position of the first top-level `ch` (outside parentheses, brackets and quotes).
pub(crate) fn find_top_level(text: &str, target: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_quote = false;
    for (i, ch) in text.char_indices() {
        match ch {
            '"' => in_quote = !in_quote,
            '(' | '[' if !in_quote => depth += 1,
            ')' | ']' if !in_quote => depth -= 1,
            c if c == target && depth == 0 && !in_quote => return Some(i),
            _ => {}
        }
    }
    None
}

fn parse_exp_token(
    token: &str,
    eq: Option<&str>,
    out: &mut Vec<ExpItem>,
) -> Result<(), SessionError> {
    let t = token.trim();
    let single = |text: &str| match blanket(strip_parens(text)) {
        Some(_) => Err(SessionError::syntax(format!(
            "{text} stands for several statistics: it takes no name and no parentheses"
        ))),
        None => Ok(()),
    };
    if let (Some(item), None) = (blanket(t), eq) {
        out.push(item);
        return Ok(());
    }
    single(t)?;
    // `name=exp` (a single `=` that is not part of `==`, `<=`, `>=`, `!=`).
    if let Some(pos) = find_top_level(t, '=') {
        let before = &t[..pos];
        let after = &t[pos + 1..];
        let simple_name = !before.is_empty()
            && before.chars().all(|c| c.is_alphanumeric() || c == '_')
            && !before.chars().next().is_some_and(|c| c.is_ascii_digit());
        if simple_name && !after.starts_with('=') {
            single(after)?;
            out.push(ExpItem::Expr {
                eq: eq.map(str::to_string),
                name: Some(before.to_string()),
                text: strip_parens(after).to_string(),
            });
            return Ok(());
        }
    }
    out.push(ExpItem::Expr {
        eq: eq.map(str::to_string),
        name: None,
        text: strip_parens(t).to_string(),
    });
    Ok(())
}

/// The text of an expression list in quotes. Black-box Stata 19.5: `"_b"` stands alone there, and
/// `"_b _se"`, `"_b[]"` and `"[eq]_b"` are errors.
pub(super) fn quoted_list(text: &str) -> Result<&str, SessionError> {
    let mut tokens = merge_named_exp_tokens(split_top_tokens(text)).into_iter();
    let alone = matches!(text.trim(), "_b" | "_se");
    if !alone && tokens.any(|token| blanket(&token).is_some()) {
        return Err(SessionError::runtime(198, "expression list invalid"));
    }
    Ok(text)
}

/// `_b`, `_se`, `[eq]_b` or `[eq]_se`, also with an empty `[]` behind it.
fn blanket(text: &str) -> Option<ExpItem> {
    let mut rest = text.trim();
    let mut eq = None;
    if let Some(inside) = rest.strip_prefix('[') {
        let (name, behind) = inside.split_once(']')?;
        eq = Some(name.trim().to_string());
        rest = behind.trim_start();
    }
    if let Some((name, inside)) = rest.split_once('[')
        && inside
            .strip_suffix(']')
            .is_some_and(|i| i.trim().is_empty())
    {
        rest = name;
    }
    let se = match rest {
        "_b" => false,
        "_coef" if eq.is_none() => false,
        "_se" => true,
        _ => return None,
    };
    Some(ExpItem::Blanket { se, eq })
}

fn strip_parens(text: &str) -> &str {
    let t = text.trim();
    if t.starts_with('(') && t.ends_with(')') {
        // Only strip when the outer parentheses enclose the whole expression.
        let mut depth = 0i32;
        for (i, ch) in t.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 && i != t.len() - 1 {
                        return t;
                    }
                }
                _ => {}
            }
        }
        return t[1..t.len() - 1].trim();
    }
    t
}

/// Rejoin `name = expr`, `name= expr`, and `name =expr` tokens split by whitespace around `=`.
fn merge_named_exp_tokens(tokens: Vec<String>) -> Vec<String> {
    let is_simple_name = |s: &str| {
        !s.is_empty()
            && s.chars().all(|c| c.is_alphanumeric() || c == '_')
            && !s.chars().next().is_some_and(|c| c.is_ascii_digit())
    };
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    while i < tokens.len() {
        let cur = &tokens[i];
        // `[eq] _b`
        if let Some(next) = tokens.get(i + 1)
            && cur.starts_with('[')
            && cur.find(']') == Some(cur.len() - 1)
            && next.starts_with('_')
            && blanket(next).is_some()
        {
            out.push(format!("{cur}{next}"));
            i += 2;
            continue;
        }
        // Case 1: `name` `=` `expr`
        if i + 2 < tokens.len() && is_simple_name(cur) && tokens[i + 1] == "=" {
            out.push(format!("{cur}={}", tokens[i + 2]));
            i += 3;
            continue;
        }
        // Case 2: `name=` `expr`
        if i + 1 < tokens.len()
            && let Some(lhs) = cur.strip_suffix('=')
            && is_simple_name(lhs)
        {
            out.push(format!("{cur}{}", tokens[i + 1]));
            i += 2;
            continue;
        }
        // Case 3: `name` `=expr` (single `=`, not `==`)
        if i + 1 < tokens.len()
            && is_simple_name(cur)
            && tokens[i + 1].starts_with('=')
            && !tokens[i + 1].starts_with("==")
        {
            out.push(format!("{cur}{}", tokens[i + 1]));
            i += 2;
            continue;
        }
        out.push(cur.clone());
        i += 1;
    }
    out
}

pub(crate) fn parse_exp_list(text: &str) -> Result<Vec<ExpItem>, SessionError> {
    let mut items = Vec::new();
    for token in merge_named_exp_tokens(split_top_tokens(text)) {
        // `(eq: exp ...)` groups expressions into an equation.
        if token.starts_with('(') && token.ends_with(')') {
            let inner = &token[1..token.len() - 1];
            if let Some(colon) = find_top_level(inner, ':') {
                let eq = inner[..colon].trim();
                let body = &inner[colon + 1..];
                if eq.starts_with(|c: char| c.is_ascii_digit()) {
                    return Err(SessionError::runtime(7, format!("'{eq}' found for a name")));
                }
                if !eq.is_empty() && eq.chars().all(|c| c.is_alphanumeric() || c == '_') {
                    let same = |item: &ExpItem| matches!(item, ExpItem::Expr { eq: Some(other), .. } if other == eq);
                    if items.iter().any(same) {
                        return Err(SessionError::runtime(110, format!("{eq} already defined")));
                    }
                    for sub in merge_named_exp_tokens(split_top_tokens(body)) {
                        parse_exp_token(&sub, Some(eq), &mut items)?;
                    }
                    continue;
                }
            }
        }
        parse_exp_token(&token, None, &mut items)?;
    }
    Ok(items)
}

/// Saved-variable name of a coefficient stripe (`_b_x`, `_b_cons`, `eq_b_x`).
fn coef_var_name(prefix: &str, eq: &str, term: &str) -> String {
    let clean = |s: &str| -> String {
        s.chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };
    let term = term.strip_prefix('_').unwrap_or(term);
    let name = if eq.is_empty() {
        format!("{prefix}_{}", clean(term))
    } else {
        format!("{}{prefix}_{}", clean(eq), clean(term))
    };
    name.chars().take(32).collect()
}

/// Resolve the expression list against the results of the first run, in Stata's order: every `_b`,
/// every `_se`, the `(eq: ...)` groups, then the ungrouped expressions as one more equation. Unnamed
/// expressions are numbered by their position in the equation, and a coefficient whose variable
/// name would be invalid (factor terms, long names) by its position in the list.
pub(crate) fn resolve_stats(
    session: &StataSession,
    items: &[ExpItem],
) -> Result<Vec<Stat>, SessionError> {
    let mut stats: Vec<Stat> = Vec::new();
    for want in [false, true] {
        for item in items {
            let ExpItem::Blanket { se, eq } = item else {
                continue;
            };
            if *se != want {
                continue;
            }
            let found = blanket_stats(session, want, eq.as_deref())?;
            let twice = |stat: &&Stat| found.iter().any(|new| new.source == stat.source);
            if let Some(stat) = stats.iter().find(twice) {
                let text = format!("{} already defined", stat_var_label(stat));
                return Err(SessionError::runtime(110, text));
            }
            stats.extend(found);
        }
    }
    let equations = coefficient_equations(&stats);
    for (j, stat) in stats.iter_mut().enumerate() {
        let is_se = matches!(stat.source, StatSource::Se(_));
        let (eq, term) = (&equations[j].1, &stat.stripe.1);
        let prefix = if is_se { "_se" } else { "_b" };
        let len = eq.len() + prefix.len() + 1 + term.trim_start_matches('_').len();
        stat.var = if len > 32 || !crate::commands::is_valid_stata_name_syntax(term) {
            format!("_bs_{}", j + 1)
        } else {
            coef_var_name(prefix, eq, term)
        };
    }
    let has_coefs = !stats.is_empty();
    let mut groups: Vec<(&str, Vec<(String, &str)>)> = Vec::new();
    let mut ungrouped = Vec::new();
    let mut last_eq = "";
    for item in items {
        let ExpItem::Expr { eq, name, text } = item else {
            continue;
        };
        let eq = eq.as_deref().unwrap_or_default();
        if !eq.is_empty() && eq != last_eq {
            if groups.iter().any(|g| g.0 == eq) {
                return Err(SessionError::runtime(110, format!("{eq} already defined")));
            }
            groups.push((eq, Vec::new()));
        }
        last_eq = eq;
        let group = match groups.last_mut() {
            Some(g) if !eq.is_empty() => &mut g.1,
            _ => &mut ungrouped,
        };
        let name = name.clone();
        let name = name.unwrap_or_else(|| format!("_bs_{}", group.len() + 1));
        group.push((name, text));
    }
    // `_b e(N)` puts `e(N)` in `_eq2`, or after the last equation of a command that has several.
    let rest = match equations.last() {
        Some((n, _)) if groups.is_empty() => n + 1,
        _ => (groups.len() + 1).max(2),
    };
    let rest = format!("_eq{rest}");
    let alone = groups.is_empty() && !has_coefs;
    groups.push((if alone { "" } else { &rest }, ungrouped));
    for (eq, exprs) in groups {
        for (name, text) in exprs {
            let sep = if name.starts_with('_') { "" } else { "_" };
            let var = match eq {
                "" => name.clone(),
                _ if eq.len() + sep.len() + name.len() > 32 => {
                    let short: String = eq.chars().take(12).collect();
                    format!("{short}{sep}{name}")
                }
                _ => format!("{eq}{sep}{name}"),
            };
            stats.push(Stat {
                stripe: (eq.to_string(), name),
                var,
                source: StatSource::Expr(text.to_string()),
            });
        }
    }
    Ok(stats)
}

/// Calls the expressions without a name `<unnamed>_<number>`. No name may be there twice.
pub(super) fn name_expressions(items: &mut [ExpItem], unnamed: &str) -> Result<(), SessionError> {
    let mut names: Vec<(Option<String>, String)> = Vec::new();
    for item in items {
        let name = match item {
            ExpItem::Expr { eq: Some(eq), .. } if eq == "_b" => {
                return Err(SessionError::runtime(7, "_b is no name of an equation"));
            }
            ExpItem::Expr { eq, name, .. } => {
                let place = 1 + names.iter().filter(|other| other.0 == *eq).count();
                let name = name.get_or_insert_with(|| format!("{unnamed}_{place}"));
                (eq.clone(), name.clone())
            }
            // No equation of an expression has such a name.
            ExpItem::Blanket { se, eq } => (Some(format!("all {se}")), format!("{eq:?}")),
        };
        if names.contains(&name) {
            return Err(SessionError::runtime(110, "a name is already defined"));
        }
        names.push(name);
    }
    Ok(())
}

/// The number and the label of the equation of each leading `_b` / `_se` statistic. The number goes
/// up wherever the name of the equation changes, so `[a]_b [a]_se` is one. An equation whose name is
/// not a Stata name (`/`, or the outcomes `1`, `2`, ... of `mlogit`) is labelled `_eq<number>`.
fn coefficient_equations(stats: &[Stat]) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    let mut last = None;
    for stat in stats {
        if matches!(stat.source, StatSource::Expr(_)) {
            break;
        }
        let eq = stat.stripe.0.as_str();
        let number = out.last().map_or(0, |e| e.0) + usize::from(last != Some(eq));
        last = Some(eq);
        let named = eq.is_empty() || crate::commands::is_valid_stata_name_syntax(eq);
        let label = if named {
            eq.to_string()
        } else {
            format!("_eq{number}")
        };
        out.push((number, label));
    }
    out
}

/// The `e(b)` column stripes of the statistics. `Stat::stripe` keeps the command's own stripe of a
/// coefficient (needed to look it up again); with other statistics next to it, the coefficients of
/// a command without equation names form the equation `b`, `se`, or `_eq1`.
pub(crate) fn posted_stripes(stats: &[Stat]) -> Vec<(String, String)> {
    let any = |f: fn(&StatSource) -> bool| stats.iter().any(|s| f(&s.source));
    let has_se = any(|s| matches!(s, StatSource::Se(_)));
    let has_expr = any(|s| matches!(s, StatSource::Expr(_)));
    let equations = coefficient_equations(stats);
    let stripe = |(j, s): (usize, &Stat)| {
        let (eq, name) = &s.stripe;
        let eq = match &s.source {
            StatSource::Se(_) if eq.is_empty() => "se".to_string(),
            StatSource::Se(_) => format!("{}_se", equations[j].1),
            StatSource::Coef(_) if eq.is_empty() && has_se => "b".to_string(),
            StatSource::Coef(_) if eq.is_empty() && has_expr => "_eq1".to_string(),
            _ => eq.clone(),
        };
        (eq, name.clone())
    };
    stats.iter().enumerate().map(stripe).collect()
}

/// The coefficients that `_b`, `_se`, `[eq]_b` or `[eq]_se` stands for. The equation is given by
/// its name, its number (`#2`), or as `_` where it has no name.
fn blanket_stats(
    session: &StataSession,
    se: bool,
    wanted: Option<&str>,
) -> Result<Vec<Stat>, SessionError> {
    let b = session.e_returns().get_matrix("b");
    let b = b.ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    if se && session.e_returns().get_matrix("V").is_none() {
        return Err(SessionError::runtime(111, "_se not found"));
    }
    let mut names: Vec<&str> = Vec::new();
    for (eq, _) in &b.col_stripes {
        if !names.contains(&eq.as_str()) {
            names.push(eq);
        }
    }
    let find = |text: &str| match text.strip_prefix('#') {
        Some(number) => {
            let place = number.trim().parse::<usize>().ok()?.checked_sub(1)?;
            names.get(place).copied()
        }
        None if text == "_" => names.iter().find(|name| name.is_empty()).copied(),
        None => names.iter().find(|name| **name == text).copied(),
    };
    let wanted =
        match wanted {
            None => None,
            Some("") => return Err(SessionError::runtime(303, "equation not found")),
            Some(text)
                if (text.strip_prefix('#'))
                    .is_some_and(|number| number.trim_start().starts_with(['+', '-'])) =>
            {
                return Err(SessionError::runtime(198, format!("{text} invalid name")));
            }
            Some(text) => Some(find(text).ok_or_else(|| {
                SessionError::runtime(111, format!("equation [{text}] not found"))
            })?),
        };
    let prefix = if se { "_se" } else { "_b" };
    // Of columns apart from one another with the same equation, Stata takes the first ones.
    let in_equation = |(_, (eq, _)): &(usize, &(String, String))| wanted.is_none_or(|n| n == eq);
    let columns = b.col_stripes.iter().enumerate();
    let columns = columns.skip_while(|column| !in_equation(column));
    let columns = columns.take_while(in_equation);
    let stat = |(j, (eq, term)): (usize, &(String, String))| Stat {
        stripe: (eq.clone(), term.clone()),
        var: coef_var_name(prefix, eq, term),
        source: if se {
            StatSource::Se(j)
        } else {
            StatSource::Coef(j)
        },
    };
    Ok(columns.map(stat).collect())
}

/// Black-box Stata 19.5: `[eq]_b` counts as `_b` where the model has no other equation, so its
/// results stay.
pub(super) fn drop_only_equation(session: &StataSession, items: &mut [ExpItem]) {
    let columns = session.e_returns().get_matrix("b").map_or(0, |b| b.cols);
    for item in items {
        if let ExpItem::Blanket { se, eq } = item
            && blanket_stats(session, *se, eq.as_deref()).is_ok_and(|all| all.len() == columns)
        {
            *eq = None;
        }
    }
}

/// Strip Stata `b.` / `o.` / `bn.` omission/base markers from a term stripe for matching
/// across resamples/windows (e.g. `2o.g` matches `2.g`, while absent level `3.g` never matches).
fn normalize_stripe_term(term: &str) -> String {
    term.split('#')
        .map(|part| {
            if let Some((prefix, var)) = part.split_once('.') {
                let cleaned: String = prefix
                    .chars()
                    .filter(|c| !matches!(c, 'b' | 'B' | 'o' | 'O' | 'n' | 'N'))
                    .collect();
                if cleaned.is_empty() {
                    var.to_string()
                } else {
                    format!("{cleaned}.{var}")
                }
            } else {
                part.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("#")
}

fn find_stripe_col(
    mat: &crate::session::StataMatrix,
    stripe: &(String, String),
    fallback_idx: usize,
) -> Option<usize> {
    if mat.col_stripes.is_empty() {
        return (fallback_idx < mat.cols).then_some(fallback_idx);
    }
    if let Some(pos) = mat.col_stripes.iter().position(|s| s == stripe) {
        return Some(pos);
    }
    let norm = normalize_stripe_term(&stripe.1);
    mat.col_stripes
        .iter()
        .position(|(eq, term)| eq == &stripe.0 && normalize_stripe_term(term) == norm)
}

/// Evaluate every statistic on the current results (`NaN` for missing / failed ones).
pub(crate) fn evaluate_stats(session: &StataSession, stats: &[Stat]) -> Vec<f64> {
    let b = session.e_returns().get_matrix("b").cloned();
    let v = session.e_returns().get_matrix("V").cloned();
    stats
        .iter()
        .map(|s| match &s.source {
            StatSource::Coef(j) => b
                .as_ref()
                .and_then(|m| {
                    let col = find_stripe_col(m, &s.stripe, *j)?;
                    m.values.get(col)
                })
                .map_or(f64::NAN, cell_f64),
            StatSource::Se(j) => v
                .as_ref()
                .and_then(|m| {
                    let col = find_stripe_col(m, &s.stripe, *j)?;
                    m.values.get(col * m.cols + col)
                })
                .map_or(f64::NAN, |c| {
                    let var = cell_f64(c);
                    if var >= 0.0 { var.sqrt() } else { f64::NAN }
                }),
            StatSource::Expr(text) => match crate::runtime::expr::eval_scalar_expr(session, text) {
                Ok(StataScalar::Float(x)) if x.is_finite() => x,
                _ => f64::NAN,
            },
        })
        .collect()
}

/// Which coefficients the command leaves out: those with a zero in both `e(b)` and `e(V)`, but
/// never the means, totals and shares of commands that only describe the data.
pub(super) fn left_out(session: &StataSession) -> Option<Vec<bool>> {
    let cmd = session.e_returns().get_macro("cmd").unwrap_or_default();
    if ["mean", "total", "ratio", "proportion"].contains(&cmd) {
        return None;
    }
    let [b, v] = ["b", "V"].map(|name| session.e_returns().get_matrix(name));
    let (b, v) = b.zip(v)?;
    let zero = |m: &StataMatrix, at| m.values.get(at) == Some(&MatrixCell::Finite(0.0));
    let both = |j| zero(b, j) && zero(v, j * (v.cols + 1));
    Some((0..b.cols).map(both).collect())
}

/// Whether a repetition counts: not if it leaves out other coefficients than the first run did
/// (`first`). Then all its statistics are missing, also those that are not coefficients.
pub(super) fn leaves_out_the_same(session: &StataSession, first: &Option<Vec<bool>>) -> bool {
    let fitted = first.is_some() && session.e_returns().get_matrix("b").is_some();
    !fitted || left_out(session) == *first
}

/// Black-box Stata 19.5: `vce(bootstrap)` repeats the command with the terms of the first run. So
/// a repetition also counts if a level that the model leaves out has no drawn row.
fn lacks_only_omitted(
    session: &StataSession,
    names: &[(String, String)],
    first: &Option<Vec<bool>>,
) -> bool {
    let b = session.e_returns().get_matrix("b");
    let (Some(first), Some(now), Some(b)) = (first, left_out(session), b) else {
        return false;
    };
    // The kept terms in their order: a repeated term has two columns of one name, one of them kept.
    let kept = |names: &[(String, String)], out: &[bool]| -> Vec<_> {
        let kept = names.iter().zip(out).filter(|(_, out)| !**out);
        kept.map(|(s, _)| (s.0.clone(), normalize_stripe_term(&s.1)))
            .collect()
    };
    b.cols < first.len() && kept(names, first) == kept(&b.col_stripes, &now)
}

fn cell_f64(c: &MatrixCell) -> f64 {
    match c {
        MatrixCell::Finite(v) => *v,
        MatrixCell::Missing(_) => f64::NAN,
    }
}

fn to_cell(v: f64) -> MatrixCell {
    if v.is_finite() {
        MatrixCell::Finite(v)
    } else {
        MatrixCell::Missing(StataMissing::Dot)
    }
}

pub(super) fn row_matrix(
    stripes: &[(String, String)],
    row_name: &str,
    values: &[f64],
) -> StataMatrix {
    StataMatrix {
        rows: 1,
        cols: stripes.len(),
        row_stripes: vec![(String::new(), row_name.to_string())],
        col_stripes: stripes.to_vec(),
        values: values.iter().map(|&v| to_cell(v)).collect(),
        notes: Default::default(),
    }
}

/// `_pctile`-style percentile of sorted `x` (`p` in percent): `x[ceil(np)]`, or the average of
/// `x[np]` and `x[np+1]` when `np = n p / 100` is an integer.
fn pctile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let np = n as f64 * p / 100.0;
    let fl = np.floor();
    if np <= 0.0 {
        return sorted[0];
    }
    if (np - fl).abs() < 1e-12 * np.max(1.0) {
        let i = fl as usize;
        if i >= n {
            return sorted[n - 1];
        }
        if i == 0 {
            return sorted[0];
        }
        return (sorted[i - 1] + sorted[i]) / 2.0;
    }
    let i = np.ceil() as usize;
    sorted[i.min(n) - 1]
}

/// Parsed `saving(filename [, replace double every(#)])`.
#[derive(Debug, Clone, Default)]
pub(crate) struct SavingSpec {
    pub(crate) path: String,
    pub(crate) replace: bool,
    pub(crate) double: bool,
}

pub(crate) fn parse_saving(arg: &str) -> Result<SavingSpec, SessionError> {
    let (path, sub) = split_options(arg);
    let path = path.trim().trim_matches('"').to_string();
    if path.is_empty() {
        return Err(SessionError::syntax("saving() requires a filename"));
    }
    let mut spec = SavingSpec {
        path,
        ..SavingSpec::default()
    };
    for opt in parse_options(sub)? {
        match opt.name.to_ascii_lowercase().as_str() {
            "replace" => spec.replace = true,
            "double" => spec.double = true,
            "every" => {}
            other => {
                return Err(SessionError::runtime(
                    198,
                    format!("option {other} not allowed in saving()"),
                ));
            }
        }
    }
    Ok(spec)
}

/// Options of the `bootstrap` prefix.
#[derive(Debug, Clone, Default)]
struct BootstrapOptions {
    reps: usize,
    seed: Option<String>,
    design: SamplingDesign,
    size: Option<String>,
    level: f64,
    noisily: bool,
    display: DisplayOptions,
    mse: bool,
    saving: Option<SavingSpec>,
    reject: Option<String>,
    title: Option<String>,
    bca: bool,
    /// Weights of the command are allowed.
    force: bool,
    progress: bool,
    /// Draw from all rows, not only from those of the first run.
    nodrop: bool,
    /// Repetitions equal to the observed value count half in the bias correction.
    ties: bool,
    /// Keep the repetitions in `double`.
    double: bool,
    /// One of [`RATIOS`].
    ratio: Option<String>,
}

/// Options that the prefix hands to the command.
const RATIOS: &str = "or irr rrr hr shr tr:atio nohr coef";
/// Options that count as not given when they come again with nothing in the parentheses.
const LOOKS: &str = "cformat pformat sformat fvwrap fvwrapon";
/// Options without an argument, those that may be given twice, and those that need an argument.
const PLAIN_OPTIONS: &str = "bca tie:s mse notable table noh:eader h:eader nol:egend l:egend \
    v:erbose noi:sily trac:e nodrop drop nowarn warn force coefl:egend noci nopv:alues vsquish \
    base:levels allbase:levels doub:le dots ef:orm";
const REPEATED_OPTIONS: &str = "nodots noomit:ted noempty:cells nofvlab:el nolstretch";
const ARGUMENT_OPTIONS: &str = "r:eps si:ze ti:tle seed reject sa:ving group jackknifeopts dots \
    ef:orm cformat pformat sformat fvwrap fvwrapon";

fn parse_bootstrap_options(
    raw: &str,
    default_level: f64,
) -> Result<BootstrapOptions, SessionError> {
    let mut o = BootstrapOptions {
        reps: 50,
        level: default_level,
        progress: super::sorts::shows_progress(raw),
        ..BootstrapOptions::default()
    };
    let mut given = BTreeSet::new();
    let refuse = |what: &str| Err(SessionError::syntax(what));
    for opt in parse_options(raw)? {
        let word = opt.raw_name.as_str();
        if is_level_option(word) && opt.arg.is_some() {
            let twice = !given.insert("level".to_string());
            let thrice = twice && !given.insert("level()".to_string());
            if opt.arg.as_deref() != Some("") {
                let level = parse_level_option(opt.arg.as_deref())?;
                if thrice || twice && level != o.level {
                    // Stata computes some of the results at one level and some at the other.
                    return Err(SessionError::not_implemented("bootstrap with two level()"));
                }
                o.level = level;
            }
            continue;
        }
        let known = match &opt.arg {
            None => [PLAIN_OPTIONS, REPEATED_OPTIONS, RATIOS].join(" "),
            Some(_) => [ARGUMENT_OPTIONS, DESIGN_OPTIONS].join(" "),
        };
        let Some(name) = full_name(&known, word) else {
            return Err(SessionError::option_not_allowed(word));
        };
        let arg = opt.arg.as_deref().unwrap_or_default();
        // Black-box Stata 19.5: `dots()` is another option than `dots`, but `dots(2)` is both.
        let both_forms = opt.arg.is_some() && ["dots", "eform"].contains(&name.as_str());
        let mut twice = both_forms && !given.insert(format!("{name}()"));
        if name == "dots" && arg.parse() == Ok(0) {
            given.insert("nodots".to_string());
        } else if !both_forms || !arg.is_empty() {
            twice |= !given.insert(name.clone());
        }
        let repeats = full_name(REPEATED_OPTIONS, &name).is_some()
            || (arg.is_empty() && full_name(LOOKS, &name).is_some());
        if twice && !repeats {
            return refuse(&format!("option {name} given twice"));
        }
        match name.as_str() {
            _ if full_name(DESIGN_OPTIONS, &name).is_some() => {
                take_design_option(&name, arg, &mut o.design)?;
            }
            _ if full_name(RATIOS, &name).is_some() => o.ratio = Some(name),
            "reps" => {
                let reps = arg.parse::<f64>().ok();
                let reps = reps.filter(|n| *n >= 2.0 && n.is_finite() && n.fract() == 0.0);
                let invalid = || SessionError::syntax(format!("reps({arg}) invalid"));
                o.reps = reps.ok_or_else(invalid)? as usize;
            }
            "seed" => o.seed = Some(arg.to_string()).filter(|seed| !seed.is_empty()),
            // `size(_N)` is the default, also with clusters.
            "size" => o.size = Some(arg.to_string()).filter(|_| !["", "_N"].contains(&arg)),
            "reject" => o.reject = Some(arg.to_string()).filter(|exp| !exp.is_empty()),
            "title" => o.title = Some(arg.to_string()).filter(|title| !title.is_empty()),
            "saving" if arg.is_empty() => {}
            "saving" => o.saving = Some(parse_saving(arg)?),
            "eform" => o.display.eform |= opt.arg.is_none() || !arg.is_empty(),
            "notable" => o.display.notable = true,
            "noheader" => o.display.noheader = true,
            "noisily" => o.noisily = true,
            "nodrop" => o.nodrop = true,
            "double" => o.double = true,
            "ties" => o.ties = true,
            "mse" => o.mse = true,
            "bca" => o.bca = true,
            "force" => o.force = true,
            "group" if !arg.is_empty() => {
                return Err(SessionError::not_implemented("bootstrap, group()"));
            }
            "cformat" | "pformat" | "sformat" => {
                if !arg.is_empty() && !is_numeric_display_format(arg) {
                    return Err(SessionError::runtime(7, format!("invalid format {arg}")));
                }
            }
            "dots" | "fvwrap" if arg.is_empty() || arg.parse::<u32>().is_ok() => {}
            "fvwrapon" if ["", "word", "width"].contains(&arg) => {}
            "dots" | "fvwrap" | "fvwrapon" => return refuse(&format!("{name}({arg}) invalid")),
            // They change nothing but the look of the table.
            _ => {}
        }
    }
    let both = |name: &str| given.contains(name) && given.contains(&format!("no{name}"));
    let pairs = ["dots", "header", "table", "legend", "drop", "warn"];
    if pairs.into_iter().any(both) || (given.contains("noci") && given.contains("nopvalues")) {
        return refuse("an option and its opposite");
    }
    let ratios = given
        .iter()
        .filter(|name| full_name(RATIOS, name).is_some());
    if ratios.count() + usize::from(given.contains("eform")) > 1 {
        return refuse("only one of eform(), or, irr, ...");
    }
    if let Some(saving) = &mut o.saving {
        saving.double |= o.double;
        o.double = saving.double;
    }
    Ok(o)
}

/// Where `||` stands outside of parentheses and quotes.
pub(super) fn find_bars(text: &str) -> Option<usize> {
    let mut from = 0;
    loop {
        let at = from + find_top_level(&text[from..], '|')?;
        if text[at..].starts_with("||") {
            return Some(at);
        }
        from = at + 1;
    }
}

/// The commands that have options in every equation.
fn is_multilevel(name: &str) -> bool {
    const NAMES: &str = "mixed xtmixed xtmelogit xtmepoisson meqrlogit meqrpoisson meglm melogit \
        meprobit mecloglog meologit meoprobit mepoisson menbreg meintreg metobit mestreg";
    full_name(NAMES, name).is_some()
}

/// The options of the wrapped command `name args`.
pub(super) fn command_options(name: &str, args: &str) -> Vec<ParsedOption> {
    let mut rest = args;
    let mut opts = Vec::new();
    loop {
        let end = find_bars(rest).filter(|_| is_multilevel(name));
        let equation = &rest[..end.unwrap_or(rest.len())];
        opts.extend(parse_options(split_options(equation).1).unwrap_or_default());
        match end {
            Some(at) => rest = &rest[at + 2..],
            None => return opts,
        }
    }
}

/// What stands in front of the `weight` of `text` and behind it, by the `rest` without the weight. The
/// same text may stand in quotes in front of the weight.
fn around_weight<'a>(text: &'a str, rest: &str, weight: &str) -> Option<(&'a str, &'a str)> {
    let copies = text.match_indices(weight);
    let mut copies = copies.map(|(at, _)| (&text[..at], &text[at + weight.len()..]));
    copies.find(|(before, behind)| {
        let tail = rest.strip_prefix(before.trim_end()).map(str::trim_start);
        tail == Some(behind.trim_start())
    })
}

/// Puts `new` in the place of the weight `given` of `command`.
fn replace_weight(command: &mut String, given: &str, new: &str) {
    if let (rest, Some(weight)) = extract_raw_weight_clause(command)
        && weight == given
        && let Some((before, behind)) = around_weight(command, &rest, given)
    {
        *command = format!("{before}{new}{behind}");
    }
}

/// Takes the weight out of a command or an expression list. Black-box Stata 19.5: only `if` and `in`
/// may stand behind it. So `if~x` is a condition there, not a short name of `if_x`, and `in*` or
/// `if_x` is an error.
pub(super) fn split_weight(text: &str) -> Result<(String, Option<String>), SessionError> {
    let (rest, Some(weight)) = extract_raw_weight_clause(text) else {
        return Ok((text.to_string(), None));
    };
    let (before, behind) = around_weight(text, &rest, &weight).unwrap_or((&rest, ""));
    let (before, behind) = (before.trim_end(), behind.trim_start());
    let next = behind.chars().nth(2).unwrap_or(' ');
    let is_condition = match behind.get(..2) {
        Some("if") => next.is_whitespace() || "([\"`!~-".contains(next),
        Some("in") => next.is_whitespace(),
        _ => behind.is_empty(),
    };
    if !is_condition {
        return Err(SessionError::syntax("a weight in front of a list"));
    }
    // Without the weight, `if~x` would be a name again.
    let rest = match behind.strip_prefix("if~") {
        Some(condition) => format!("{before} if ~{condition}"),
        None => rest,
    };
    Ok((rest, Some(weight)))
}

/// Whether a jackknife run that counts `n` observations has used the `expected` ones. Black-box
/// Stata 19.5: `pweight`s and `iweight`s grow in the runs, and there the numbers are only nearly equal.
pub(super) fn counts_all(weight: Option<WeightKind>, n: f64, expected: f64) -> bool {
    match weight {
        Some(WeightKind::Probability | WeightKind::Importance) => {
            (n - expected).abs() / (expected.abs() + 1.0) <= 1e-5
        }
        _ => n == expected,
    }
}

/// Black-box Stata 19.5: `if` / `in` of the command belong to the prefix. They pick the
/// observations to resample from, once; the replications run the command without them.
pub(super) fn take_condition(
    command: &mut String,
    prefix_if: &mut Option<String>,
    prefix_in: &mut Option<InRange>,
) -> Result<(), SessionError> {
    let (name, Some(args)) = split_bootstrap_command(command) else {
        return Ok(());
    };
    // Of a multilevel command, the condition of its first equation that has one
    let (mut start, mut found) = (0, None);
    loop {
        let bars = find_bars(&args[start..]).filter(|_| is_multilevel(&name));
        let end = bars.map_or(args.len(), |at| start + at);
        let (main, cmd_opts) = split_options(&args[start..end]);
        let (main, weight) = split_weight(main)?;
        let Ok((mut main, cmd_if, cmd_in)) = extract_if_in(&main) else {
            return Ok(());
        };
        if let Some(weight) = weight {
            main = format!("{} {weight}", main.trim_end());
        }
        if cmd_if.is_some() || cmd_in.is_some() {
            if found.is_some() {
                return Err(SessionError::syntax("if/in may be specified only once"));
            }
            found = Some((start, end, main, cmd_opts, cmd_if, cmd_in));
        }
        match bars {
            Some(_) => start = end + 2,
            None => break,
        }
    }
    let Some((start, end, main, cmd_opts, cmd_if, cmd_in)) = found else {
        return Ok(());
    };
    if (prefix_if.is_some() && cmd_if.is_some()) || (prefix_in.is_some() && cmd_in.is_some()) {
        return Err(SessionError::syntax(
            "if/in may not be specified on both the prefix and the command",
        ));
    }
    let comma = if cmd_opts.trim().is_empty() { "" } else { "," };
    let before = &command[..command.len() - args.len() + start];
    let after = &args[end..];
    let blank = if after.is_empty() { "" } else { " " };
    *command = format!(
        "{} {main}{comma}{cmd_opts}{blank}{after}",
        before.trim_end()
    );
    *prefix_if = prefix_if.take().or(cmd_if);
    *prefix_in = prefix_in.take().or(cmd_in);
    Ok(())
}

/// Add `condition` to the (first equation of the) command, in front of its options, and `option` to
/// the options at its end.
fn add_to_command(command: &mut String, condition: &str, option: Option<&str>) {
    command.truncate(command.trim_end().len());
    let (mut name, args) = split_bootstrap_command(command);
    let mut args = args.unwrap_or(command);
    // The condition of `stepwise` is that of its command.
    if let ("stepwise", None, Some((_, inner))) = (name.as_str(), option, args.split_once(':')) {
        let (inner_name, inner) = split_bootstrap_command(inner);
        (name, args) = (inner_name, inner.unwrap_or(""));
    }
    let start = command.len() - args.len();
    let bars = |text: &str| find_bars(text).filter(|_| is_multilevel(&name));
    let first = &args[..bars(args).unwrap_or(args.len())];
    let first = &first[..find_top_level(first, ',').unwrap_or(first.len())];
    let at = start + first.trim_end().len();
    let mut last = args;
    while let Some(at) = bars(last) {
        last = &last[at + 2..];
    }
    let comma = if find_top_level(last, ',').is_some() {
        ""
    } else {
        ","
    };
    let option = option.map(|option| format!("{comma} {option}"));
    command.push_str(&option.unwrap_or_default());
    command.insert_str(at, condition);
}

/// The rows of the condition of a prefix, which is read like that of any other command.
pub(super) fn condition_rows(
    session: &StataSession,
    only_if: Option<&str>,
    only_in: Option<&InRange>,
) -> Result<Vec<bool>, SessionError> {
    let read = only_if.map(|text| rewrite_row_expression(session, text));
    eval_row_mask(session, read.transpose()?.as_deref(), only_in)
}

/// The weight of each row. An element of a matrix as in `[iw = el(M, g, 1)]` is that of the row.
fn weight_values(session: &StataSession, weight: &str) -> Result<Vec<StataNum>, SessionError> {
    eval_numeric(session, &rewrite_row_expression(session, weight)?)
}

/// Black-box Stata 19.5: when the prefix has no `level(#)`, an explicit `level(#)` on the wrapped
/// command (e.g. `bootstrap, reps(10): regress y x, level(95)`) sets the confidence level even when
/// `set level` differs from 95. Given on both sides, the one that differs from `c(level)` counts;
/// r(198) if both do and they differ from each other.
pub(super) fn joint_level(
    default: f64,
    prefix: f64,
    cmd_opts: &[ParsedOption],
) -> Result<f64, SessionError> {
    let mut joint = prefix;
    for co in cmd_opts {
        if is_level_option(&co.name.to_ascii_lowercase())
            && let Ok(level) = parse_level_option(co.arg.as_deref())
        {
            if joint == default {
                joint = level;
            } else if level != default && level != joint {
                return Err(SessionError::syntax("level() specified twice"));
            }
        }
    }
    Ok(joint)
}

/// The base outcome could differ between replications, so it has to be named.
pub(super) fn check_base_outcome(name: &str, opts: &[ParsedOption]) -> Result<(), SessionError> {
    let is_base = |o: &ParsedOption| o.arg.is_some() && "baseoutcome".starts_with(&o.raw_name);
    if matches!(name, "mlog" | "mlogi" | "mlogit" | "mprobit") && !opts.iter().any(is_base) {
        return Err(SessionError::syntax("option baseoutcome() required"));
    }
    Ok(())
}

/// The clusters that the wrapped command `name args` hands to the prefix. Black-box Stata 19.5:
/// one variable in `cluster()`, or plain names in `vce(cluster ...)`. Anything else there concerns
/// the command only, and an option with nothing in its parentheses is none. Of a command with `||`
/// the prefix reads nothing but the `vce()` of the multilevel commands. Both options together, or
/// one of them twice, are refused.
pub(super) fn command_cluster(
    ds: &StataDataset,
    name: &str,
    args: &str,
    opts: &[ParsedOption],
) -> Result<Option<Vec<String>>, SessionError> {
    let multilevel = is_multilevel(name);
    let bars = find_bars(if multilevel {
        args
    } else {
        split_options(args).0
    })
    .is_some();
    if bars && !multilevel {
        return Ok(None);
    }
    let is_cluster = |name: &str| name.len() >= 2 && "cluster".starts_with(name);
    let one = |name: &str| {
        let vars = resolve_varlist_repeats(ds, name).ok()?;
        (vars.len() == 1).then_some(vars)
    };
    let arg = |o: &ParsedOption| o.arg.clone().unwrap_or_default();
    let with_arg = opts.iter().filter(|o| o.arg.is_some());
    let (mut vce, mut cluster): (Vec<_>, Vec<_>) = with_arg
        .filter(|o| o.raw_name == "vce" || (is_cluster(&o.raw_name) && !bars))
        .partition(|o| o.raw_name == "vce");
    let twice = vce.len() > 1 || cluster.len() > 1;
    vce.retain(|o| o.is_given());
    cluster.retain(|o| !arg(o).is_empty());
    let asks = |o: &&ParsedOption| arg(o).split_whitespace().next().is_some_and(is_cluster);
    match (&cluster[..], &vce[..]) {
        (&[], vce) if !vce.iter().any(asks) => Ok(None),
        (&[cluster], &[]) if !twice => Ok(one(&arg(cluster))),
        (&[], &[vce]) if !twice => {
            let plain = |word: &&str| !word.contains(['*', '?', '~', '-']);
            let arg = arg(vce);
            let words = arg.split_whitespace().skip(1);
            let vars = words.map(|word| Some(word).filter(plain).and_then(one));
            let vars = vars.collect::<Option<Vec<_>>>().map(|vars| vars.concat());
            Ok(vars.filter(|vars| !vars.is_empty()))
        }
        _ => Err(SessionError::runtime(
            199,
            "cluster() and vce() of the command together, or one of them twice; name the clusters \
             once, in cluster() of the prefix",
        )),
    }
}

/// One use of `bootstrap`, as a prefix or through the `vce(bootstrap ...)` option of a command.
pub(crate) struct BootstrapCall {
    /// What stands in front of the colon.
    head: String,
    command: String,
    /// `e(cmdline)`.
    cmdline: String,
    /// The full name of the command in the option form.
    vce: Option<String>,
    /// The panel variable of `xt` commands, `clogit` and `stset` data with `id()` in the option
    /// form. Whole panels are drawn, and every drawn copy gets a value of its own.
    panel: Option<String>,
}

/// The commands whose `vce(bootstrap ...)` leaves in Stata 19.5 what the prefix leaves (measured one
/// by one), with a colon after their shortest abbreviations. Of the others, some refuse the option
/// (`qreg`, `rreg`, `mixed`, `sureg`), and some post more or other names than under the prefix
/// (`teffects`, `tnbreg`, `heckprobit`, `sem`, `gmm`). `xtnbreg` is measured with `fe` only.
const VCE_COMMANDS: &str = "areg biprobit clog:it cloglog etreg:ress fracreg glm gnbreg heckman \
    intreg ivprobit ivregress logistic logi:t mean mlog:it mprobit nbreg nl olo:git opr:obit \
    poisson prob:it reg:ress stcox streg tob:it total truncreg xtivreg xtlogit xtnbreg xtpoisson \
    xtprobit xtreg xttobit zinb zip";

/// The bootstrap that `vce(bootstrap ...)` among the options of `word rest` asks for. `typed` is
/// `rest` as the user wrote it.
pub(crate) fn vce_bootstrap(
    session: &StataSession,
    word: &str,
    rest: &str,
    typed: &str,
) -> Result<Option<BootstrapCall>, SessionError> {
    if !rest.contains("vce") {
        return Ok(None);
    }
    let Some(name) = full_name(VCE_COMMANDS, word) else {
        return Ok(None);
    };
    let (main, opts) = split_options(rest);
    let (vce, others): (Vec<_>, Vec<_>) = split_option_tokens(opts)
        .into_iter()
        .partition(|o| o.name == "vce" && o.arg.is_some());
    let asked = vce.iter().find_map(|o| {
        let (kind, options) = split_options(o.arg.as_deref().unwrap_or_default());
        let kind = kind.trim();
        let word = kind.split_whitespace().next().unwrap_or_default();
        let is_bootstrap =
            matches!(word, "bs" | "bstrap") || (word.len() >= 4 && "bootstrap".starts_with(word));
        is_bootstrap.then(|| (kind[word.len()..].trim(), options.trim()))
    });
    let fe = others.iter().any(|o| o.raw == "fe");
    let Some((exp_list, options)) = asked.filter(|_| fe || name != "xtnbreg") else {
        return Ok(None);
    };
    let robust = |o: &OptionToken| !o.raw.is_empty() && "robust".starts_with(&o.raw);
    if vce.len() > 1 || others.iter().any(robust) {
        return Err(SessionError::syntax("vce(bootstrap) beside another vce()"));
    }
    let options_given = split_option_tokens(options);
    let given = |name: &str| options_given.iter().any(|o| o.raw == name);
    if !exp_list.is_empty() || given("nodrop") {
        let form = format!("vce(bootstrap {exp_list}, {options})");
        return Err(SessionError::not_implemented(form));
    }
    if !given("force") && matches!(extract_weight_clause(main), Ok((_, Some(_)))) {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let ds = session.dataset();
    let base = |var: &StataVariable| ds.characteristic(&var.name, "_fv_base");
    let by_count = |var| base(var).is_some_and(|base| base.starts_with("freq"));
    let by_name = main.to_ascii_lowercase().matches("b(freq").count();
    let counted = by_name > 0 || ds.variables().iter().any(by_count);
    // Black-box Stata 19.5: two of these count the levels in other rows than without `vce()`, the
    // others choose the base anew in every repetition, and so does an equation in an option.
    let other_rule = "fracreg heckman ivregress truncreg xtivreg";
    let other_rule = other_rule.split(' ').any(|other| other == name);
    static FACTOR: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"#|[\w)]\.[A-Za-z_(]").expect("a fixed pattern"));
    let refused = counted && (other_rule || others.iter().any(|o| FACTOR.is_match(&o.raw)));
    // Black-box Stata 19.5: `ib(FREQ).g` is r(111).
    if refused || by_name > main.replace("B(", "b(").matches("b(freq").count() {
        let form = format!("{name}, vce(bootstrap) with the most frequent level as the base");
        return Err(SessionError::not_implemented(form));
    }
    let survival = matches!(name.as_str(), "stcox" | "streg");
    let st = |key: &str| {
        let value = ds.characteristic("_dta", key)?;
        (survival && !value.is_empty()).then(|| value.to_string())
    };
    if st("st_wt").is_some() {
        return Err(SessionError::syntax("vce(bootstrap) with stset weights"));
    }
    let one = |arg: &str| {
        let vars = resolve_varlist_repeats(ds, arg).ok()?;
        <[String; 1]>::try_from(vars).ok().map(|[var]| var)
    };
    let named = |full: &str, min: usize| {
        let given = |o: &&OptionToken| o.name.len() >= min && full.starts_with(&o.name);
        others.iter().find(given)?.arg.as_deref().and_then(one)
    };
    let panel = if name == "clogit" {
        named("group", 2).or_else(|| named("strata", 2))
    } else if name.starts_with("xt") {
        named("i", 1).or_else(|| ds.ts_panel().map(str::to_string))
    } else {
        st("st_id")
    };
    let panel_var = panel.as_ref().and_then(|name| ds.variable(name));
    if name == "clogit" && panel_var.is_some_and(|var| var.storage_type().is_string()) {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let mut command = format!("{name} {}", main.trim());
    if !others.is_empty() {
        let raw: Vec<&str> = others.iter().map(|o| o.raw.as_str()).collect();
        command.push_str(&format!(", {}", raw.join(" ")));
    }
    Ok(Some(BootstrapCall {
        head: format!(", {options}"),
        command,
        cmdline: format!("{name} {}", typed.trim()),
        vce: Some(name),
        panel,
    }))
}

/// Functions that give a row the same value each time, whatever the order of the rows is.
const ROW_FUNCTIONS: &str = "abbrev abs acos acosh asin asinh atan atan2 atanh autocode binorm \
    binormal ceil char chi2 chi2tail clip clock cofd colnumb colsof comb cond cos cosh daily date \
    day daysinmonth det diag0cnt dofC dofc dofm dofq dofw dofy dow doy el exp F Fden float floor \
    fprob Ftail halfyear hh index inlist inrange int invchi2 invchi2tail invF invFtail invlogit \
    invnchi2 invnchi2tail invnorm invnormal invt invttail irecode isleapyear issymmetric itrim \
    length ln lngamma lnnormal lnnormalden log log10 logit lower ltrim matmissing max mdy mi min \
    missing mm mod mofd month monthly mreldif nchi2 nchi2tail normal normalden normd normprob \
    plural proper qofd quarter quarterly real regexm regexr reldif round rownumb rowsof rtrim \
    scalar sign sin sinh sqrt ss string stritrim strlen strlower strltrim strmatch strofreal \
    strpos strproper strreverse strrpos strrtrim strtoname strtrim strupper subinstr subinword \
    substr t tan tanh tC tc td tin tm tprob tq trace trim trunc ttail tw twithin uchar upper \
    ustrlen ustrregexm ustrregexra ustrregexrf ustrreverse usubstr week wofd word wordcount year \
    ym yofd yq";

/// What reads another row than its own.
const ROW_ORDER: &str = r"\[|\b_n\b|\bsum\s*\(";

/// Whether a condition, as the user wrote it, may pick other rows when it is read again. Black-box
/// Stata 19.5: the `vce(bootstrap)` forms do that after they cleared the stored results, and some
/// sort the data first (`sorts`). Of the values of `c()`, these are the same then.
pub(super) fn may_change(condition: &str, sorts: bool) -> bool {
    static PARTS: LazyLock<Regex> = LazyLock::new(|| {
        let order = ROW_ORDER;
        let stored = r"\b_(?:b|coef|se|rc)\b";
        let number = r"(?:eps|max|min|smallest)(?:byte|int|long|float|double)|max_\w+|sysdir_\w+";
        let setting = "N|level|matsize|maxvar|stata_version|userversion|alpha|ALPHA|Mons|Months\
            |Wdays|Weekdays|bit|byteorder|console|dirsep|edition|edition_real|hostname\
            |machine_type|mode|os|osdtl|pwd|tmpdir|username|MP|SE";
        let setting = format!(r"\bc\s*\(\s*(?:pi|{number}|{setting})\s*\)");
        let parts = format!(r"{setting}|({order})|({stored})|(\w+)\s*\(");
        Regex::new(&parts).expect("a fixed pattern")
    });
    PARTS.captures_iter(&outside_quotes(condition)).any(|part| {
        let listed = |call: &str| ROW_FUNCTIONS.split_whitespace().any(|f| f == call);
        let other_call = part.get(3).is_some_and(|call| !listed(call.as_str()));
        (sorts && part.get(1).is_some()) || part.get(2).is_some() || other_call
    })
}

/// Whether `weight` may give the rows of `data` other values when they stand in another order.
fn depends_on_order(
    session: &mut StataSession,
    data: &StataDataset,
    weight: &str,
) -> Result<bool, SessionError> {
    let order = regex::Regex::new(ROW_ORDER).expect("a fixed pattern");
    let own_row = || parse_expr(weight).is_ok_and(|weight| reads_own_row(&weight));
    if order.is_match(&outside_quotes(weight)) && !own_row() {
        return Ok(true);
    }
    if !may_change(weight, true) {
        return Ok(false);
    }
    // With a function that is not in the list, such as `runiform()` or `r()`, the values decide.
    session.set_dataset(data.clone());
    let read = weight_values(session, weight)?;
    let backward = (0..data.n_obs()).rev().collect();
    session.set_dataset(data.select_rows_when_read(backward)?);
    let backward = weight_values(session, weight);
    Ok(!backward.is_ok_and(|backward| backward.iter().rev().eq(&read)))
}

/// Whether `expr` reads no other row than its own and nothing that a run changes. An element of a stored
/// matrix such as `M[1,2]` or `M[g,1]` is no subscript of a variable.
fn reads_own_row(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) => true,
        // Black-box Stata 19.5: `_rc` is 0 in the runs, whatever it was before.
        Expr::Ident(name) => !matches!(name.as_str(), "_n" | "_rc"),
        Expr::Call { name, args } if ROW_FUNCTIONS.split_whitespace().any(|f| f == name) => {
            args.iter().all(reads_own_row)
        }
        Expr::Call { args, .. } => match args.as_slice() {
            // A matrix element: the name, both subscripts as text, and both as expressions. One of
            // `e(b)` or `r(table)` belongs to the command that ran last.
            [Expr::Coef(matrix), Expr::Str(_), Expr::Str(_), indices @ ..] => {
                !matrix.contains('(') && indices.len() == 2 && indices.iter().all(reads_own_row)
            }
            _ => false,
        },
        Expr::Unary { expr, .. } => reads_own_row(expr),
        Expr::Binary { left, right, .. } => reads_own_row(left) && reads_own_row(right),
        Expr::Coef(_) | Expr::TsVar { .. } | Expr::Subscript { .. } => false,
    }
}

/// `text` without what stands in quotes, plain or compound.
fn outside_quotes(text: &str) -> String {
    let (mut compound, mut plain, mut rest) = (0, false, text);
    let mut outside = String::new();
    while let Some(c) = rest.chars().next() {
        let mut width = c.len_utf8();
        if !plain && rest.starts_with("`\"") {
            (compound, width) = (compound + 1, 2);
        } else if compound > 0 {
            if rest.starts_with("\"'") {
                (compound, width) = (compound - 1, 2);
            }
        } else if c == '"' {
            plain = !plain;
        } else if !plain {
            outside.push(c);
        }
        rest = &rest[width..];
    }
    outside
}

/// The base levels of every factor variable among the terms of `e(b)`, also of its lags (`2bL.g`).
fn base_levels(names: &[(String, String)]) -> BTreeMap<&str, BTreeSet<&str>> {
    let atoms = names.iter().flat_map(|(_, term)| term.split('#'));
    let mut bases = BTreeMap::new();
    for (level, var) in atoms.filter_map(|atom| atom.split_once('.')) {
        if let Some((level, lag)) = level.split_once('b')
            && (lag.is_empty() || lag.starts_with(['L', 'F', 'D', 'S']))
        {
            bases.entry(var).or_insert_with(BTreeSet::new).insert(level);
        }
    }
    bases
}

/// The commands whose `e(N)` is the number of rows with importance weights too, as `e(cmd)` names them
const COUNTS_ROWS: &[&str] = &[
    "cloglog", "fracreg", "glm", "heckman", "intreg", "ivprobit", "logistic", "logit", "mlogit",
    "mprobit", "nbreg", "ologit", "oprobit", "poisson", "probit", "qreg", "tnbreg", "tobit",
    "truncreg", "zip",
];

/// Whether a variable of `text` has a lag, lead, difference or seasonal difference: `L.x`, `iL2.x`,
/// `LD.x` or `L(1/2).x`.
fn has_lags(text: &str) -> bool {
    static LAG: LazyLock<Regex> = LazyLock::new(|| {
        // `co`, `ibn`, `ib2`, `2bn`, `ib(first)` ...
        let factor = r"(?:[ic]?o?|i?bn|i?o?b?(?:#?\d+|\([^()]*\))(?:bn?|o)?)";
        let lag = r"(?:[lfds]\d*)*[lfds](?:\d*|\([^()]*\))\.[\p{L}_(]";
        Regex::new(&format!(r"(?i)(?:^|\W){factor}{lag}")).expect("a fixed pattern")
    });
    text.contains('.') && LAG.is_match(&outside_quotes(text))
}

/// Commands whose table `bootstrap _b, eform` shows as in Stata; others refuse the option there or
/// show ratios for other equations.
const SHOWS_EFORM: [&str; 14] = [
    "regress",
    "logit",
    "probit",
    "cloglog",
    "mlogit",
    "ologit",
    "oprobit",
    "poisson",
    "nbreg",
    "clogit",
    "fracreg",
    "glm",
    "tobit",
    "ivregress",
];

/// Execute the `bootstrap [exp_list] [, options] : command` prefix. `run` executes one command
/// line in the caller's runtime context.
pub fn exec_bootstrap(
    session: &mut StataSession,
    rest: &str,
    run: &Repeat<'_>,
) -> Result<(), SessionError> {
    let colon = find_top_level(rest, ':').ok_or_else(|| {
        SessionError::syntax("bootstrap requires a command after the `:` separator")
    })?;
    let command = rest[colon + 1..].trim().to_string();
    if command.is_empty() {
        return Err(SessionError::syntax("bootstrap requires a command"));
    }
    let call = BootstrapCall {
        head: rest[..colon].to_string(),
        command,
        cmdline: format!("bootstrap {}", rest.trim()),
        vce: None,
        panel: None,
    };
    run_bootstrap(session, call, run)
}

/// Run a bootstrap and post its results.
pub(crate) fn run_bootstrap(
    session: &mut StataSession,
    call: BootstrapCall,
    run: &Repeat<'_>,
) -> Result<(), SessionError> {
    let mut sorted = None;
    let result = bootstrap_and_post(session, call, run, &mut sorted);
    if let Some(sorted) = sorted {
        sorted.finish(session);
    }
    result
}

/// Numbers that are equal only if they are the same, missing values too.
pub(super) fn bits(numbers: impl Iterator<Item = f64>) -> Vec<u64> {
    numbers.map(f64::to_bits).collect()
}

pub(super) fn from_bits(bits: Vec<u64>) -> Vec<f64> {
    bits.into_iter().map(f64::from_bits).collect()
}

/// The rows of data that a bootstrap has put in the order of panels and times.
struct SortedRows {
    /// Where the rows stood, unless they were in order.
    places: Option<Vec<usize>>,
    /// What the data were sorted by.
    keys: Vec<String>,
    /// The numbers behind `sort` before that.
    numbers: SortStream,
    after: SortedAfter,
}

/// What is left of the order when the command has ended.
#[derive(Clone, Copy, PartialEq)]
enum SortedAfter {
    /// The command never came to the sort.
    Never,
    /// The rows go back.
    Undone,
    /// The rows stay, but the data are not marked as sorted.
    Unmarked,
    Sorted,
}

impl SortedRows {
    /// Sorts the data like the command `sort`.
    fn new(session: &mut StataSession, names: &[String], after: SortedAfter) -> Self {
        let numbers = session.sort_stream();
        let data = session.dataset();
        let keys: Vec<String> = data.sort_keys().to_vec();
        let columns = names.iter().filter_map(|name| data.variable_index(name));
        let columns: Vec<usize> = columns.collect();
        let places = session.sort_order(&columns, 0, data.n_obs(), false);
        let sorted = Self {
            places,
            keys,
            numbers,
            after,
        };
        if let Some(places) = &sorted.places {
            Self::permute(session, places);
        }
        session.dataset_mut().set_sort_keys(names.to_vec());
        sorted
    }

    fn permute(session: &mut StataSession, places: &[usize]) {
        let threads = session.processors();
        let data = session.dataset_mut();
        data.permute_rows_unchecked_with_threads(places, threads);
    }

    /// Puts the rows back.
    fn undo(self, session: &mut StataSession) {
        if let Some(places) = &self.places {
            let mut back = vec![0; places.len()];
            for (row, &place) in places.iter().enumerate() {
                back[place] = row;
            }
            Self::permute(session, &back);
        }
        session.dataset_mut().set_sort_keys(self.keys);
    }

    /// The command has ended.
    fn finish(self, session: &mut StataSession) {
        match self.after {
            SortedAfter::Never => {
                session.set_sort_stream(self.numbers);
                self.undo(session);
            }
            SortedAfter::Undone => self.undo(session),
            SortedAfter::Unmarked => session.dataset_mut().set_sort_keys(Vec::new()),
            SortedAfter::Sorted => {}
        }
        session.refresh_estimation_sample();
    }
}

/// Whether `regress` can read the variables, the rows and the weight of a command that has failed.
fn has_rows_to_fit(session: &mut StataSession, command: &str, run: &Repeat<'_>) -> bool {
    let (_, args) = split_bootstrap_command(command);
    let args = args.unwrap_or_default();
    let main = &args[..find_top_level(args, ',').unwrap_or(args.len())];
    let returned = session.r_returns().clone();
    let etable = session.displayed_etable().cloned();
    let earlier = session.take_estimation_snapshot();
    let output = session.output_enabled();
    session.set_output_enabled(false);
    let fit = run(session, &format!("regress {main}"));
    session.set_output_enabled(output);
    session.restore_estimation_snapshot(earlier);
    *session.r_returns_mut() = returned;
    session.set_displayed_etable(etable);
    fit.is_ok()
}

/// [`run_bootstrap`], but for what is left of the order of the rows, `rows_sorted`.
fn bootstrap_and_post(
    session: &mut StataSession,
    call: BootstrapCall,
    run: &Repeat<'_>,
    rows_sorted: &mut Option<SortedRows>,
) -> Result<(), SessionError> {
    let (mut command, vce, panel) = (call.command, call.vce, call.panel);
    let (exp_raw, opts_text) = split_options(&call.head);
    let (exp_text, mut prefix_if, mut prefix_in) = extract_if_in(exp_raw)?;
    take_condition(&mut command, &mut prefix_if, &mut prefix_in)?;
    // Black-box Stata 19.5: `[w=...]` is a frequency weight, whatever the command. One behind a comma,
    // as in `stepwise, pr(.1): regress y x [w=...]`, is no weight of the bootstrap.
    let mut weight = None;
    let args = split_bootstrap_command(&command).1.unwrap_or(&command);
    let main = &args[..find_top_level(args, ',').unwrap_or(args.len())];
    if let (_, Some(clause)) = extract_raw_weight_clause(main) {
        weight = extract_weight_clause_with_default(&clause, WeightKind::Frequency)?.1;
        if let Some(weight) = &weight {
            let full = format!("[{}= {}]", weight.kind.stata_name(), weight.expr);
            replace_weight(&mut command, &clause, &full);
        }
    }
    let default_level = crate::runtime::ado_spine::confidence_level(session);
    let mut opts = parse_bootstrap_options(opts_text, default_level)?;
    if weight.is_some() && !opts.force {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    // Black-box Stata 19.5: the command and the prefix ask for the same ratios. `nohr` of the command
    // stays, and `streg` then has no `tr` either.
    let (name, args) = split_bootstrap_command(&command);
    let options = command_options(&name, args.unwrap_or_default());
    let own = |o: &ParsedOption| full_name(RATIOS, &o.raw_name);
    let (nohr, own): (Vec<_>, Vec<_>) = options.iter().filter_map(own).partition(|o| o == "nohr");
    let differs = match &opts.ratio {
        Some(ratio) => own.iter().any(|other| other != ratio),
        None => opts.display.eform && (!own.is_empty() || name == "logistic"),
    };
    if differs {
        return Err(SessionError::syntax("only one of eform(), or, irr, ..."));
    }
    if let Some(ratio) = opts.ratio.as_deref().filter(|_| own.is_empty()) {
        let ratio = if ratio == "tratio" { "tr" } else { ratio };
        if nohr.is_empty() || !(ratio == "hr" || name == "streg") {
            add_to_command(&mut command, "", Some(ratio));
        }
    }
    // Black-box Stata 19.5: the first run reads all rows and the condition. The repetitions read it
    // only with `nodrop`.
    let mut condition = String::new();
    if let Some(text) = &prefix_if {
        condition = format!(" if {text}");
    }
    if let Some(range) = &prefix_in {
        let range = range.resolve(session.dataset().n_obs())?;
        condition += &format!(" in {}/{}", range.start() + 1, range.end() + 1);
    }
    let lagged = has_lags(&command);
    let mut first_command = command.clone();
    if !condition.is_empty() {
        add_to_command(&mut first_command, &condition, None);
    }
    if opts.nodrop {
        // Black-box Stata 19.5: its conditions stand behind the options of the command of `stepwise`.
        let (name, args) = split_bootstrap_command(&command);
        let inner = args.and_then(|args| args.split_once(':'));
        if name == "stepwise"
            && inner.is_some_and(|(_, inner)| find_top_level(inner, ',').is_some())
        {
            return Err(SessionError::syntax("invalid syntax"));
        }
        command = first_command.clone();
    }
    let (cmdname, cmd_args) = split_bootstrap_command(&command);
    // Black-box Stata 19.5: `stepwise` has no short name behind `bootstrap`.
    if cmdname == "sw" {
        return Err(SessionError::runtime(199, "command sw is unrecognized"));
    }
    let cmd_args = cmd_args.unwrap_or(&command);
    let cmd_opts = command_options(&cmdname, cmd_args);
    opts.level = joint_level(default_level, opts.level, &cmd_opts)?;
    check_base_outcome(&cmdname, &cmd_opts)?;
    let is_clogit = vce.as_deref() == Some("clogit");
    let inherited = command_cluster(session.dataset(), &cmdname, cmd_args, &cmd_opts)?;
    if opts.design.cluster.is_empty() {
        opts.design.cluster = inherited.clone().unwrap_or_default();
    } else if panel.is_some() && !is_clogit {
        return Err(SessionError::option_not_allowed("cluster()"));
    }
    resolve_design_vars(session, &mut opts.design)?;
    let own_cluster = inherited.is_some();
    if inherited.is_some_and(|vars| vars != opts.design.cluster) {
        return Err(SessionError::syntax(
            "cluster() of the command differs from cluster() of bootstrap",
        ));
    }
    let refuse = |what| {
        Err(SessionError::not_implemented(format!(
            "vce(bootstrap) with {what}"
        )))
    };
    if let Some(panel) = &panel {
        let clusters = &opts.design.cluster;
        if (!clusters.is_empty() && clusters[..] != [panel.clone()])
            || (is_clogit && own_cluster)
            || opts.design.idcluster.is_some()
        {
            return refuse("other clusters");
        }
        opts.design.cluster = vec![panel.clone()];
    }
    let ds = session.dataset();
    let is_xt = cmdname.starts_with("xt");
    let differenced = cmdname == "xtivreg" && cmd_opts.iter().any(|o| o.raw_name == "fd");
    let lags = differenced || lagged;
    // Black-box Stata 19.5: only `xtreg` declares the panels of `i()`.
    let declares = cmdname == "xtreg";
    let ids = opts.design.idcluster.as_ref();
    // The prefix reads `xtset` only for lags and for panels that it numbers itself. Otherwise Stata
    // stops with r(451) when a panel is drawn twice, but here the time may be one that Stata has
    // lost, as after `collapse (max) time, by(panel)`.
    let numbers = ids.is_some_and(|ids| ds.ts_panel() == Some(ids.as_str()));
    let reads_xtset = vce.is_some() || lags || numbers;
    // To check the panels takes a look at every row.
    let of_command = panel.as_deref().filter(|_| declares);
    let xtset = reads_xtset.then(|| declared(ds, of_command)).flatten();
    let is_panel = |name: &String| xtset.as_ref().is_some_and(|(panel, _)| panel == name);
    let ids_are_panels = ids.is_some_and(is_panel);
    let renumbers = ids_are_panels && !opts.design.cluster.iter().any(is_panel);
    let numbers_panels = vce.is_none() && ids_are_panels;
    // Black-box Stata 19.5: a drawn copy repeats the times of its panel, unless the panels are what
    // is numbered anew.
    let renumbered = panel.as_ref().filter(|_| !is_clogit);
    let repeats_times = !opts.design.cluster.is_empty()
        && xtset.is_some()
        && !(renumbers || renumbered.is_some_and(is_panel));
    let allows_lags = numbers_panels || (repeats_times && !is_clogit) || (vce.is_some() && is_xt);
    let refuses_lags = lags && !allows_lags;
    // Black-box Stata 19.5: with lags, or when `idcluster()` numbers the panels anew, every row of the
    // panels in `e(sample)` stays that the condition picks.
    let whole_panels = lags || numbers_panels;
    // Black-box Stata 19.5: with clusters it sorts by panel and time (`xtreg` by the panels of `i()`)
    // before it reads `in`. `xtreg` and `xtivreg` undo that at the end.
    let ids = panel.as_ref().filter(|_| declares).map(String::as_str);
    let there = |name: &&str| ds.variable(name).is_some();
    let [ids, time] = [ids.or(ds.ts_panel()), ds.ts_var()].map(|name| name.filter(there));
    let has_clusters = !opts.design.cluster.is_empty();
    // Without panels it sorts by time alone. But a panel that is lost is no panel at all.
    let order = match (ids, time) {
        (Some(ids), Some(time)) => vec![ids.to_string(), time.to_string()],
        (None, Some(time)) if ds.ts_panel().is_none() && !is_xt => vec![time.to_string()],
        _ => Vec::new(),
    };
    let sorted = |names: &Vec<String>| ds.sort_keys().iter().take(names.len()).eq(names);
    // Black-box Stata 19.5: r(5) for lags in the command, whatever else is wrong with them, unless
    // `: sortedby` begins with panel and time. The option form does not sort for them, but `xtivreg`
    // does.
    let keys = [ds.ts_panel(), ds.ts_var()].map(|name| name.map(str::to_string));
    let asked = lagged && vce.is_some() && time.is_some() && cmdname != "xtivreg";
    let unsorted = asked && !sorted(&keys.into_iter().flatten().collect());
    let order =
        Some(order).filter(|names| !names.is_empty() && reads_xtset && has_clusters && !unsorted);
    let in_order = order.as_ref().is_none_or(sorted);
    let sorts = vce.is_some() && is_xt && !in_order;
    let after = match cmdname.as_str() {
        _ if vce.is_none() || !is_xt => SortedAfter::Sorted,
        "xtreg" | "xtivreg" => SortedAfter::Undone,
        _ => SortedAfter::Unmarked,
    };
    let changes = |condition: &String| may_change(condition, sorts);
    if vce.is_some() && prefix_if.as_ref().is_some_and(changes) {
        return refuse("if conditions that may pick other rows when they are read again");
    }
    let by_row = sorts && prefix_in.is_some();
    if by_row || (whole_panels && vce.is_some() && !condition.is_empty()) {
        return refuse("lags or unsorted panels and if or in");
    }
    // Black-box Stata 19.5: r(5), as for lags in the command.
    if numbers_panels && opts.nodrop && opts.bca && has_lags(&condition) {
        return refuse("lags in the condition of nodrop and bca");
    }
    // The rows of a cluster that are not in `e(sample)` stay as well whenever `xtset` has a time.
    // Without lags only the random numbers of `size()` depend on them.
    let whole_panels = whole_panels || (!opts.design.cluster.is_empty() && xtset.is_some());
    let changes = |condition: &String| may_change(condition, true);
    let any_order = !opts.design.cluster.is_empty() && !numbers_panels;
    let by_order = prefix_in.is_some() || prefix_if.as_ref().is_some_and(changes);
    if by_order && opts.nodrop && (opts.bca || any_order) {
        let what = "bootstrap with nodrop and a condition that depends on the order of rows";
        return Err(SessionError::not_implemented(what));
    }
    // The old form `bootstrap "r(mean) r(sd)": ...` quotes the whole list.
    let exp_text = exp_text.trim();
    let quoted = exp_text
        .strip_prefix('"')
        .and_then(|text| text.strip_suffix('"'));
    let exp_text = match quoted.filter(|t| !t.contains('"')) {
        Some(text) => quoted_list(text)?,
        None => exp_text,
    };
    let explicit_list = !exp_text.is_empty();
    let mut items = if explicit_list {
        parse_exp_list(exp_text)?
    } else {
        Vec::new()
    };
    name_expressions(&mut items, "_bs")?;

    // 1. Full-data run (quietly unless `noisily`). The command is e-class when it posted new
    // estimation results (stale `e()` from an earlier command does not count).
    let prev_output = session.output_enabled();
    let rows =
        |session: &StataSession| condition_rows(session, prefix_if.as_deref(), prefix_in.as_ref());
    // The first run draws the random numbers of its condition itself.
    let same_draws = |session: &StataSession| {
        let state = session.rng_state();
        let mask = rows(session);
        session.set_rng_state(state);
        mask
    };
    let mut prefix_mask: Option<Vec<bool>> = None;
    if !condition.is_empty() {
        // Black-box Stata 19.5: the prefix reads its condition without the `r()` of the last
        // command, and once more for the first run, without its `e()` too.
        if vce.is_none() {
            session.r_returns_mut().clear();
        }
        let mut mask = rows(session)?;
        if vce.is_none() && !refuses_lags {
            session.clear_estimation();
            let first_run = same_draws(session)?;
            if first_run != mask && first_run.contains(&true) {
                return refuse("if conditions that read the last estimation results");
            }
            mask = first_run;
        }
        prefix_mask = Some(mask);
    }
    if refuses_lags && unsorted {
        return Err(SessionError::runtime(5, "not sorted"));
    }
    if refuses_lags {
        return Err(SessionError::syntax("time-series operators not allowed"));
    }
    // Black-box Stata 19.5: the data stay in that order, also when a panel has a time twice. Such rows
    // are in random order.
    if let Some(order) = &order {
        let before = by_order.then(|| session.dataset().clone());
        let first = match after {
            SortedAfter::Unmarked => SortedAfter::Sorted,
            after => after,
        };
        let sorted = SortedRows::new(session, order, first);
        if prefix_mask.is_some() {
            let (ds, mask) = (session.dataset(), same_draws(session)?);
            let key = |row| row_key(ds, order, row);
            let next = prefix_if
                .as_ref()
                .is_some_and(|text| text.contains(['[', '(']));
            let mut tied = false;
            for row in (1..mask.len()).filter(|_| by_order) {
                tied |= (next || mask[row - 1] != mask[row]) && key(row - 1)? == key(row)?;
            }
            if let (true, Some(before)) = (tied, before) {
                session.set_dataset(before);
                session.set_sort_stream(sorted.numbers);
                return refuse("conditions by row and panels that have a time twice");
            }
            prefix_mask = Some(mask);
        }
        super::sorts::count_declaration(session, !in_order);
        *rows_sorted = Some(sorted);
    }
    // Black-box Stata 19.5: a new variable of `idcluster()` has one number per cluster and stays in
    // the data, also after an error. The prefix makes it before the first run, the option later. One
    // that the data have keeps its values.
    let ids = opts.design.idcluster.as_ref();
    let new_ids = ids.filter(|name| session.dataset().variable(name).is_none());
    let number_clusters = |session: &mut StataSession| match new_ids {
        Some(name) => {
            let vars = opts.design.cluster.join(" ");
            session.set_output_enabled(false);
            let group = format!("{name} = group({vars})");
            let made = crate::commands::vars_egen::exec_vars_command(session, "egen", &group);
            session.set_output_enabled(prev_output);
            made
        }
        None => Ok(()),
    };
    let mut earlier = None;
    let numbers = session.sort_stream();
    if vce.is_none() {
        number_clusters(session)?;
        // Black-box Stata 19.5: the first run does not find the results of an earlier command. They
        // stay if there is no such command.
        earlier = Some(session.take_estimation_snapshot());
    }
    let mut original = session.dataset().clone();
    let ids_before = original.ts_panel().map(str::to_string);
    let mut post_first_sample: Option<Vec<bool>> = None;
    // Black-box Stata 19.5: only the first three fits count their search of `ml`.
    let searches = session.limit_searches(Some(3));
    let bootstrap_work = (|| -> Result<_, SessionError> {
        if declares && panel.is_some() && panel.as_deref() != session.dataset().ts_panel() {
            let time = xtset.as_ref().map(|(_, time)| time.clone());
            declare(session.dataset_mut(), panel.clone(), time);
        }
        session.set_output_enabled(opts.noisily && prev_output);
        let first = run(session, &first_command);
        session.set_output_enabled(prev_output);
        let no_rows = (prefix_mask.as_ref()).is_some_and(|rows| !rows.contains(&true));
        if let (Err(err), Some(sorted), true) = (&first, rows_sorted.as_mut(), vce.is_some()) {
            // Black-box Stata 19.5: it reads the variables and the rows before it sorts, but not the
            // options. A command that is refused here leaves the data alone, too.
            // `regress` cannot read what these have before the comma.
            let other = matches!(
                vce.as_deref(),
                Some("biprobit" | "intreg" | "ivprobit" | "ivregress" | "xtivreg")
            );
            if matches!(err.rc(), 5 | 111 | 199)
                || no_rows
                || !(other || has_rows_to_fit(session, &first_command, run))
            {
                sorted.after = SortedAfter::Never;
            }
        }
        // `xtreg, fe` alone would report r(2001).
        first.map_err(|err| match err.rc() {
            2001 if no_rows && vce.is_some() => SessionError::runtime(2000, "no observations"),
            _ => err,
        })?;
        if vce.is_some() {
            number_clusters(session)?;
            original = session.dataset().clone();
        }
        // Black-box Stata 19.5: the panels that the command declares with `i()` stay. They have no
        // time if one of them has a time twice.
        let ds = session.dataset();
        let ids = ds.ts_panel();
        let valid = ids == ids_before.as_deref() || declared(ds, None).is_some();
        let time = ds.ts_var().filter(|_| valid).map(str::to_string);
        declare(&mut original, ids.map(str::to_string), time);
        // Black-box Stata 19.5: this stops only after the first run.
        if lags && opts.bca {
            session.clear_estimation();
            return Err(SessionError::runtime(5, "not sorted"));
        }
        // Any command that posts e(b) qualifies (an eclass program need not set e(cmd)).
        let eclass = session.e_returns().get_matrix("b").is_some();
        let mut items = if items.is_empty() {
            if !eclass {
                return Err(SessionError::runtime(
                    100,
                    "expression list required for commands that do not post e(b)",
                ));
            }
            vec![ExpItem::Blanket {
                se: false,
                eq: None,
            }]
        } else {
            items
        };
        let blanket = |item: &ExpItem| matches!(item, ExpItem::Blanket { .. });
        if items.iter().any(blanket) && session.e_returns().get_matrix("b").is_none() {
            return Err(SessionError::syntax("_b and _se need estimation results"));
        }
        drop_only_equation(session, &mut items);
        // `bootstrap: cmd` and `bootstrap _b: cmd` keep the command's own e() identity.
        let default_b = items.len() == 1
            && matches!(
                &items[0],
                ExpItem::Blanket {
                    se: false,
                    eq: None
                }
            );
        let stats = resolve_stats(session, &items)?;
        if stats.is_empty() {
            return Err(SessionError::runtime(198, "nothing to bootstrap"));
        }
        let observed = evaluate_stats(session, &stats);
        let left = left_out(session);
        let names = session.e_returns().get_matrix("b");
        let names = names.map_or(Vec::new(), |b| b.col_stripes.clone());
        // The statistics of a repetition that counts; the coefficient of an omitted level that no
        // drawn row has is zero.
        let evaluate = |session: &StataSession| {
            let values = evaluate_stats(session, &stats);
            if leaves_out_the_same(session, &left) {
                return values;
            }
            let counts = vce.is_some() && lacks_only_omitted(session, &names, &left);
            let pairs = values.into_iter().zip(&observed);
            let filled = pairs.map(|(x, &first)| match x {
                _ if !counts => f64::NAN,
                x if x.is_nan() && first == 0.0 => 0.0,
                x => x,
            });
            filled.collect::<Vec<f64>>()
        };
        let model_e = session.e_returns().clone();
        let ratios = shows_ratios(&model_e, &cmd_opts, vce.is_some());
        if default_b && ratios && opts.display.eform {
            return Err(SessionError::syntax("only one of eform(), or, irr, ..."));
        }
        // Black-box Stata 19.5: `eform` shows ratios for the first equation only, but `_b` follows
        // the rules of the command.
        let cmd = model_e.get_macro("cmd").filter(|_| default_b);
        let stripes = posted_stripes(&stats);
        let one_equation = stripes.iter().all(|stripe| stripe.0 == stripes[0].0);
        if opts.display.eform && !cmd.map_or(one_equation, |cmd| SHOWS_EFORM.contains(&cmd)) {
            return Err(SessionError::not_implemented(
                "bootstrap with eform after this command",
            ));
        }
        let model_est = session.active_estimation().cloned();
        let n_rows = session.dataset().n_obs();
        let model_sample: Option<Vec<bool>> = if eclass {
            session
                .e_sample()
                .filter(|m| m.len() == n_rows)
                .map(<[bool]>::to_vec)
        } else {
            None
        };
        post_first_sample.clone_from(&model_sample);
        // The rows of the first run
        let mut picked = prefix_mask.unwrap_or_else(|| vec![true; n_rows]);
        // A command behind an old version may read the dates of the condition by its own, new rule.
        // Black-box Stata 19.5 then draws from its rows, too, but reports none of them in `e(N)`, and
        // stops with r(2000) if they are all rows of the data.
        if let Some(sample) = &model_sample
            && session.has_old_dates()
        {
            let holds = |rows: &[bool]| sample.iter().zip(rows).all(|(&used, &row)| row || !used);
            if !holds(&picked) {
                let rows = session.with_own_dates(|session| same_draws(session));
                picked = rows.ok().filter(|rows| holds(rows)).unwrap_or(picked);
            }
        }
        let mut used = picked.clone();
        for (used, &sample) in used.iter_mut().zip(model_sample.iter().flatten()) {
            *used &= sample;
        }
        // Black-box Stata 19.5: `e(N)` and `e(sample)` do not count the rows without a stratum, which
        // are drawn all the same. But a condition leaves them out if `e(sample)` has all rows, and so
        // do whole panels unless all rows are used.
        let mut esample = have_values(session.dataset(), &opts.design.strata)?;
        let all = |rows: &[bool]| !rows.contains(&false);
        let leaves_out = if whole_panels {
            !condition.is_empty() || !all(&used)
        } else {
            !condition.is_empty() && model_sample.as_deref().is_none_or(all)
        };
        if leaves_out {
            for (row, &has) in esample.iter().enumerate() {
                picked[row] &= has;
                used[row] &= has || opts.nodrop;
            }
        }
        if !opts.nodrop {
            esample
                .iter_mut()
                .zip(&used)
                .for_each(|(row, &used)| *row &= used);
        }
        // Black-box Stata 19.5: it adds up its own frequency and importance weights, whatever kind of
        // weight a program makes of them.
        let own_kind = weight.as_ref().map(|weight| weight.kind);
        let adds = matches!(
            own_kind,
            Some(WeightKind::Frequency | WeightKind::Importance)
        );
        let kind = model_e.get_macro("wtype").filter(|kind| !kind.is_empty());
        let kind = kind.or(own_kind.map(WeightKind::stata_name));
        let read = weight.as_ref();
        let read = read.filter(|_| adds || matches!(kind, Some("fweight" | "iweight")));
        let weights = match read {
            Some(weight) => weight_values(session, &weight.expr)?,
            None => vec![StataNum::Finite(1.0); n_rows],
        };
        let counted = weights.iter().zip(&esample).filter(|(_, has)| **has);
        let counted: Vec<Option<f64>> = counted.map(|(w, _)| w.finite()).collect();
        // It holds them as a variable of the type that is set.
        let is_double = session.default_numeric_type() == StataStorageType::Double;
        let held = |w: &f64| if is_double { *w } else { f64::from(*w as f32) };
        let n_obs_stat = match adds {
            true => counted.iter().flatten().map(held).sum::<f64>(),
            false => counted.len() as f64,
        };
        // It is not known which runs the jackknife of `bca` counts with frequency weights that are
        // missing or stand in `stset`, and with importance weights if the command does not count rows.
        let named =
            |key, names: &[&str]| model_e.get_macro(key).is_some_and(|x| names.contains(&x));
        let counts_rows = match model_e.get_macro("cmd") {
            Some(cmd) => COUNTS_ROWS.contains(&cmd) || named("cmd2", &["streg"]),
            None => canonical_bootstrap_cmdname(&cmdname) == "summarize",
        };
        let unknown = match (kind, &weight) {
            (Some("iweight"), _) => !counts_rows,
            (Some("fweight"), None) => named("cmd2", &["streg", "stcox"]),
            (Some("fweight"), Some(_)) => counted.contains(&None),
            _ => false,
        };
        if opts.bca && unknown {
            refuse("bca and these weights")?;
        }
        for (stat, value) in stats.iter().zip(&observed) {
            if let (StatSource::Expr(text), false) = (&stat.source, value.is_finite()) {
                // An expression that cannot be evaluated keeps its own error.
                crate::runtime::expr::eval_scalar_expr(session, text)?;
                return Err(SessionError::runtime(
                    322,
                    format!("'{text}' evaluated to missing in full sample"),
                ));
            }
        }

        // Black-box Stata 19.5: a missing value is true, as in any condition.
        let rejects = |session: &StataSession| {
            let Some(exp) = &opts.reject else {
                return Ok(false);
            };
            match crate::runtime::expr::eval_scalar_expr(session, exp)? {
                StataScalar::Float(x) => Ok(x != 0.0),
                StataScalar::Missing(_) => Ok(true),
                StataScalar::String(_) => Err(SessionError::syntax("reject() needs a number")),
            }
        };
        let first_run = rejects(session);
        if first_run.map_err(|_| SessionError::syntax("reject() invalid"))? {
            return Err(SessionError::runtime(
                9,
                "reject() is true for the results from the full data",
            ));
        }

        // Black-box Stata 19.5: the data lose their mark only if the first run counts and has left
        // rows out. Rows without a stratum do not matter.
        let partly = model_sample.as_deref().is_some_and(|rows| !all(rows));
        if let (Some(sorted), true) = (rows_sorted.as_mut(), partly) {
            sorted.after = after;
        }

        // 2. Resampling base: the estimation sample of an e-class command, else every row.
        let mut base = session.dataset().clone();
        // Black-box Stata 19.5: `vce(bootstrap)` keeps the base levels of the first run, also in a
        // sample that has no row of them. These three commands choose them anew.
        let anew = |name: &String| matches!(name.as_str(), "fracreg" | "ivregress" | "xtivreg");
        let keeps = vce.as_ref().is_some_and(|name| !anew(name));
        let bases = Some(base_levels(&names)).filter(|_| keeps);
        let mut command = Cow::Borrowed(command.as_str());
        let mut single = true;
        for (var, levels) in bases.iter().flatten() {
            if let (Some(&level), 1) = (levels.first(), levels.len()) {
                base.set_characteristic(*var, "_fv_base", level);
                continue;
            }
            single = false;
            let set = base.characteristic(var, "_fv_base").unwrap_or_default();
            if set.starts_with("freq") || command.to_ascii_lowercase().contains("b(freq") {
                session.clear_estimation();
                let what = "two base levels of one variable, one of them the most frequent";
                return Err(SessionError::not_implemented(what));
            }
        }
        if keeps && single {
            static NAMED: LazyLock<Regex> = LazyLock::new(|| {
                let named = r"(?i)(\)|\w)?b\((?:first|last|freq|frequent)\)\.";
                Regex::new(named).expect("a fixed pattern")
            });
            let kept = |found: &regex::Captures| {
                format!("{}.", found.get(1).map_or("i", |before| before.as_str()))
            };
            // An equation in an option chooses its base anew.
            let comma = find_top_level(&command, ',').unwrap_or(command.len());
            let (main, options) = command.split_at(comma);
            command = Cow::Owned(format!("{}{options}", NAMED.replace_all(main, kept)));
        }
        let mut in_sample = used.clone();
        if whole_panels {
            for rows in group_rows(&base, &opts.design.cluster, 0..n_rows)? {
                let drawn = rows.iter().any(|&row| used[row]);
                rows.iter()
                    .for_each(|&row| used[row] = drawn && picked[row]);
            }
        }
        if !opts.nodrop {
            base.retain_rows(&used)?;
            let mut rows = used.iter();
            in_sample.retain(|_| *rows.next().expect("a flag for each row"));
            used.retain(|&row| row);
        }
        let counted = have_values(&base, &opts.design.strata)?;
        let not_counted = counted.iter().filter(|&&row| !row).count();
        let eligible = vec![true; base.n_obs()];
        if have_values(&base, &opts.design.cluster)?.contains(&false) {
            return Err(SessionError::runtime(
                459,
                "missing values in the variables of cluster()",
            ));
        }
        session.set_dataset(base.clone());
        if let Some(seed) = &opts.seed {
            crate::commands::data::exec_set(session, &format!("seed {seed}"))?;
        }
        let rngstate = session.rng_state().state_code();
        if opts.progress {
            session.skip_sort(3);
        }
        // Black-box Stata 19.5: `size()` is evaluated AFTER restricting to the estimation sample
        // (so `_N`/`c(N)` count e(sample) rows) and AFTER applying `seed()`, leaving the command's
        // `e()` and `e(sample)` intact on error.
        let sizes = match &opts.size {
            // Black-box Stata 19.5: any size is too much for clusters then.
            Some(_) if not_counted > 0 && !opts.design.cluster.is_empty() => {
                return Err(SessionError::runtime(498, "missing values in strata()"));
            }
            Some(exp) => {
                let n = StataScalar::from_f64(base.n_obs() as f64);
                let r = session.r_returns_mut();
                r.clear();
                r.set_scalar("N", n);
                let sizes = sample_sizes(session, exp, &eligible, &opts.design);
                if sizes.is_err() {
                    count_sort_by_units(session, &base, &opts.design);
                }
                Some(sizes?)
            }
            None => None,
        };

        // `bca`: the command without each unit (row or cluster) of the first run, for the
        // acceleration, also with `nodrop`. Black-box Stata 19.5: this comes before the first draw,
        // runs the command without its `vce(cluster ...)`, and strata only change the order of the runs.
        let k = stats.len();
        let mut jackknife: Vec<Vec<f64>> = Vec::new();
        if opts.bca {
            let taken = |stat: &&Stat| base.variable(&stat.var).is_some();
            if let Some(stat) = stats.iter().find(taken) {
                let text = format!("variable {} already defined", stat.var);
                return Err(SessionError::runtime(110, text));
            }
            let vce = regex::Regex::new(r"\bvce\s*\(\s*cl\w*\s[^()]*\)").expect("a fixed pattern");
            let mut command = vce.replace(&command, "").into_owned();
            if opts.nodrop {
                command = command.replacen(&condition, "", 1);
            }
            let by_row = opts.design.cluster.is_empty();
            let kind = weight.as_ref().map(|weight| weight.kind);
            if kind == Some(WeightKind::Analytic) {
                return Err(SessionError::runtime(101, "aweights not allowed with bca"));
            }
            if kind == Some(WeightKind::Frequency) && !by_row {
                return Err(SessionError::syntax("fweights with bca and cluster()"));
            }
            // Black-box Stata 19.5: all runs read the rows that are drawn from, sorted by strata and
            // clusters, and pick theirs by a condition. The weights are read once, from these data.
            let sorted_by = [&opts.design.strata[..], &opts.design.cluster].concat();
            let order = group_rows(&base, &sorted_by, 0..base.n_obs())?.concat();
            let of_sorted = |rows: &[bool]| order.iter().map(|&row| rows[row]).collect::<Vec<_>>();
            let (used, in_sample) = (of_sorted(&used), of_sorted(&in_sample));
            let mut data = base.select_rows_when_read(order)?;
            let n_rows = data.n_obs();
            let [touse, number, read, grown] = [(); 4].map(|()| session.allocate_tempvar());
            let mut weights = Vec::new();
            if let Some(weight) = &weight {
                session.set_dataset(data.clone());
                let values = weight_values(session, &weight.expr)?;
                weights.extend(values.iter().map(|w| w.finite().unwrap_or(f64::NAN)));
            }
            let weights_times = |factor: f64| {
                let values = weights.iter().map(|w| StataNum::from_f64(w * factor));
                ColumnData::Double(values.map(StataNum::to_packed_double).collect())
            };
            let numbers =
                |of: Vec<i32>| ColumnData::Long(of.into_iter().map(PackedLong::finite).collect());
            // Black-box Stata 19.5: only then is `by` possible in a program.
            if sorted_by.is_empty() {
                data.set_sort_keys(base.sort_keys().to_vec());
            }
            let marks = numbers(used.into_iter().map(i32::from).collect());
            data.add_variable(StataVariable::new(&touse, marks))?;
            if weight.is_some() {
                data.add_variable(StataVariable::new(&read, weights_times(1.0)))?;
            }
            let run_on =
                |session: &mut StataSession, data: StataDataset, weights: &str, condition: &str| {
                    let mut command = command.clone();
                    if let Some(weight) = &weight {
                        let kind = weight.kind.stata_name();
                        let given = format!("[{kind}= {}]", weight.expr);
                        replace_weight(&mut command, &given, &format!("[{kind}= {weights}]"));
                    }
                    add_to_command(&mut command, &format!(" if {condition}"), None);
                    session.set_dataset(data);
                    session.r_returns_mut().clear();
                    session.set_output_enabled(false);
                    let result = run(session, &command);
                    session.set_output_enabled(prev_output);
                    result?;
                    // The number of rows it counts
                    let [e, r] = [session.e_returns(), session.r_returns()];
                    Ok::<_, SessionError>(match e.get_scalar("N").or(r.get_scalar("N")) {
                        Some(StataScalar::Float(n)) => Some(*n),
                        _ => None,
                    })
                };
            let first_run = session.take_estimation_snapshot();
            let all = run_on(session, data.clone(), &read, &touse)?;
            if eclass && session.e_sample().is_none() {
                return Err(SessionError::runtime(459, "bca needs e(sample)"));
            }
            // Black-box Stata 19.5: here `r(N)` must be a whole number. The other runs cut it.
            let is_r = session.e_returns().get_scalar("N").is_none();
            if is_r && all.is_some_and(|n| n.fract() != 0.0) {
                return Err(SessionError::runtime(322, "r(N) is not a whole number"));
            }
            let all = all.map(f64::floor);
            // Weights that change with the rows can leave out others now.
            let sample = session.e_sample().filter(|rows| rows.len() == n_rows);
            let sample = sample.filter(|_| eclass).unwrap_or(&in_sample);
            let rows = (0..n_rows).filter(|&row| sample[row]);
            let units: Vec<Vec<usize>> = if by_row {
                rows.map(|row| vec![row]).collect()
            } else {
                group_rows(&data, &opts.design.cluster, rows)?
            };
            if units.len() < if by_row { 2 } else { 3 } {
                return Err(SessionError::runtime(459, "too few units to leave one out"));
            }
            let mut unit_of = vec![0; n_rows];
            for (i, unit) in (1..).zip(&units) {
                unit.iter().for_each(|&row| unit_of[row] = i);
            }
            let mut groups = Vec::new();
            if sorted_by.is_empty() && unit_of.contains(&0) {
                groups = group_rows(&data, data.sort_keys(), 0..n_rows)?;
                let of_no_unit = |row: &usize| unit_of[*row] == 0;
                groups
                    .iter_mut()
                    .for_each(|rows| rows.sort_by_key(of_no_unit));
            }
            data.add_variable(StataVariable::new(&number, numbers(unit_of)))?;
            // An `fweight` stands for equal rows, and a run leaves out one of them. Other weights grow by
            // n / (n - 1): the units that are left stand for the one without, too.
            let by_copy = kind == Some(WeightKind::Frequency);
            if weight.is_some() {
                let n = units.len() as f64;
                data.add_variable(StataVariable::new(&grown, weights_times(n / (n - 1.0))))?;
            }
            // Black-box Stata 19.5: without strata and clusters, the rows of the units stand first now
            // among those that tie in the order of the data.
            if !groups.is_empty() {
                let keys = data.sort_keys().to_vec();
                data = data.select_rows_when_read(groups.concat())?;
                data.set_sort_keys(keys);
            }
            let source = SharedData::new(data);
            let replicate = |session: &mut StataSession, i: usize| {
                session.check_cancelled()?;
                let unit = &units[i];
                // Black-box Stata 19.5: a run that did not use just the other rows is missing.
                let others = all.map(|n| n - unit.len() as f64);
                let is_right = |n: Option<f64>| match (n, others) {
                    (Some(n), Some(others)) => counts_all(kind, n, others),
                    (n, others) => n == others,
                };
                let place = i + 1;
                let result = if by_copy {
                    let less = format!("{read} - ({number} == {place})");
                    run_on(session, source.copy(), &less, &touse)
                } else {
                    let others = format!("{touse} & {number} != {place}");
                    run_on(session, source.copy(), &grown, &others)
                };
                let values = match result {
                    Err(err) if err.ends_repetitions() => return Err(err),
                    Ok(n) if is_right(n.map(f64::floor)) && !rejects(session).unwrap_or(true) => {
                        evaluate(session)
                    }
                    _ => vec![f64::NAN; k],
                };
                // Black-box Stata 19.5: these are held as floats, also with `double`.
                let held = |x: f64| f64::from(x as f32);
                Ok(bits(values.into_iter().map(held)))
            };
            let mut runs = Vec::with_capacity(units.len());
            repeat_all(session, units.len(), false, replicate, &mut runs)?;
            jackknife = runs.into_iter().map(from_bits).collect();
            let complete = |rep: &&Vec<f64>| rep.iter().all(|x| x.is_finite());
            if jackknife.iter().filter(complete).count() < 2 {
                return Err(SessionError::runtime(
                    2000,
                    "too few complete jackknife runs",
                ));
            }
            session.restore_estimation_snapshot(first_run);
        }

        // It is not known in which order the rows of drawn clusters stand, unless they are panels with
        // new numbers, and for `bca` those of all clusters or without a stratum.
        let unknown = if opts.bca {
            has_clusters || not_counted > 0
        } else {
            has_clusters && !numbers_panels
        };
        if let Some(weight) = weight.as_ref().filter(|_| unknown)
            && depends_on_order(session, &base, &weight.expr)?
        {
            refuse("weights that depend on the order of rows")?;
        }

        // 3. Replications.
        let units = SamplingUnits::new(&base, &eligible, &opts.design, sizes.as_deref());
        let units = units.and_then(|units| match units.clusters {
            Some(_) if units.strata.len() == 1 => {
                Err(SessionError::runtime(460, "only one cluster"))
            }
            _ => Ok(units),
        });
        if units.as_ref().is_err_and(|err| err.rc() == 460) {
            count_sort_by_units(session, &base, &opts.design);
        }
        let units = units?;
        // The clusters whose rows have a time twice, or two that are closer than the step of
        // `xtset`: `idcluster()` makes one panel of them.
        let time = xtset.as_ref().filter(|_| renumbers);
        let time = time.and_then(|(_, time)| base.variable(time));
        let delta = crate::dataset::ts_ops::ts_delta(&base);
        let has_twice = |unit: usize| {
            let rows = units.rows_of(unit).iter();
            let times = rows.filter_map(|&row| time?.data().get_num(row)?.finite());
            let mut times: Vec<f64> = times.collect();
            times.sort_by(f64::total_cmp);
            times.windows(2).any(|pair| pair[1] - pair[0] < delta)
        };
        let doubled: Vec<bool> = (0..units.strata.len()).map(has_twice).collect();
        let checks_times = repeats_times || doubled.contains(&true);
        // The rows of the last sample, for an error after it was drawn.
        const NONE: usize = usize::MAX;
        let last_rows = AtomicUsize::new(NONE);
        let base_order = base.sort_keys().to_vec();
        let source = SharedData::new(base.clone());
        let replicate = |session: &mut StataSession, _| {
            last_rows.store(NONE, Relaxed);
            session.check_cancelled()?;
            let layout = units.draw_layout(session)?;
            // Black-box Stata 19.5: a draw with a time twice in a panel ends it all.
            let mut seen = BTreeSet::new();
            let twice = |&u: &usize| doubled[u] || repeats_times && !seen.insert(u);
            let is_refused = checks_times && layout.iter().any(twice);
            let (rows, copies) = units.sampled_rows(layout);
            let n_rows = rows.len();
            last_rows.store(n_rows, Relaxed);
            if is_refused {
                session.skip_sort(n_rows);
                return Err(SessionError::runtime(451, "repeated time values"));
            }
            let mut ds = source.rows(rows)?;
            if let Some(name) = &opts.design.idcluster {
                add_cluster_ids(&mut ds, name, &copies)?;
            }
            if let Some(panel) = &panel {
                let ids = copies.iter().map(|&c| PackedLong::finite(c)).collect();
                ds.replace_variable_data(panel, ColumnData::Long(ids))?;
                // The copies are numbered in their order, and the rows of each keep theirs.
                if base_order.first() == Some(panel) {
                    ds.set_sort_keys(base_order.clone());
                }
            }
            let mut sorted = true;
            if let Some((panel, time)) = xtset.as_ref().filter(|_| units.clusters.is_some()) {
                sorted = note_panel_order(&mut ds, [panel, time]);
            }
            session.set_dataset(ds);
            if let Some((panel, time)) = xtset.as_ref().filter(|_| !sorted) {
                // [`count_sorts_of_samples`] counts this sort.
                let numbers = session.sort_stream();
                let done = crate::commands::data::exec_sort(session, &format!("{panel} {time}"));
                session.set_sort_stream(numbers);
                done?;
            }
            session.set_output_enabled(opts.noisily && prev_output);
            let result = run(session, &command);
            session.set_output_enabled(prev_output);
            let mut values = match result {
                Ok(()) if !rejects(session).unwrap_or(true) => evaluate(session),
                Err(err) if err.ends_repetitions() => return Err(err),
                _ => vec![f64::NAN; k],
            };
            if values.iter().any(|v| !v.is_finite()) {
                values = vec![f64::NAN; k];
            }
            let stored = |v: f64| if opts.double { v } else { f64::from(v as f32) };
            Ok((n_rows, bits(values.into_iter().map(stored))))
        };
        let mut found = Vec::with_capacity(opts.reps);
        let outcome = repeat_all(session, opts.reps, opts.noisily, replicate, &mut found);
        let (mut drawn_rows, reps): (Vec<usize>, Vec<_>) = found.into_iter().unzip();
        let reps: Vec<Vec<f64>> = reps.into_iter().map(from_bits).collect();
        let last_rows = last_rows.into_inner();
        // Threads that a break stops note their samples in any order.
        let failed = matches!(&outcome, Err(err) if !err.is_interrupted());
        drawn_rows.extend((failed && last_rows != NONE).then_some(last_rows));
        let drawn = Drawn {
            base: &base,
            sizes: &drawn_rows,
            numbered: panel.is_some() || opts.design.idcluster.is_some(),
            model: &model_e,
        };
        count_sorts_of_samples(session, &opts.design, &drawn);
        outcome?;
        if opts.progress && opts.bca {
            session.skip_sort(4);
        }
        if not_counted > 0 {
            base.retain_rows(&counted)?;
        }
        if reps.iter().filter(|r| r[0].is_finite()).count() < 2 {
            return Err(SessionError::runtime(
                2000,
                "too few complete replications for standard errors",
            ));
        }
        Ok((
            default_b,
            stats,
            observed,
            model_e,
            model_est,
            esample,
            ratios,
            n_obs_stat,
            base,
            rngstate,
            k,
            reps,
            jackknife,
            not_counted,
        ))
    })();
    session.limit_searches(searches);
    session.set_output_enabled(prev_output);
    session.set_dataset(original);
    if let (Err(err), Some(sorted)) = (&bootstrap_work, rows_sorted.as_mut())
        && err.rc() == 199
    {
        sorted.after = SortedAfter::Never;
    }
    let e = session.e_returns();
    let no_results = e.scalars.is_empty() && e.macros.is_empty() && e.matrices.is_empty();
    if let (Err(err), Some(earlier)) = (&bootstrap_work, earlier)
        && err.rc() == 199
    {
        if let Some(name) = new_ids {
            session.dataset_mut().remove_variable(name)?;
        }
        session.set_sort_stream(numbers);
        session.restore_estimation_snapshot(earlier);
    } else if matches!(&bootstrap_work, Err(err) if err.rc() == 2000 || no_results) {
        session.clear_estimation();
    } else if bootstrap_work.is_err()
        && let Some(sample) = post_first_sample
    {
        let _ = session.set_e_sample(Some(sample));
    }
    let (
        default_b,
        stats,
        observed,
        model_e,
        model_est,
        esample,
        ratios,
        n_obs_stat,
        base,
        rngstate,
        k,
        reps,
        jackknife,
        not_counted,
    ) = bootstrap_work?;

    // 4. Summaries.
    let good: Vec<&Vec<f64>> = reps.iter().filter(|r| r[0].is_finite()).collect();
    let n_good = good.len();
    let n_mis = reps.len() - n_good;
    let mut b_bs = vec![f64::NAN; k];
    let mut v = vec![f64::NAN; k * k];
    for j in 0..k {
        b_bs[j] = good.iter().map(|r| r[j]).sum::<f64>() / n_good as f64;
    }
    // `mse` centers on the observed statistic; black-box Stata 19.5 holds every deviation
    // `theta_r - theta_hat` in `float` (unless the replicates are `double`).
    let center: Vec<f64> = if opts.mse {
        observed.clone()
    } else {
        b_bs.clone()
    };
    let float_dev = opts.mse && !opts.double;
    let dev = |x: f64, c: f64| -> f64 {
        if float_dev {
            f64::from((x - c) as f32)
        } else {
            x - c
        }
    };
    let denom = n_good as f64 - if opts.mse { 0.0 } else { 1.0 };
    for a in 0..k {
        for c in 0..=a {
            let s: f64 = good
                .iter()
                .map(|r| dev(r[a], center[a]) * dev(r[c], center[c]))
                .sum();
            v[a * k + c] = s / denom;
            v[c * k + a] = s / denom;
        }
    }
    // `e(se)` and the normal limits do not follow `mse`.
    let ss = |j: usize| good.iter().map(|r| (r[j] - b_bs[j]).powi(2)).sum::<f64>();
    let se: Vec<f64> = (0..k)
        .map(|j| (ss(j) / (n_good as f64 - 1.0)).sqrt())
        .collect();
    let bias: Vec<f64> = (0..k).map(|j| b_bs[j] - observed[j]).collect();
    let alpha = (100.0 - opts.level) / 200.0;
    let zcrit = norm_inv(1.0 - alpha);
    let mut ci_normal = vec![f64::NAN; 2 * k];
    let mut ci_pct = vec![f64::NAN; 2 * k];
    let mut ci_bc = vec![f64::NAN; 2 * k];
    let mut z0 = vec![f64::NAN; k];
    for j in 0..k {
        ci_normal[j] = observed[j] - zcrit * se[j];
        ci_normal[k + j] = observed[j] + zcrit * se[j];
        let mut sorted: Vec<f64> = good.iter().map(|r| r[j]).collect();
        sorted.sort_by(f64::total_cmp);
        if sorted.is_empty() {
            continue;
        }
        ci_pct[j] = pctile(&sorted, 100.0 * alpha);
        ci_pct[k + j] = pctile(&sorted, 100.0 * (1.0 - alpha));
        // Black-box Stata 19.5: compared with the 16 digits the observed value has in a macro. So a
        // repetition equal to a `float` value counts when that text is not below it.
        let text = crate::session::types::format_macro_number(observed[j]);
        let at = text.parse().unwrap_or(f64::NAN);
        let mut below = sorted.iter().filter(|&&x| x <= at).count() as f64;
        if opts.ties {
            below -= sorted.iter().filter(|&&x| x == at).count() as f64 / 2.0;
        }
        let frac = below / sorted.len() as f64;
        let z = if frac > 0.0 && frac < 1.0 {
            norm_inv(frac)
        } else {
            f64::NAN
        };
        z0[j] = z;
        if z.is_finite() {
            let (mut p1, mut p2) = (norm_cdf(2.0 * z - zcrit), norm_cdf(2.0 * z + zcrit));
            if z == 0.0 {
                // Black-box Stata 19.5: the upper percentile is exact. The lower one is a rounding
                // error off at the usual levels: its limit is a replicate, not a mean of two.
                let off = 1.0 - (1.0 - alpha) - alpha;
                let side = if alpha <= 0.06 { off.signum() } else { 0.0 };
                (p1, p2) = (alpha + 1e-9 * side, 1.0 - alpha);
            }
            ci_bc[j] = pctile(&sorted, 100.0 * p1);
            ci_bc[k + j] = pctile(&sorted, 100.0 * p2);
        }
    }
    // BCa: acceleration from the jackknife, then bias- and acceleration-corrected percentiles.
    let mut accel = vec![f64::NAN; k];
    let mut ci_bca = vec![f64::NAN; 2 * k];
    if opts.bca {
        for j in 0..k {
            let vals: Vec<f64> = jackknife
                .iter()
                .map(|r| r[j])
                .filter(|v| v.is_finite())
                .collect();
            if vals.iter().all(|v| *v == vals[0]) {
                // Such as the coefficient of a base level.
                if vals.first() == Some(&0.0) {
                    accel[j] = 0.0;
                }
                continue;
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let num: f64 = vals.iter().map(|v| (mean - v).powi(3)).sum();
            let den: f64 = vals.iter().map(|v| (mean - v).powi(2)).sum();
            let a = num / (6.0 * den.powf(1.5));
            accel[j] = a;
            let z = z0[j];
            if !z.is_finite() {
                continue;
            }
            let mut sorted: Vec<f64> = good.iter().map(|r| r[j]).collect();
            sorted.sort_by(f64::total_cmp);
            let lo = z - zcrit;
            let hi = z + zcrit;
            let p1 = norm_cdf(z + lo / (1.0 - a * lo));
            let p2 = norm_cdf(z + hi / (1.0 - a * hi));
            ci_bca[j] = pctile(&sorted, 100.0 * p1);
            ci_bca[k + j] = pctile(&sorted, 100.0 * p2);
        }
    }
    // The bias correction is missing when all samples lie on one side of it. The acceleration is
    // missing for a constant, and no statistic gets its percentiles then.
    let accelerated = usize::from(accel.iter().all(|a| a.is_finite()));
    let kinds = z0.iter().map(|z0| match z0.is_finite() {
        true => 2 + accelerated,
        false => 1,
    });
    let times = if explicit_list { 2 } else { 1 };
    count_sorts_of_statistics(session, kinds, &reps, (&jackknife, times));

    // 5. Optional replicate dataset.
    let version = version_of_command(&command);
    let (raw_cmdname, cmd_args) = split_bootstrap_command(&command);
    let cmdname = canonical_bootstrap_cmdname(&raw_cmdname);
    let mut command = match cmd_args {
        Some(args) => posted_command(&cmdname, args),
        None => command.clone(),
    };
    if opts.nodrop {
        command.truncate(command.trim_end().len());
    }
    let stripes = posted_stripes(&stats);
    let n_eexp = count_coefficients(&stats);
    let (n_eq, n_extra) = count_equations(&stripes, n_eexp);
    let design = &opts.design;
    let n_strata = count_units(&base, &[], &design.strata)?;
    // Black-box Stata 19.5: each row without a stratum counts as a cluster.
    let n_clusters = count_units(&base, &design.strata, &design.cluster)?;
    let n_clusters = n_clusters.map(|n| n + not_counted as i32);
    if let Some(spec) = &opts.saving {
        let mut chars = vec![
            ("bs_version", "3".to_string()),
            ("N", (base.n_obs() + not_counted).to_string()),
            ("command", command.clone()),
            ("k_eq", n_eq.to_string()),
            ("k_extra", n_extra.to_string()),
            ("seed", rngstate.clone()),
        ];
        if let Some(n) = n_strata {
            chars.push(("strata", design.strata.join(" ")));
            chars.push(("N_strata", n.to_string()));
        }
        if let Some(n) = n_clusters {
            chars.push(("cluster", design.cluster.join(" ")));
            chars.push(("N_cluster", n.to_string()));
        }
        let table = (stats.as_slice(), stripes.as_slice(), observed.as_slice());
        let saved = save_replicates(session, spec, &cmdname, table, &reps, chars);
        // Black-box Stata 19.5: the mark stays then.
        let marked = rows_sorted
            .as_mut()
            .filter(|sorted| saved.is_err() && sorted.after == SortedAfter::Unmarked);
        if let Some(sorted) = marked {
            sorted.after = SortedAfter::Sorted;
        }
        saved?;
    }

    // 6. Post e().
    // Black-box Stata 19.5: the replication-method version is posted as
    // `e(bs_version)`, or as `e(version)` when `bootstrap` runs under version control before 11
    // (`version 10.1: bootstrap ...`, or inside a program that sets `version 10`).
    let under_version = session.version_num();
    let version_key = if under_version < 11.0 {
        "version"
    } else {
        "bs_version"
    };
    let mut scalars = vec![("level", opts.level), (version_key, 3.0)];
    for (name, n) in [("N_strata", n_strata), ("N_clust", n_clusters)] {
        scalars.extend(n.filter(|&n| n > 0).map(|n| (name, f64::from(n))));
    }
    let mut macros = vec![("cmdline", call.cmdline), ("rngstate", rngstate.clone())];
    // `e(seed)`: the generator state the replications started from.
    macros.push(("seed", rngstate));
    if opts.ties {
        macros.push(("ties", "ties".to_string()));
    }
    if let Some(text) = &opts.size {
        macros.push(("size", text.clone()));
    }
    for name in ["strata", "cluster"] {
        let vars = if name == "strata" {
            &opts.design.strata
        } else {
            &opts.design.cluster
        };
        let unnamed = matches!(vce.as_deref(), Some("clogit" | "glm"));
        let unnamed = unnamed || (panel.is_some() && own_cluster);
        let unnamed = if name == "strata" {
            n_strata == Some(0)
        } else {
            unnamed
        };
        if !(vars.is_empty() || unnamed) {
            macros.push((name, vars.join(" ")));
        }
    }
    if !opts.design.cluster.is_empty() {
        macros.push(("clustvar", opts.design.cluster.join(" ")));
    }
    let reps_count: Vec<f64> = (0..k).map(|_| n_good as f64).collect();
    let row = |values: &[f64]| row_matrix(&stripes, "y1", values);
    let ci = |vals: &[f64]| StataMatrix {
        rows: 2,
        cols: k,
        row_stripes: vec![
            (String::new(), "ll".to_string()),
            (String::new(), "ul".to_string()),
        ],
        col_stripes: stripes.clone(),
        values: vals.iter().map(|&x| to_cell(x)).collect(),
        notes: Default::default(),
    };
    let mut matrices = vec![
        ("b_bs", row(&b_bs)),
        ("reps", row(&reps_count)),
        ("bias", row(&bias)),
        ("z0", row(&z0)),
        ("se", row(&se)),
        ("ci_normal", ci(&ci_normal)),
        ("ci_percentile", ci(&ci_pct)),
        ("ci_bc", ci(&ci_bc)),
    ];
    // Neither is left when one statistic has the same value in all jackknife samples, but not zero.
    if opts.bca && accel.iter().all(|a| a.is_finite()) {
        matrices.push(("ci_bca", ci(&ci_bca)));
        // Black-box Stata 19.5 labels `e(accel)` by the replicate variable names.
        let var_stripes: Vec<(String, String)> = stats
            .iter()
            .map(|s| (String::new(), s.var.clone()))
            .collect();
        matrices.push(("accel", row_matrix(&var_stripes, "y1", &accel)));
    }
    opts.display.eform |= default_b && ratios;
    let found = Replicated {
        prefix: "bootstrap",
        default_b,
        keeps: default_b,
        stats,
        observed,
        v,
        model_e,
        model_est,
        cmdname,
        command,
        version,
        vcetype: if opts.mse { "Bstrap *" } else { "Bootstrap" },
        title: opts.title,
        default_title: "Bootstrap results",
        mse: opts.mse,
        level: opts.level,
        display: opts.display,
        counts: [n_obs_stat, n_good as f64, n_mis as f64],
        df_r: None,
        esample,
        scalars,
        macros,
        matrices,
    };
    found.post(session)
}

/// How many of the statistics are elements of `e(b)` or their standard errors.
pub(super) fn count_coefficients(stats: &[Stat]) -> usize {
    let is_expr = |s: &&Stat| matches!(s.source, StatSource::Expr(_));
    stats.len() - stats.iter().filter(is_expr).count()
}

/// The equations of `e(b)`, and those of the expressions behind the first `n_eexp` statistics.
fn count_equations(stripes: &[(String, String)], n_eexp: usize) -> (usize, usize) {
    let mut eqs: Vec<&str> = stripes.iter().map(|s| s.0.as_str()).collect();
    // Every ancillary parameter `/name` is an equation of its own.
    eqs.dedup_by(|a, b| a == b && *a != "/");
    let exprs = stripes[n_eexp..].iter().map(|s| s.0.as_str());
    let mut extra: Vec<&str> = exprs.filter(|eq| !eq.is_empty()).collect();
    extra.dedup();
    (eqs.len(), extra.len())
}

/// Whether the table shows ratios: when an option of the command asks for them; `logistic`,
/// `stcox` and the hazard models of `streg` show them unless told otherwise.
pub(super) fn shows_ratios(model_e: &ReturnStore, opts: &[ParsedOption], vce: bool) -> bool {
    let has = |name: &str, min| opts.iter().any(|o| abbrev(&o.raw_name, name, min));
    let model = |name: &str| model_e.get_macro(name);
    let streg = model("cmd").and_then(StregDist::from_e_cmd);
    match model("cmd").unwrap_or_default() {
        _ if streg.is_some() && model("noeform").is_some() => false,
        _ if streg.is_some() && model("frm2") == Some("time") => has("tratio", 2),
        cmd if matches!(cmd, "cox" | "stcox_fr") || streg.is_some() => !has("nohr", 4),
        "logistic" => !has("coef", 4),
        "meglm" => false,
        "glm" if vce => has("eform", 5),
        _ => ["or", "irr", "rrr", "eform"].iter().any(|o| has(o, 2)),
    }
}

/// The results of a replication prefix.
pub(super) struct Replicated {
    /// `bootstrap` or `jackknife`.
    pub(super) prefix: &'static str,
    /// `prefix: cmd` and `prefix _b: cmd` keep the command's own `e()` identity.
    pub(super) default_b: bool,
    /// Whether the other results of the command stay, which `default_b` implies.
    pub(super) keeps: bool,
    pub(super) stats: Vec<Stat>,
    pub(super) observed: Vec<f64>,
    pub(super) v: Vec<f64>,
    /// What the first run left.
    pub(super) model_e: ReturnStore,
    pub(super) model_est: Option<EstimationResult>,
    pub(super) cmdname: String,
    pub(super) command: String,
    /// The [`version_of_command`].
    pub(super) version: Option<String>,
    pub(super) vcetype: &'static str,
    /// The title asked for, and the one of a command that has none.
    pub(super) title: Option<String>,
    pub(super) default_title: &'static str,
    pub(super) mse: bool,
    pub(super) level: f64,
    pub(super) display: DisplayOptions,
    /// `e(N)`, `e(N_reps)` and `e(N_misreps)`.
    pub(super) counts: [f64; 3],
    /// The tests are t and F tests with these degrees of freedom, else normal and chi-squared.
    pub(super) df_r: Option<f64>,
    pub(super) esample: Vec<bool>,
    pub(super) scalars: Vec<(&'static str, f64)>,
    pub(super) macros: Vec<(&'static str, String)>,
    pub(super) matrices: Vec<(&'static str, StataMatrix)>,
}

impl Replicated {
    /// Posts `e()` and shows the table.
    pub(super) fn post(self, session: &mut StataSession) -> Result<(), SessionError> {
        let (model_e, observed, v) = (&self.model_e, self.observed, self.v);
        let k = observed.len();
        let stripes = posted_stripes(&self.stats);
        let mut scalars: BTreeMap<String, StataScalar> = BTreeMap::new();
        let mut macros: BTreeMap<String, String> = BTreeMap::new();
        let mut extra: BTreeMap<String, StataMatrix> = BTreeMap::new();
        let mut depvar = String::new();
        let mut cmd = self.prefix;
        if self.keeps {
            scalars = model_e.scalars.clone().into();
            macros = model_e.macros.clone();
            extra = model_e.matrices.clone();
            extra.remove("b");
            if let Some(mv) = extra.remove("V").filter(|_| self.default_b) {
                extra.insert("V_modelbased".to_string(), mv);
            }
            depvar = model_e.get_macro("depvar").unwrap_or_default().to_string();
            for name in ["chi2", "p", "df_m", "F", "df_r"] {
                scalars.remove(name);
            }
            if self.df_r.is_none() {
                macros.remove("clustvar");
            }
        }
        if self.default_b {
            cmd = model_e.get_macro("cmd").unwrap_or(cmd);
            if cmd == "anova" {
                extra.remove("V_modelbased");
            }
            // Wald test of the non-constant coefficients in the first `e(k_eq_model)` equations (one
            // if that is not posted) with the covariance of the replications, which
            // Stata reports only for commands that post a prediction program (`e(predict)`, but not
            // the `_no_predict` of `mean`, `total`, and `proportion`); for any other command the
            // model test is left missing, even when the command posted its own e(df_m) / e(chi2).
            // `jackknife` does without the test only after `_no_predict`.
            let untested = cmd == "anova" || self.df_r.is_some() && matches!(cmd, "glm" | "nl");
            let has_predict = !untested
                && match model_e.get_macro("predict").map_or("", str::trim) {
                    "" => self.df_r.is_some(),
                    program => program != "_no_predict",
                };
            let first = match model_e.get_scalar("k_eq_model") {
                Some(StataScalar::Float(n)) => *n as usize,
                _ => 1,
            };
            let mut eqs: Vec<&str> = stripes.iter().map(|s| s.0.as_str()).collect();
            eqs.dedup();
            eqs.truncate(first);
            let tested: Vec<usize> = (0..k)
                .filter(|&j| has_predict && eqs.contains(&stripes[j].0.as_str()))
                .filter(|&j| {
                    stripes[j].1 != "_cons" && v[j * k + j].is_finite() && v[j * k + j] > 0.0
                })
                .collect();
            if has_predict || self.df_r.is_some() {
                macros.remove("chi2type");
            }
            let mut names = stripes.iter().filter(|s| eqs.contains(&s.0.as_str()));
            let constant_only = has_predict && first > 0 && names.all(|s| s.1 == "_cons");
            if (constant_only || !tested.is_empty()) && model_e.get_macro("cmd") != Some("glm") {
                if self.df_r.is_none() {
                    macros.insert("chi2type".to_string(), "Wald".to_string());
                }
                scalars.insert("df_m".to_string(), StataScalar::from_f64(0.0));
            }
            if !tested.is_empty() {
                let q = tested.len();
                let mut m = vec![0.0; q * q];
                for (a, &ia) in tested.iter().enumerate() {
                    for (c, &ic) in tested.iter().enumerate() {
                        m[a * q + c] = v[ia * k + ic];
                    }
                }
                // With fewer repetitions than coefficients there is no test, only its rank.
                let rank = scale_invariant_rank_row_major(&m, q);
                let mut chi2 = f64::NAN;
                if let Some(inv) = invert(&m, q).filter(|_| rank == q) {
                    let bvec: Vec<f64> = tested.iter().map(|&j| observed[j]).collect();
                    chi2 = 0.0;
                    for a in 0..q {
                        for c in 0..q {
                            chi2 += bvec[a] * inv[a * q + c] * bvec[c];
                        }
                    }
                }
                let (n, f) = (q as f64, chi2 / q as f64);
                let (name, stat, p) = match self.df_r {
                    Some(df) => ("F", f, f_tail(n, df, f)),
                    None => ("chi2", chi2, chi2_tail(n, chi2)),
                };
                for (name, value) in [(name, stat), ("p", p), ("df_m", rank as f64)] {
                    scalars.insert(name.to_string(), StataScalar::from_f64(value));
                }
            }
        } else {
            macros.insert("predict".to_string(), "_no_predict".to_string());
        }
        macros.insert("cmd".to_string(), cmd.to_string());
        // A command whose results do not stay lends its title only if it is one of these.
        const LEND: [&str; 7] = [
            "regress", "logit", "probit", "ologit", "oprobit", "mlogit", "tobit",
        ];
        let lends = self.keeps || LEND.contains(&self.cmdname.as_str());
        let own = model_e
            .get_macro("title")
            .filter(|t| lends && !t.is_empty());
        let title = self.title.as_deref().or(own).map(str::to_string);
        let title = title.unwrap_or_else(|| self.default_title.to_string());
        let rank = scale_invariant_rank_row_major(&v, k);
        let n_eexp = count_coefficients(&self.stats);
        let (n_eq, n_extra) = count_equations(&stripes, n_eexp);
        let [n_obs, n_good, n_mis] = self.counts;
        let counts = [
            ("N", n_obs),
            ("N_reps", n_good),
            ("N_misreps", n_mis),
            ("rank", rank as f64),
            ("k_eq", n_eq as f64),
            ("k_exp", (k - n_eexp) as f64),
            ("k_eexp", n_eexp as f64),
            ("k_extra", n_extra as f64),
        ];
        let df_r = self.df_r.map(|df| ("df_r", df));
        for (name, val) in counts.into_iter().chain(df_r).chain(self.scalars) {
            scalars.insert(name.to_string(), StataScalar::from_f64(val));
        }
        for (j, stat) in self.stats.iter().enumerate() {
            macros.insert(format!("exp{}", j + 1), stat_var_label(stat));
        }
        if self.mse {
            macros.insert("mse".to_string(), "mse".to_string());
        }
        let texts = [
            ("cmdname", self.cmdname),
            ("command", self.command.clone()),
            ("prefix", self.prefix.to_string()),
            ("vce", self.prefix.to_string()),
            ("vcetype", self.vcetype.to_string()),
            ("properties", "b V".to_string()),
            ("title", title.clone()),
        ];
        for (name, text) in texts.into_iter().chain(self.macros) {
            macros.insert(name.to_string(), text);
        }
        for (name, matrix) in self.matrices {
            extra.insert(name.to_string(), matrix);
        }
        let mut result = EstimationResult {
            cmd: cmd.to_string(),
            depvar,
            title,
            stripes,
            b: observed,
            v,
            scalars,
            macros,
            extra_matrices: extra,
            esample: self.esample,
            design: crate::estimation::factor::FittedDesignSpec {
                equation: String::new(),
                columns: Vec::new(),
                factor_levels: BTreeMap::new(),
                include_constant: false,
                aliases: None,
                alias_snapshot: None,
            },
            absorbed_fe: Vec::new(),
            absorbed_constant_shift: 0.0,
            prediction_link: PredictionLink::Linear,
            use_t_dist: self.df_r.is_some(),
            areg_sample_signature: None,
            ml_model: None,
            anova_state: None,
        };
        if self.default_b
            && let Some(est) = &self.model_est
        {
            // Keep the fitted design / ML model so `predict` and `ml score` keep working after
            // `bootstrap _b: regress|ml`.
            if est.design.columns.len() == result.stripes.len() {
                result.design = est.design.clone();
                result.absorbed_fe = est.absorbed_fe.clone();
                result.absorbed_constant_shift = est.absorbed_constant_shift;
                result.prediction_link = est.prediction_link;
            }
            if let Some(m) = &est.ml_model
                && m.stripes.len() == result.stripes.len()
            {
                result.ml_model = Some(m.clone());
            }
        }
        session.r_returns_mut().clear();
        result.publish_with_display(session, self.level, self.display)?;
        let streg = self.default_b.then(|| StregDist::from_e_cmd(cmd)).flatten();
        if let Some(dist) = streg {
            post_streg_r_table(&result, dist, session, self.level, self.display);
        } else if self.default_b && cmd == "proportion" && !self.display.notable {
            // Black-box Stata 19.5: `percent` does not count here.
            let shown_under = session.version().to_string();
            if let Some(version) = &self.version {
                session.set_version(version);
            }
            let options = command_options(cmd, &self.command);
            let citypes = options.iter().filter(|o| o.name == "citype");
            let mut citypes = citypes.map(|o| o.arg.as_deref().map_or("", str::trim));
            // Black-box Stata 19.5: an empty one does not count next to another.
            let is_old = session.version_num() < 13.0;
            let citype = citypes.rfind(|citype| !(is_old && citype.is_empty()));
            let citype = citype.filter(|citype| !citype.is_empty());
            let citype = citype.unwrap_or_else(|| default_citype(session));
            let df = self.df_r.unwrap_or(f64::NAN);
            let (stripes, b, mut v) = (&result.stripes, &result.b, result.v.clone());
            // A proportion of zero has no standard error.
            let zeros = (0..b.len()).filter(|&j| b[j] == 0.0);
            zeros.for_each(|j| v[j * b.len() + j] = f64::NAN);
            publish_proportion_r_table(session, stripes, b, &v, df, self.level, citype, false);
            session.set_version(shown_under);
            let r = session.r_returns_mut();
            r.set_scalar("k_eform", StataScalar::from_f64(0.0));
        } else if session.r_returns().get_matrix("table").is_none() {
            post_table_r(session, &result, self.level, self.display);
        }
        if self.display.notable {
            // Black-box Stata 19.5: `bootstrap ..., notable` (with or without `noheader`, shown or
            // `quietly`) leaves only the coefficient-table header's `r(is_svysum) = 0`.
            session
                .r_returns_mut()
                .set_scalar("is_svysum", StataScalar::from_f64(0.0));
        }
        Ok(())
    }
}

/// `r(table)` and companions after a prefix/postestimation table (z statistics).
pub(crate) fn post_table_r(
    session: &mut StataSession,
    result: &EstimationResult,
    level: f64,
    display: DisplayOptions,
) {
    let shown = session.output_enabled();
    let r = session.r_returns_mut();
    r.clear();
    if display.notable {
        return;
    }
    let table = result.coefficient_table_with_eform(level, display.eform);
    r.set_matrix("table", table);
    r.set_scalar("level", StataScalar::from_f64(level));
    r.set_scalar("k_eform", StataScalar::from_f64(1.0));
    if shown {
        r.set_scalar("PT_has_cnotes", StataScalar::from_f64(0.0));
        r.set_scalar("PT_has_legend", StataScalar::from_f64(0.0));
        r.set_scalar("PT_k_ctitles", StataScalar::from_f64(2.0));
    }
    session.set_displayed_etable(Some(crate::session::DisplayedEtable::Estimation {
        cmd: result.cmd.clone(),
        level,
        eform: display.eform,
        eform_title: None,
        vsquish: false,
        beta: false,
        shown,
        replayed_est: None,
    }));
    if super::coefficient_table::is_shown_later(&result.cmd) {
        super::coefficient_table::show_stored_table(session, level, Default::default());
    }
}

/// Gauss-Jordan inverse of a small dense matrix (`None` when singular).
pub(crate) fn invert(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        let pivot =
            (col..n).max_by(|&x, &y| m[x * n + col].abs().total_cmp(&m[y * n + col].abs()))?;
        if m[pivot * n + col].abs() < 1e-300 {
            return None;
        }
        if pivot != col {
            for j in 0..n {
                m.swap(pivot * n + j, col * n + j);
                inv.swap(pivot * n + j, col * n + j);
            }
        }
        let d = m[col * n + col];
        for j in 0..n {
            m[col * n + j] /= d;
            inv[col * n + j] /= d;
        }
        for row in 0..n {
            if row != col {
                let f = m[row * n + col];
                if f != 0.0 {
                    for j in 0..n {
                        m[row * n + j] -= f * m[col * n + j];
                        inv[row * n + j] -= f * inv[col * n + j];
                    }
                }
            }
        }
    }
    Some(inv)
}

/// Number of groups that the variables `by` form within `strata`; `None` without variables.
fn count_units(
    ds: &StataDataset,
    strata: &[String],
    by: &[String],
) -> Result<Option<i32>, SessionError> {
    if by.is_empty() {
        return Ok(None);
    }
    let groups = group_rows(ds, &[strata, by].concat(), 0..ds.n_obs())?;
    Ok(Some(groups.len() as i32))
}

/// Name and arguments of the command behind `quietly`, `noisily`, `capture`, and `version #:`.
/// The arguments are `None` when the name is itself a prefix (`xi: ...`).
pub(crate) fn split_bootstrap_command(command: &str) -> (String, Option<&str>) {
    let mut rest = command.trim();
    loop {
        let ends = |c: char| c.is_whitespace() || matches!(c, ':' | ',');
        let (word, after) = rest.split_at(rest.find(ends).unwrap_or(rest.len()));
        let low = word.to_ascii_lowercase();
        let after = after.trim_start();
        if (low.len() >= 3 && "quietly".starts_with(&low))
            || (!low.is_empty() && "noisily".starts_with(&low))
            || (low.len() >= 3 && "capture".starts_with(&low))
        {
            rest = after.strip_prefix(':').map_or(after, str::trim_start);
        } else if low.len() >= 3
            && "version".starts_with(&low)
            && let Some((_, cmd)) = after.split_once(':')
        {
            rest = cmd.trim_start();
        } else {
            // A name with a colon is a prefix
            let is_command = !rest.is_empty() && !after.starts_with(':');
            return (word.to_string(), is_command.then_some(after));
        }
    }
}

/// The version by which a prefix shows the limits of its `command`, a `proportion`, if that is not the
/// version in force. Black-box Stata 19.5: the last `version #:` in front of `proportion` decides. With
/// the option `user` there, and for a program, the limits are always the old ones, which is followed
/// here where an old version is named.
pub(super) fn version_of_command(command: &str) -> Option<String> {
    let command = command.trim();
    let (name, args) = split_bootstrap_command(command);
    let before = &command[..command.len() - args.map_or(0, str::len)];
    let ends_word = |c: char| c.is_whitespace() || c == ',';
    let versions = before.split(':').filter_map(|mut part| {
        loop {
            let (word, rest) = part.trim_start_matches(ends_word).split_once(ends_word)?;
            if abbrev(&word.to_ascii_lowercase(), "version", 3) {
                return version_number(rest).ok();
            }
            part = rest;
        }
    });
    let versions: Vec<(f64, bool)> = versions.collect();
    let is_proportion = name.len() >= 4 && "proportion".starts_with(&name);
    let version = match versions.last() {
        Some((version, false)) if is_proportion => Some(*version),
        _ => {
            let mut versions = versions.iter().map(|(version, _)| *version);
            versions.find(|&version| version < 13.0)
        }
    };
    version.map(|version| version.to_string())
}

/// `e(command)` as Stata posts it: the full command name, the arguments with single blanks, and
/// the options other than `level()`, followed by a blank.
pub(crate) fn posted_command(name: &str, args: &str) -> String {
    let squeeze = |text: &str| {
        if text.contains('"') {
            text.trim().to_string()
        } else {
            text.split_whitespace().collect::<Vec<_>>().join(" ")
        }
    };
    let is_level = |opt: &String| {
        let name = opt
            .split('(')
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        opt.ends_with(')') && !name.is_empty() && "level".starts_with(name.as_str())
    };
    let (main, opts) = split_options(args);
    let mut opts = split_top_tokens(opts);
    opts.retain(|opt| !is_level(opt));
    let mut out = format!("{name} {}", squeeze(main)).trim_end().to_string();
    if !opts.is_empty() {
        out.push_str(&format!(", {} ", squeeze(&opts.join(" "))));
    }
    out
}

pub(crate) fn canonical_bootstrap_cmdname(raw: &str) -> String {
    let low = raw.to_ascii_lowercase();
    let pairs: &[(&str, usize)] = &[
        ("summarize", 2),
        ("tabulate", 2),
        ("correlate", 3),
        ("regress", 3),
        ("describe", 1),
        ("count", 3),
        ("mean", 4),
        ("proportion", 4),
        ("ratio", 3),
        ("total", 3),
        ("ttest", 5),
        ("logit", 4),
        ("probit", 4),
        ("pwcorr", 6),
    ];
    for &(full, min_len) in pairs {
        if low.len() >= min_len && full.starts_with(low.as_str()) {
            return full.to_string();
        }
    }
    raw.to_string()
}

pub(crate) fn stat_var_label(stat: &Stat) -> String {
    match &stat.source {
        StatSource::Coef(_) => {
            if stat.stripe.0.is_empty() {
                format!("_b[{}]", stat.stripe.1)
            } else {
                format!("[{}]_b[{}]", stat.stripe.0, stat.stripe.1)
            }
        }
        StatSource::Se(_) => {
            if stat.stripe.0.is_empty() {
                format!("_se[{}]", stat.stripe.1)
            } else {
                format!("[{}]_se[{}]", stat.stripe.0, stat.stripe.1)
            }
        }
        // `parse_exp_token` already stripped one outer balanced paren pair via `strip_parens`.
        StatSource::Expr(expr) => expr.trim().to_string(),
    }
}

fn save_replicates(
    session: &StataSession,
    spec: &SavingSpec,
    cmdname: &str,
    (stats, stripes, observed): (&[Stat], &[(String, String)], &[f64]),
    reps: &[Vec<f64>],
    chars: Vec<(&str, String)>,
) -> Result<(), SessionError> {
    let mut ds = StataDataset::new();
    ds.set_obs(reps.len())?;
    for (name, value) in chars {
        ds.set_characteristic("_dta", name, value);
    }
    if !cmdname.is_empty() {
        let dlab =
            crate::byte_text::truncate_label_bytes(format!("bootstrap: {cmdname}").as_bytes(), 80);
        ds.set_dataset_label_bytes(Some(dlab));
    }
    for (j, stat) in stats.iter().enumerate() {
        let col = if spec.double {
            ColumnData::Double(
                reps.iter()
                    .map(|r| PackedDouble::from_f64_lossy(r[j]))
                    .collect(),
            )
        } else {
            ColumnData::Float(
                reps.iter()
                    .map(|r| StataNum::from_f64(r[j]).to_packed_float())
                    .collect(),
            )
        };
        let mut var = StataVariable::new(stat.var.clone(), col);
        // What `bstat` reads back from a file of replicates.
        let expression = stat_var_label(stat);
        let (eq, name) = &stripes[j];
        let eq = if eq.is_empty() { "_" } else { eq };
        for (char_name, value) in [
            ("observed", crate::session::format_macro_number(observed[j])),
            ("expression", expression.clone()),
            ("coleq", eq.to_string()),
            ("colname", name.clone()),
        ] {
            ds.set_characteristic(stat.var.as_str(), char_name, value);
        }
        if !matches!(stat.source, StatSource::Expr(_)) {
            ds.set_characteristic(stat.var.as_str(), "is_eexp", "1");
        }
        let vlab = crate::byte_text::truncate_label_bytes(expression.as_bytes(), 80);
        if !vlab.is_empty() {
            var.set_label_bytes(Some(vlab));
        }
        ds.add_variable(var)?;
    }
    let mut resolved = session.lexical_path(&spec.path);
    if resolved.extension().is_none() {
        resolved = resolved.with_extension("dta");
    }
    let resolved = session.authorize_path(&resolved, crate::session::PathAccess::Write)?;
    crate::dataset::dta_io::write_dta_checked(&ds, &resolved, spec.replace)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pctile_matches_pctile_definition() {
        let x = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(pctile(&x, 50.0), 2.5);
        assert_eq!(pctile(&x, 2.5), 1.0);
        assert_eq!(pctile(&x, 97.5), 4.0);
        assert_eq!(pctile(&x, 30.0), 2.0);
    }

    #[test]
    fn lags_are_told_from_names_that_look_like_factor_operators() {
        for text in [
            "y L.x",
            "iL2.x",
            "ib2L.f",
            "2bnD.f",
            "ib(first)L(1/2).f",
            "coS.x",
        ] {
            assert!(has_lags(text), "{text}");
        }
        for text in [
            "y x, eform(bs.r)",
            "bd.x",
            "bl.x",
            "ib2.f",
            "\"L.x\"",
            "ml.x",
        ] {
            assert!(!has_lags(text), "{text}");
        }
    }

    /// The rule of the module documentation, written out as one sort of all units.
    #[test]
    fn units_are_sorted_by_stratum_index_and_tie() {
        let mut state = 7u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            // Few values, so that indexes and ties repeat, and the largest one below 1.
            ((state >> 33) % 32) as f64 / 31.0 * (1.0 - f64::EPSILON / 2.0)
        };
        for n in [0usize, 1, 2, 3, 40, 300] {
            for per_stratum in [1usize, 3, 1000] {
                let strata: Vec<usize> = (0..n).map(|i| i / per_stratum * 2).collect();
                let (u, tie): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (draw(), draw())).unzip();
                let group = |i: usize| {
                    let size = strata.iter().filter(|&&s| s == strata[i]).count() as f64;
                    (strata[i], (size * u[i]).floor() as usize)
                };
                let mut expected: Vec<usize> = (0..n).collect();
                expected.sort_by(|&a, &b| {
                    let by_group = group(a).cmp(&group(b));
                    by_group.then(tie[a].total_cmp(&tie[b]))
                });
                let (order, weights) = group_last_positions(&strata, &u, &tie);
                assert_eq!(order, expected);
                for (p, &weight) in weights.iter().enumerate() {
                    let same = |q: &usize| group(expected[*q]) == group(expected[p]);
                    let is_last = p + 1 == n || !same(&(p + 1));
                    let size = if is_last {
                        (0..n).filter(same).count()
                    } else {
                        0
                    };
                    assert_eq!(weight, size);
                }
            }
        }
    }

    #[test]
    fn a_replication_copies_only_the_variables_its_command_reads() {
        let mut session = StataSession::new(".");
        session
            .run_script("set obs 20\ngen y = _n\ngen x = y^2\ngen str5 s = \"a\"\ngen z = 1\n")
            .unwrap();
        session.set_processors(1).unwrap();
        let copied = std::sync::Mutex::new(Vec::new());
        let run = |session: &mut StataSession, command: &str| {
            let result = session.run_script(command).map(|_| ());
            let names = session.dataset().names_of_copied_columns().join(" ");
            copied.lock().unwrap().push(names);
            result
        };
        exec_bootstrap(&mut session, "r(mean), reps(2) bca: summarize x", &run).unwrap();
        let copied = copied.into_inner().unwrap();
        // One run on the data in memory, one for the count of the jackknife, 20 that leave one row out
        // and two samples.
        assert_eq!(copied.len(), 24);
        assert_eq!(copied[0], "y x s z");
        // The runs of the jackknife also read its markers of the rows.
        let copies_only_x = |names: &String| {
            let mut names = names.split(' ').filter(|name| !name.starts_with("__"));
            names.next() == Some("x") && names.next().is_none()
        };
        assert!(copied[1..].iter().all(copies_only_x), "{copied:?}");
        assert!(copied[22..].iter().all(|names| names == "x"), "{copied:?}");
    }

    #[test]
    fn a_break_in_a_replication_brings_the_data_back() {
        let mut session = StataSession::new(".");
        session
            .run_script("set obs 20\ngen x = 21 - _n\nsort x\n")
            .unwrap();
        let before = session.dataset().clone();
        let runs = AtomicUsize::new(0);
        let run = |session: &mut StataSession, command: &str| {
            let earlier = runs.fetch_add(1, Relaxed);
            session.run_script("replace x = 0 in 1\ncapture gen y = 1\n")?;
            session.run_script(command)?;
            if earlier == 2 {
                return Err(SessionError::interrupted());
            }
            Ok(())
        };
        let result = exec_bootstrap(&mut session, "r(mean), reps(5): summarize x", &run);
        assert!(result.unwrap_err().is_interrupted());
        assert_eq!(runs.into_inner(), 3);
        assert_eq!(*session.dataset(), before);
    }

    #[test]
    fn exp_list_parses_equations_names_and_blankets() {
        let items = parse_exp_list("(sl: _b[x]) diff=(_b[x]-_b[_cons]) _b[x] _b").unwrap();
        assert_eq!(items.len(), 4);
        assert!(
            matches!(&items[0], ExpItem::Expr { eq: Some(e), name: None, text } if e == "sl" && text == "_b[x]")
        );
        assert!(
            matches!(&items[1], ExpItem::Expr { eq: None, name: Some(n), text } if n == "diff" && text == "_b[x]-_b[_cons]")
        );
        assert!(matches!(
            &items[3],
            ExpItem::Blanket {
                se: false,
                eq: None
            }
        ));
    }

    /// Black-box Stata 19.5, `set seed 123` on 10 observations: `bsample, weight(w)` leaves
    /// frequencies 1 1 0 1 0 2 2 1 1 1 (by `id`).
    #[test]
    fn unclustered_bsample_matches_stata_seed_123() {
        let mut session = StataSession::new(".");
        session
            .run_script(
                "set obs 10\ngen int id = _n\ngen int w = .\nset seed 123\nbsample, weight(w)\n",
            )
            .unwrap();
        let ds = session.dataset();
        let w: Vec<f64> = (0..10)
            .map(|r| match ds.variable("w").unwrap().data().get_num(r) {
                Some(StataNum::Finite(v)) => v,
                _ => f64::NAN,
            })
            .collect();
        let mut by_id = vec![0.0; 10];
        for (r, &wr) in w.iter().enumerate() {
            if let Some(StataNum::Finite(id)) = ds.variable("id").unwrap().data().get_num(r) {
                by_id[id as usize - 1] = wr;
            }
        }
        assert_eq!(
            by_id,
            vec![1.0, 1.0, 0.0, 1.0, 0.0, 2.0, 2.0, 1.0, 1.0, 1.0]
        );
    }
}
