//! Pure-Rust time-series commands: `corrgram`, `varsoc`, `var` (vector autoregression), `prais`,
//! `wntestq`, `dfgls`, `tsreport` and `_ts`, black-box verified against StataNow/SE 19.5.

mod exogenous;

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::ops::{Range, RangeInclusive};

use rustata_mata::pair_sums::{PairSums, WeightOrder};
use rustata_mata::projections::residuals;

use crate::commands::data::exec_sort;
use crate::commands::data_glue::{norm_cdf, norm_inv};
use crate::commands::panel::mackinnon_p;
use crate::commands::{
    eval_row_mask, extract_if_in, parse_options, resolve_varlist, split_options,
    split_options_relocated,
};
use crate::dataset::ts_ops::{canonical_term, materialize_ts_columns, ts_delta, with_ts_columns};
use crate::dataset::{ColumnData, PackedDouble, StataDataset, StataNum, StataVariable};
use crate::estimation::autocorrelation::Series;
use crate::estimation::exec_regress;
use crate::estimation::factor::{FactorAtom, FittedComponent, FittedDesignSpec, InteractionTerm};
use crate::estimation::lagged::{Periods, pair_sums, solve_each, values_at};
use crate::estimation::margins::is_valid_numeric_stata_fmt;
use crate::estimation::ml_common::{
    ModelDataSpec, abbrev, build_model_data, chi2_tail, cluster_groups, embed,
    extract_depvar_from_term, f_tail, invert_sym, kept_values, parse_and_validate_varlist_ltr, put,
    resolve_vce_cluster_var, screen_collinear, sym_eigen, sym_invsym_pivoted,
    validate_syntax_if_in_weight, wald_invsym,
};
use crate::estimation::multivariate_tables::{LagOrders, number};
use crate::estimation::nested_fits::{NestedFit, basis_of, nested_fits, sweep};
use crate::estimation::result::{
    DisplayOptions, EstimationResult, PredictionLink, is_level_option, parse_level_option,
    two_sided_tail,
};
use crate::estimation::sample::{SampleIndexMap, WeightKind, extract_weight_clause_with_default};
use crate::estimation::statsby::cell_is_missing;
use crate::estimation::timeseries::exogenous::kept_exogenous;
use crate::runtime::ado_loader::{
    OptionToken, VarlistRules, exec_syntax, expand_numlist, expand_varlist, split_option_tokens,
};
use crate::runtime::ado_spine::confidence_level;
use crate::runtime::expr_ext::{format_display, parse_stata_real};
use crate::session::column_summary::compensated_sum;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

/// The panel and the time of a row in one number, for lags: `l` periods before `key` is
/// `key - declared.periods(l)`. Times that are no whole number of periods apart never meet.
pub(crate) type SeriesKey = i128;

/// One unit of the time variable in a [`SeriesKey`]: a clock counts milliseconds, so a period can
/// be billions of them, and a time that is not whole stays apart from its neighbours.
const UNIT: f64 = 1024.0;

/// The distance of two panels in a [`SeriesKey`], farther than any time or lag reaches.
const PANEL_STRIDE: SeriesKey = 1 << 90;

/// The rows of the data in the order of panel and time, for the commands that want one series.
///
/// Black-box Stata 19.5: a row whose panel is missing stays, and each missing value (`.`, `.a`, ...)
/// is a panel of its own for lags, but does not count as a second panel. A text variable is only
/// found where the name of a dropped panel is short for it: the rows are sorted by it, and lags run
/// on as long as the time goes up.
pub(crate) struct DeclaredSeries {
    pub(crate) time: String,
    /// One period in a [`SeriesKey`].
    pub(crate) period: SeriesKey,
    /// The first time of the data.
    pub(crate) origin: f64,
    /// Per row its key, `None` without a time.
    pub(crate) keys: Vec<Option<SeriesKey>>,
    /// Per row the number of its panel.
    pub(crate) panels: Vec<usize>,
    /// Per panel whether it counts as one, unlike missing values and text.
    counts: Vec<bool>,
    pub(crate) text: bool,
    /// Whether a panel has a time twice, in any row of the data.
    pub(crate) repeats: bool,
    /// Whether two times of a panel are nearer than a period, in any row of the data.
    pub(crate) near: bool,
}

impl DeclaredSeries {
    pub(crate) fn read(data: &StataDataset) -> Result<Self, SessionError> {
        let time = data.ts_var().map_or("", str::trim).to_string();
        if time.is_empty() {
            return Err(time_not_set());
        }
        let period = ((ts_delta(data) * UNIT).round() as SeriesKey).max(1);
        let times = data
            .variable(&time)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {time} not found")))?;
        if !times.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch("the time variable is a text"));
        }
        let panel = declared_panel(data)?;
        let text = panel.is_some_and(|panel| !panel.storage_type().is_numeric());
        let panel = panel.map(StataVariable::data);
        let n = data.n_obs();
        let at = |row| match times.data().get_num(row) {
            Some(StataNum::Finite(value)) => Some(value),
            _ => None,
        };
        let origin = (0..n).filter_map(at).reduce(f64::min).unwrap_or(0.0);
        // Even a senseless time stays in its panel.
        let step = |value: f64| (((value - origin) * UNIT).round() as SeriesKey).min(1 << 80);
        let mut rows: Vec<_> = (0..n).map(|row| (row, at(row).map(step))).collect();
        let by_panel = |a: usize, b: usize| panel.map_or(Ordering::Equal, |p| p.cmp_rows(a, b));
        // Rows without a time are the last of their panel.
        let place = |step: Option<SeriesKey>| (step.is_none(), step);
        rows.sort_by(|a, b| by_panel(a.0, b.0).then(place(a.1).cmp(&place(b.1))));

        let (mut keys, mut panels) = (vec![None; n], vec![0; n]);
        let (mut counts, mut repeats, mut near) = (Vec::new(), false, false);
        for (i, &(row, step)) in rows.iter().enumerate() {
            let before = i.checked_sub(1).map(|i| rows[i]);
            let follows = before.is_some_and(|(other, earlier)| match text {
                true => place(earlier) <= place(step),
                false => by_panel(other, row).is_eq(),
            });
            if follows {
                let by = step.zip(before.and_then(|b| b.1)).map(|(at, b)| at - b);
                repeats |= by == Some(0);
                near |= by.is_some_and(|by| by < period);
            } else {
                let value = panel.and_then(|p| p.get_num(row));
                counts.push(matches!(value, Some(StataNum::Finite(_))));
            }
            panels[row] = counts.len() - 1;
            let start = panels[row] as SeriesKey * PANEL_STRIDE;
            keys[row] = step.map(|step| start + step);
        }
        Ok(Self {
            time,
            period,
            origin,
            keys,
            panels,
            counts,
            text,
            repeats,
            near,
        })
    }

    /// The same for a sample that must not have several panels, nor a time twice in the data.
    pub(crate) fn of_one_panel(data: &StataDataset, mask: &[bool]) -> Result<Self, SessionError> {
        let series = Self::read(data)?;
        series.check_one_panel(mask)?;
        if series.repeats {
            return Err(repeated_times());
        }
        Ok(series)
    }

    /// r(459) if `mask` has rows of several panels, with a time or without one.
    pub(crate) fn check_one_panel(&self, mask: &[bool]) -> Result<(), SessionError> {
        let picked = self.panels.iter().zip(mask).filter(|(_, on)| **on);
        let mut counted = picked
            .map(|(panel, _)| *panel)
            .filter(|&panel| self.counts[panel]);
        let first = counted.next();
        if counted.any(|panel| Some(panel) != first) {
            return Err(not_one_panel());
        }
        Ok(())
    }

    /// Stops if one of `rows` shares its panel and its missing time with another row of `chain`.
    ///
    /// Black-box Stata 19.5: in some commands such rows are neighbours at every lag, in the order
    /// that a sort happens to leave them in, whether they are in the sample or not.
    pub(crate) fn check_missing_times(
        &self,
        data: &StataDataset,
        rows: impl Iterator<Item = usize>,
        chain: impl Iterator<Item = usize>,
    ) -> Result<(), SessionError> {
        let times = data.variable(&self.time).map(StataVariable::data);
        let missing = |row: usize| match times.and_then(|t| t.get_num(row)) {
            Some(StataNum::Missing(code)) => Some((self.panels[row], code)),
            _ => None,
        };
        let picked: Vec<_> = rows.filter_map(missing).collect();
        if picked.is_empty() {
            return Ok(());
        }
        let mut seen = BTreeMap::new();
        for place in chain.filter_map(missing) {
            *seen.entry(place).or_insert(0) += 1;
        }
        if picked.iter().any(|place| seen[place] > 1) {
            let text = "lags among rows of a panel that have the same missing time";
            return Err(SessionError::not_implemented(text));
        }
        Ok(())
    }

    /// The rows of `mask` that have a time, with their keys.
    pub(crate) fn sample<'a>(
        &'a self,
        mask: &'a [bool],
    ) -> impl Iterator<Item = (usize, SeriesKey)> + 'a {
        let rows = self.keys.iter().zip(mask).enumerate();
        rows.filter_map(|(row, (key, on))| key.filter(|_| *on).map(|key| (row, key)))
    }

    /// The rows of `mask` that have a time, each after the short number of its period, ascending.
    /// Times that are no whole number of periods apart are series of their own. A lag is shorter
    /// than the sample, so a longer gap, as between panels, needs no more.
    pub(crate) fn short_steps(&self, mask: &[bool]) -> Vec<(i64, usize)> {
        let place = |(row, t)| (t % self.period, t, row);
        let mut keys: Vec<_> = self.sample(mask).map(place).collect();
        if !keys.is_sorted() {
            keys.sort_unstable();
        }
        let gap = keys.len() as i64 + 1;
        let (mut step, mut before) = (0, None);
        let short = keys.into_iter().map(|(phase, key, row)| {
            step += before.map_or(0, |(other, b)| {
                let by = i64::try_from((key - b) / self.period).unwrap_or(gap);
                if other == phase { by.min(gap) } else { gap }
            });
            before = Some((phase, key));
            (step, row)
        });
        short.collect()
    }

    /// All rows of the panels of `mask`, with their keys: where its lags can be.
    pub(crate) fn around<'a>(
        &'a self,
        mask: &[bool],
    ) -> impl Iterator<Item = (usize, SeriesKey)> + 'a {
        let mut used = vec![false; self.counts.len()];
        for (row, _) in self.sample(mask) {
            used[self.panels[row]] = true;
        }
        let rows = self.keys.iter().enumerate();
        let rows = rows.filter_map(|(row, key)| key.map(|key| (row, key)));
        rows.filter(move |(row, _)| used[self.panels[*row]])
    }

    /// The time of `key` since the first one of the data.
    fn since(key: SeriesKey) -> SeriesKey {
        key % PANEL_STRIDE
    }

    /// The periods from the first time of the data to the one of `key`.
    pub(crate) fn step(&self, key: SeriesKey) -> f64 {
        Self::since(key) as f64 / self.period as f64
    }

    pub(crate) fn periods(&self, lag: usize) -> SeriesKey {
        lag as SeriesKey * self.period
    }

    /// The first and the last time of `keys`.
    fn range(&self, keys: &[SeriesKey]) -> (f64, f64) {
        let time = |since: Option<SeriesKey>| self.origin + since.unwrap_or(0) as f64 / UNIT;
        let times = || keys.iter().map(|&key| Self::since(key));
        (time(times().min()), time(times().max()))
    }
}

fn repeated_times() -> SessionError {
    SessionError::runtime(451, "repeated time values in sample")
}

/// The rows of `mask` in which the variable `name` has a number.
pub(crate) fn rows_with_numbers(data: &StataDataset, mask: &[bool], name: &str) -> Vec<bool> {
    let column = data.variable(name).map(StataVariable::data);
    let number = |row| column.and_then(|c| c.get_num(row));
    let rows = mask.iter().enumerate();
    rows.map(|(row, on)| *on && matches!(number(row), Some(StataNum::Finite(_))))
        .collect()
}

/// The sums of products of all pairs of `columns` with `n` rows, divided by `n`, as a matrix.
fn mean_products(columns: &[Cow<'_, [f64]>], n: usize) -> Vec<f64> {
    let k = columns.len();
    let sums = pair_sums(columns, n, -0.0);
    let cell = |at: usize| {
        let (a, b) = (at / k, at % k);
        sums.get(a.max(b), a.min(b)) / n as f64
    };
    (0..k * k).map(cell).collect()
}

/// The coefficients and the inverse of `X'X`.
fn solve_normal_equations(xtx: &[f64], xty: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let p = xty.len();
    let inv = invert_sym(xtx, p)?;
    let mut beta = vec![0.0_f64; p];
    for a in 0..p {
        let mut s = 0.0;
        for b in 0..p {
            s += inv[a * p + b] * xty[b];
        }
        beta[a] = s;
    }
    Some((beta, inv))
}

/// Determinant of a `k x k` row-major matrix via Gaussian elimination with partial pivoting.
fn matrix_det(a: &[f64], k: usize) -> Option<f64> {
    if k == 0 {
        return Some(1.0);
    }
    let mut m = a.to_vec();
    let mut det = 1.0_f64;
    for col in 0..k {
        let mut piv = col;
        let mut best = m[col * k + col].abs();
        for r in (col + 1)..k {
            let v = m[r * k + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !best.is_finite() || best <= 1e-30 {
            return None;
        }
        if piv != col {
            for c in col..k {
                m.swap(col * k + c, piv * k + c);
            }
            det = -det;
        }
        let diag = m[col * k + col];
        det *= diag;
        for r in (col + 1)..k {
            let factor = m[r * k + col] / diag;
            for c in (col + 1)..k {
                m[r * k + c] -= factor * m[col * k + c];
            }
        }
    }
    Some(det)
}

/// Execute `corrgram varname [if] [in] [, lags(#) noplot]`.
///
/// Black-box Stata 19.5 semantics:
/// - `ac_k = sum_t (y_t - ybar)(y_{t-k} - ybar) / sum_t (y_t - ybar)^2`
/// - `pac_k` = coefficient on `L{k}.y` in OLS of `y_t` on `L1.y ... Lk.y` and `_cons`
/// - `Q_m = n * (n + 2) * sum_{k=1}^m ac_k^2 / (n - k)` with `p_m = chi2tail(m, Q_m)`
/// - Posts `r(lags)`, `r(ac1..k)`, `r(pac1..k)`, `r(q1..k)`, `r(p1..k)`, and `1 x k`
///   matrices `r(AC)`, `r(PAC)`, `r(Q)`, `r(P)`.
pub fn exec_corrgram(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut lags_opt: Option<usize> = None;
    let mut use_yw = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if !l.is_empty() && "lags".starts_with(&l) {
            let v: usize = opt
                .arg
                .as_deref()
                .unwrap_or("")
                .trim()
                .parse()
                .map_err(|_| SessionError::syntax("lags() must be a positive integer"))?;
            lags_opt = Some(v);
        } else if l == "noplot" {
            // Display flag accepted.
        } else if l == "yw" {
            use_yw = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (var_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), var_raw.trim(), false)?;
    let [vname] = vars.as_slice() else {
        return Err(SessionError::syntax("corrgram requires one variable"));
    };
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    // Black-box Stata 19.5: rows without a number count for r(459), and with `yw`, which ignores
    // `if` and `in` for the partial autocorrelations, all rows do.
    let every_row = vec![true; mask.len()];
    let counted = if use_yw { &every_row } else { &mask };
    let declared = DeclaredSeries::of_one_panel(session.dataset(), counted)?;
    let mask = rows_with_numbers(session.dataset(), &mask, vname);
    let col = session
        .dataset()
        .variable(vname)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
    let numbers = |mask: &[bool]| {
        let number = |(step, row)| match col.data().get_num(row) {
            Some(StataNum::Finite(v)) => Some((step, v)),
            _ => None,
        };
        let steps = declared.short_steps(mask).into_iter();
        Series::new(steps.filter_map(number))
    };
    let series = numbers(&mask);
    let n = series.len();
    if n < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    // Black-box Stata 19.5: default lags = `min(floor(N/2) - 2, 40)` (>= 1); explicit
    // `lags() >= N` fails with `r(498)`.
    let max_default = (n / 2).saturating_sub(2).clamp(1, 40).min(n - 1);
    if let Some(req) = lags_opt
        && (req == 0 || req >= n)
    {
        return Err(SessionError::runtime(
            if req == 0 { 198 } else { 498 },
            format!("lags({req}) out of range for {n} observations"),
        ));
    }
    let n_lags = lags_opt.unwrap_or(max_default);

    let nf = n as f64;
    let acs = series.autocorrelations(n_lags);
    let mut qs = Vec::with_capacity(n_lags);
    let mut ps = Vec::with_capacity(n_lags);
    let mut q_acc = 0.0_f64;
    for (k, &ac) in (1..).zip(&acs) {
        if ac.is_finite() {
            q_acc += (ac * ac) / ((n - k) as f64);
            let qv = nf * (nf + 2.0) * q_acc;
            qs.push(qv);
            ps.push(chi2_tail(k as f64, qv));
        } else {
            qs.push(f64::NAN);
            ps.push(f64::NAN);
        }
    }
    let mut pacs = Vec::with_capacity(n_lags);
    if !use_yw {
        // PAC(k): OLS of y_t on L1.y ... Lk.y and _cons.
        pacs = series.partial_autocorrelations(n_lags, |sums| {
            let (xx, xy) = sums.normal_equations();
            let (b, _) = solve_normal_equations(&xx, &xy)?;
            Some(b[sums.lags - 1])
        });
    } else {
        // Yule-Walker PACF via Levinson-Durbin recursion on the autocorrelations of all rows.
        let acs = numbers(&every_row).autocorrelations(n_lags);
        let mut prev_phi: Vec<f64> = Vec::new();
        for k in 1..=n_lags {
            let r_k = acs[k - 1];
            if !r_k.is_finite() {
                pacs.push(f64::NAN);
                prev_phi.clear();
                continue;
            }
            if k == 1 {
                pacs.push(r_k);
                prev_phi = vec![r_k];
            } else if prev_phi.len() == k - 1 {
                let mut num = r_k;
                let mut den = 1.0;
                for j in 1..k {
                    num -= prev_phi[j - 1] * acs[k - 1 - j];
                    den -= prev_phi[j - 1] * acs[j - 1];
                }
                let phi_kk = if den.abs() > 1e-15 {
                    num / den
                } else {
                    f64::NAN
                };
                pacs.push(phi_kk);
                let mut next_phi = Vec::with_capacity(k);
                for j in 1..k {
                    next_phi.push(prev_phi[j - 1] - phi_kk * prev_phi[k - 1 - j]);
                }
                next_phi.push(phi_kk);
                prev_phi = next_phi;
            } else {
                pacs.push(f64::NAN);
            }
        }
    }

    if session.output_enabled() {
        session.write_output_line(" LAG       AC       PAC      Q     Prob>Q");
        session.write_output_line("-----------------------------------------");
        for k in 0..n_lags {
            session.write_output_line(&format!(
                "{:>4}   {:>8.4}  {:>8.4} {:>8.3} {:>7.4}",
                k + 1,
                acs[k],
                pacs[k],
                qs[k],
                ps[k]
            ));
        }
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("lags", StataScalar::Float(n_lags as f64));
    for k in 0..n_lags {
        let idx = k + 1;
        r.set_scalar(format!("ac{idx}"), StataScalar::from_f64(acs[k]));
        r.set_scalar(format!("pac{idx}"), StataScalar::from_f64(pacs[k]));
        r.set_scalar(format!("q{idx}"), StataScalar::from_f64(qs[k]));
        r.set_scalar(format!("p{idx}"), StataScalar::from_f64(ps[k]));
    }
    let col_stripes: Vec<(String, String)> = (1..=n_lags)
        .map(|k| (String::new(), format!("lag{k}")))
        .collect();
    let row_stripe = vec![(String::new(), "r1".to_string())];
    let mk = |vals: &[f64]| {
        StataMatrix::new(
            1,
            n_lags,
            row_stripe.clone(),
            col_stripes.clone(),
            vals.iter()
                .map(|&v| {
                    if v.is_finite() {
                        MatrixCell::Finite(v)
                    } else {
                        MatrixCell::Missing(StataMissing::Dot)
                    }
                })
                .collect(),
        )
    };
    r.set_matrix("AC", mk(&acs));
    r.set_matrix("PAC", mk(&pacs));
    r.set_matrix("Q", mk(&qs));
    r.set_matrix("P", mk(&ps));
    Ok(())
}

/// The series of `var`, `varsoc` and `vecrank` in the order of panel and time.
struct VarSeries {
    declared: DeclaredSeries,
    /// The rows in which every endogenous variable is known, also those outside the sample.
    periods: Periods,
    /// The endogenous variables in these rows.
    endog: Vec<Vec<f64>>,
    /// The observations of the sample: their places in `periods`, and their rows in the dataset.
    places: Vec<usize>,
    rows: Vec<usize>,
    /// The exogenous variables in the sample.
    exog: Vec<Vec<f64>>,
}

impl VarSeries {
    /// The observations with all of the `lags`, by their number in the sample.
    fn with_lags(&self, lags: impl Iterator<Item = usize> + Clone) -> Vec<usize> {
        (self.periods).with_lags(&self.places, lags, self.declared.period)
    }

    fn key(&self, observation: usize) -> SeriesKey {
        self.periods.at(self.places[observation])
    }

    /// Leave the exogenous variables out that are not `kept`. Their rows stay out of the sample.
    fn keep_exogenous(&mut self, kept: &[bool]) {
        let mut kept = kept.iter();
        self.exog.retain(|_| kept.next() == Some(&true));
    }
}

/// The unfiltered endogenous series (used for pre-sample lags regardless of `if`/`in` or missing
/// `exog`) and the estimation sample.
fn var_series(
    session: &StataSession,
    endog: &[String],
    exog: &[String],
    mask: &[bool],
    untimed: bool,
) -> Result<VarSeries, SessionError> {
    let ds = session.dataset();
    let declared = DeclaredSeries::read(ds)?;
    if declared.text {
        return Err(SessionError::type_mismatch("the panel variable is a text"));
    }
    // Black-box Stata 19.5: in a panel, the times of all rows of the data have to be a period or
    // more apart.
    if declared.near {
        return Err(repeated_times());
    }
    let columns = |names: &[String]| -> Result<Vec<Vec<f64>>, SessionError> {
        names.iter().map(|name| numbers(session, name)).collect()
    };
    let (endog, exog) = (columns(endog)?, columns(exog)?);
    let has = |of: &[Vec<f64>], row: usize| of.iter().all(|values| !values[row].is_nan());
    // `vecrank` leaves rows without a time out, `var` and `varsoc` do not. A neighbour is only one
    // if it has the numbers that are lagged.
    if untimed {
        let lagged = (0..mask.len()).filter(|&row| has(&endog, row));
        let picked = (lagged.clone()).filter(|&row| mask[row] && has(&exog, row));
        declared.check_missing_times(ds, picked, lagged)?;
    }
    let known = declared.around(mask).filter(|&(row, _)| has(&endog, row));
    let (periods, known) = Periods::new(known.map(|(row, key)| (key, row)).collect());
    let sample = known.iter().copied().enumerate();
    let (places, rows): (Vec<usize>, Vec<usize>) = sample
        .filter(|&(_, row)| mask[row] && has(&exog, row))
        .unzip();
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let at = |rows: &[usize], values: &Vec<f64>| rows.iter().map(|&row| values[row]).collect();
    Ok(VarSeries {
        declared,
        periods,
        endog: endog.iter().map(|values| at(&known, values)).collect(),
        exog: exog.iter().map(|values| at(&rows, values)).collect(),
        places,
        rows,
    })
}

/// Unrestricted vector autoregressions on the same observations, with some of the `lags`.
struct VarModels<'a> {
    series: &'a VarSeries,
    /// The observations with all lags that are required.
    sample: Vec<usize>,
    /// Their times since the first one of the data, ascending.
    times: Vec<SeriesKey>,
    lags: Vec<usize>,
    include_cons: bool,
    /// Regressors that every model has.
    n_always: usize,
    /// For each variable its lags, the exogenous variables, the constant, and the variables.
    columns: Vec<Cow<'a, [f64]>>,
    sums: PairSums,
}

struct VarFit {
    p_per_eq: usize,
    b_per_eq: Vec<Vec<f64>>,
    xtx_inv: Vec<f64>,
    /// The sum of squared residuals of each equation.
    rss: Vec<f64>,
    sigma_ml: Vec<f64>,
    sigma_out: Vec<f64>,
    det_sigma: f64,
    det_sigma_ml: f64,
    ll: f64,
    fpe: f64,
    aic: f64,
    hqic: f64,
    sbic: f64,
}

impl<'a> VarModels<'a> {
    /// The models with at least the first `fewest` of `lags`, on the observations with all of them.
    ///
    /// The regressors of a model are some of those of the largest one, so its sums of products are,
    /// too: they are added up once.
    fn new(series: &'a VarSeries, mut lags: Vec<usize>, fewest: usize, include_cons: bool) -> Self {
        let k = series.endog.len();
        let sample = series.with_lags(lags.iter().copied());
        let n = sample.len();
        let n_always = series.exog.len() + usize::from(include_cons);
        // Models with as many regressors as observations are refused.
        let most = n.saturating_sub(n_always + 1) / k;
        lags.truncate(if most < fewest { 0 } else { most });
        let places: Vec<usize> = sample.iter().map(|&i| series.places[i]).collect();
        let period = series.declared.period;
        let earlier = |&lag: &usize| series.periods.lagged(&places, lag, period);
        let by_lag: Vec<Vec<usize>> = lags.iter().map(earlier).collect();
        let mut columns: Vec<Cow<'a, [f64]>> = Vec::new();
        for values in &series.endog {
            columns.extend(by_lag.iter().map(|places| values_at(values, places)));
        }
        columns.extend(series.exog.iter().map(|x| values_at(x, &sample)));
        if include_cons {
            columns.push(Cow::Owned(vec![1.0; n]));
        }
        columns.extend(series.endog.iter().map(|y| values_at(y, &places)));
        let sums = pair_sums(&columns, n, 0.0);
        let time = |&i: &usize| DeclaredSeries::since(series.key(i));
        let mut times: Vec<SeriesKey> = sample.iter().map(time).collect();
        times.sort_unstable();
        Self {
            series,
            sample,
            times,
            lags,
            include_cons,
            n_always,
            columns,
            sums,
        }
    }

    fn n_obs(&self) -> usize {
        self.sample.len()
    }

    /// The equation of each variable, as columns.
    fn outcomes(&self) -> Range<usize> {
        self.columns.len() - self.series.endog.len()..self.columns.len()
    }

    /// Fit the model with the first `lags` lags, none of them for a constant and `exog()` only.
    fn fit(&self, lags: usize, dfk: bool, lutstats: bool) -> Result<VarFit, SessionError> {
        let (k, t_eff) = (self.series.endog.len(), self.n_obs());
        let p_per_eq = k.saturating_mul(lags).saturating_add(self.n_always);
        if t_eff <= p_per_eq || t_eff < 2 {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        // Rows of several panels are one sample as long as the times that are left are a period or
        // more apart: the times count, whichever panel they are of.
        let period = self.series.declared.period;
        if self.times.windows(2).any(|w| w[1] - w[0] < period) {
            return Err(repeated_times());
        }
        let outcomes: Vec<usize> = self.outcomes().collect();
        let own_lags = |eq: usize| (0..lags).map(move |lag| eq * self.lags.len() + lag);
        let always = outcomes[0] - self.n_always..outcomes[0];
        let used: Vec<usize> = (0..k).flat_map(own_lags).chain(always).collect();
        let (b_per_eq, xtx_inv) = solve_each(&self.sums, &used, &outcomes)
            .ok_or_else(|| SessionError::runtime(498, "var: singular regressor matrix"))?;
        let regressors: Vec<&[f64]> = used.iter().map(|&j| &*self.columns[j]).collect();
        let (resid_cols, rss): (Vec<Cow<'_, [f64]>>, Vec<f64>) = outcomes
            .iter()
            .zip(&b_per_eq)
            .map(|(&y, b)| {
                let (residuals, rss) = residuals(&regressors, b, &self.columns[y]);
                (Cow::Owned(residuals), rss)
            })
            .unzip();

        let tf = t_eff as f64;
        let sigma_ml = mean_products(&resid_cols, t_eff);
        let df_resid = (t_eff - p_per_eq) as f64;
        let df_scale = if dfk { tf / df_resid } else { 1.0 };
        let sigma_out: Vec<f64> = sigma_ml.iter().map(|&v| v * df_scale).collect();
        let det_sigma_ml = matrix_det(&sigma_ml, k)
            .filter(|&d| d > 0.0)
            .ok_or_else(|| SessionError::runtime(498, "var: singular residual covariance"))?;
        let det_sigma = if dfk {
            matrix_det(&sigma_out, k)
                .filter(|&d| d > 0.0)
                .unwrap_or(det_sigma_ml)
        } else {
            det_sigma_ml
        };
        let kf = k as f64;
        let ll = -0.5 * tf * (kf * (1.0 + (2.0 * std::f64::consts::PI).ln()) + det_sigma_ml.ln());
        let fpe = if tf > (p_per_eq as f64) {
            det_sigma_ml * ((tf + p_per_eq as f64) / (tf - p_per_eq as f64)).powi(k as i32)
        } else {
            f64::NAN
        };
        let (aic, hqic, sbic) = if lutstats {
            let lag_parms = (lags * k * k) as f64;
            let ln_det = det_sigma_ml.ln();
            (
                ln_det + 2.0 * lag_parms / tf,
                ln_det + 2.0 * tf.ln().ln() * lag_parms / tf,
                ln_det + tf.ln() * lag_parms / tf,
            )
        } else {
            let total_parms = (k * p_per_eq) as f64;
            (
                -2.0 * ll / tf + 2.0 * total_parms / tf,
                -2.0 * ll / tf + 2.0 * tf.ln().ln() * total_parms / tf,
                -2.0 * ll / tf + tf.ln() * total_parms / tf,
            )
        };
        Ok(VarFit {
            p_per_eq,
            b_per_eq,
            xtx_inv,
            rss,
            sigma_ml,
            sigma_out,
            det_sigma,
            det_sigma_ml,
            ll,
            fpe,
            aic,
            hqic,
            sbic,
        })
    }

    /// The statistics of equation `eq` in `fit`.
    fn equation(&self, fit: &VarFit, eq: usize, dfk: bool) -> VarEquation {
        let y = &self.columns[self.outcomes().start + eq];
        let (tf, p_per_eq) = (self.n_obs() as f64, fit.p_per_eq);
        let df_resid = (self.n_obs() - p_per_eq) as f64;
        let (rss, beta) = (fit.rss[eq], &fit.b_per_eq[eq]);
        let tss: f64 = if self.include_cons {
            let ymean = y.iter().sum::<f64>() / tf;
            y.iter().map(|&v| (v - ymean).powi(2)).sum()
        } else {
            y.iter().map(|&v| v * v).sum()
        };
        let s2_ml = rss / tf;
        let s2_eq = rss / if dfk { df_resid } else { tf };
        // Wald chi2 for all non-constant parameters.
        let m_slopes = p_per_eq - usize::from(self.include_cons);
        let chi2 = if m_slopes > 0 && s2_eq > 0.0 {
            let mut v_sub = vec![0.0; m_slopes * m_slopes];
            for a in 0..m_slopes {
                for b in 0..m_slopes {
                    v_sub[a * m_slopes + b] = s2_eq * fit.xtx_inv[a * p_per_eq + b];
                }
            }
            if let Some(vinv) = invert_sym(&v_sub, m_slopes) {
                let mut q = 0.0;
                for a in 0..m_slopes {
                    for b in 0..m_slopes {
                        q += beta[a] * vinv[a * m_slopes + b] * beta[b];
                    }
                }
                q.max(0.0)
            } else {
                f64::NAN
            }
        } else {
            0.0
        };
        VarEquation {
            // Black-box Stata 19.5 (`var`): equation RMSE is always small-sample `sqrt(RSS / (T - k))`.
            rmse: (rss / df_resid).sqrt(),
            r2: if tss > 0.0 { 1.0 - rss / tss } else { 0.0 },
            ll: -0.5 * tf * ((2.0 * std::f64::consts::PI).ln() + s2_ml.max(1e-300).ln() + 1.0),
            chi2,
        }
    }

    /// The first and the last time.
    fn time_range(&self) -> (f64, f64) {
        self.series.declared.range(&self.times)
    }

    /// Black-box Stata 19.5: `e(N_gaps)` counts the number of contiguous gap intervals in the
    /// estimation sample, not the total number of missing time slots.
    fn n_gaps(&self) -> usize {
        let period = self.series.declared.period;
        let pairs = self.times.windows(2);
        pairs.filter(|w| w[1] - w[0] > period).count()
    }
}

struct VarEquation {
    rmse: f64,
    r2: f64,
    ll: f64,
    chi2: f64,
}

/// Resolve a varlist that may include Stata time-series operators (`L.x`, `D.y`, etc.),
/// materializing temporary TS columns inside an active [`with_ts_columns`] scope.
fn resolve_ts_varlist(session: &mut StataSession, raw: &str) -> Result<Vec<String>, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    // `L(0/2).x` and `L.(x z)` stand for several variables.
    let listed = match trimmed.contains('(') {
        true => expand_varlist(
            session,
            trimmed,
            VarlistRules {
                ts: true,
                fv: false,
            },
        )?
        .join(" "),
        false => trimmed.to_string(),
    };
    let expanded = crate::estimation::factor::expand_plain_wildcards(session.dataset(), &listed)?;
    let mut names = Vec::new();
    for tok in expanded.split_whitespace() {
        let resolved = canonical_term(&crate::estimation::factor::resolve_term_abbrevs(
            session.dataset(),
            tok,
        ));
        names.push(resolved);
    }
    materialize_ts_columns(session, &names)?;
    for name in &names {
        if session.dataset().variable(name).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {name} not found"),
            ));
        }
    }
    Ok(names)
}

/// Execute `varsoc depvarlist [if] [in] [, maxlag(#) exog(varlist) lutstats level(#)]`.
pub fn exec_varsoc(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_varsoc_inner(session, rest))
}

fn exec_varsoc_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut maxlag: Option<usize> = None;
    let mut exog_vars: Vec<String> = Vec::new();
    let mut noconstant = false;
    let mut lutstats = false;
    let mut level = confidence_level(session);
    let mut separator = 0;
    let mut of_estimates = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if "maxlag".starts_with(&l) {
            let value = opt.arg.as_deref().unwrap_or("").trim().parse();
            maxlag = Some(
                value
                    .map_err(|_| SessionError::syntax("maxlag() must be a nonnegative integer"))?,
            );
        } else if l.len() >= 2 && "exog".starts_with(&l) && exog_vars.is_empty() {
            exog_vars = resolve_ts_varlist(session, opt.arg.as_deref().unwrap_or(""))?;
        } else if l.len() >= 6 && "noconstant".starts_with(&l) && opt.arg.is_none() {
            noconstant = true;
        } else if l.len() >= 3 && "lutstats".starts_with(&l) && opt.arg.is_none() {
            lutstats = true;
        } else if crate::estimation::result::is_level_option(&l) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if l.len() >= 3 && "separator".starts_with(&l) {
            let value = opt.arg.as_deref().unwrap_or("").trim().parse();
            separator = value.map_err(|_| {
                SessionError::runtime(
                    125,
                    "separator() invalid -- invalid number, outside of allowed range",
                )
            })?;
        } else if l.len() >= 3 && "estimates".starts_with(&l) {
            if opt.arg.as_deref().unwrap_or("").trim() != "." {
                return Err(SessionError::not_implemented(
                    "varsoc option estimates() of stored results",
                ));
            }
            of_estimates = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (vars_raw, if_expr, in_range) = extract_if_in(main)?;
    let mut endog = resolve_ts_varlist(session, &vars_raw)?;
    let given = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let mask = if endog.is_empty() || of_estimates {
        // What is not given is that of the last `var`: the sample, the highest lag, the other
        // variables, the constant and `lutstats`.
        let e = session.e_returns();
        let of_var = (e.get_macro("endog")).filter(|_| e.get_macro("cmd") == Some("var"));
        let (Some(of_var), Some(StataScalar::Float(highest)), Some(b), Some(sample)) = (
            of_var.map(str::to_string),
            e.get_scalar("mlag").cloned(),
            e.get_matrix("b"),
            session.e_sample().map(<[bool]>::to_vec),
        ) else {
            return Err(SessionError::runtime(
                198,
                "either specify a varlist or the estimates() from var or svar",
            ));
        };
        lutstats |= e.get_macro("lutstats").is_some();
        noconstant |= !b.col_stripes.iter().any(|(_, name)| name == "_cons");
        let exog = e.get_macro("exog").unwrap_or_default().to_string();
        maxlag = maxlag.or(Some(highest as usize));
        if exog_vars.is_empty() {
            exog_vars = resolve_ts_varlist(session, &exog)?;
        }
        if endog.is_empty() {
            endog = resolve_ts_varlist(session, &of_var)?;
        }
        if if_expr.is_some() || in_range.is_some() {
            given
        } else {
            sample
        }
    } else {
        given
    };
    let maxlag = maxlag.unwrap_or(4);
    let mut series = var_series(session, &endog, &exog_vars, &mask, true)?;
    if maxlag < 2 {
        return Err(SessionError::runtime(198, "maxlag() must be at least 2"));
    }
    let lags: Vec<usize> = (1..=maxlag).collect();
    let kept = kept_exogenous(&series, &lags, !noconstant)?;
    series.keep_exogenous(&kept);
    let k = endog.len();
    let df_lr = (k * k) as f64;
    let start_lag = usize::from(noconstant && exog_vars.is_empty());
    let models = VarModels::new(&series, lags, start_lag, !noconstant);

    let mut rows_data: Vec<[MatrixCell; 9]> = Vec::with_capacity(maxlag + 1);
    let mut prev_ll: Option<f64> = None;

    for p in start_lag..=maxlag {
        let fit = models.fit(p, false, lutstats)?;
        let (lr, df_cell, pval) = match prev_ll {
            Some(ll0) => {
                let stat = (2.0 * (fit.ll - ll0)).max(0.0);
                (
                    MatrixCell::Finite(stat),
                    MatrixCell::Finite(df_lr),
                    MatrixCell::Finite(chi2_tail(df_lr, stat)),
                )
            }
            None if start_lag == 1 => (
                MatrixCell::Missing(StataMissing::Dot),
                MatrixCell::Finite(df_lr),
                MatrixCell::Missing(StataMissing::Dot),
            ),
            None => (
                MatrixCell::Missing(StataMissing::B),
                MatrixCell::Missing(StataMissing::B),
                MatrixCell::Missing(StataMissing::B),
            ),
        };
        prev_ll = Some(fit.ll);
        let mk_cell = |v: f64| {
            if v.is_finite() {
                MatrixCell::Finite(v)
            } else {
                MatrixCell::Missing(StataMissing::B)
            }
        };
        rows_data.push([
            MatrixCell::Finite(p as f64),
            mk_cell(fit.ll),
            lr,
            df_cell,
            pval,
            mk_cell(fit.fpe),
            mk_cell(fit.aic),
            mk_cell(fit.hqic),
            mk_cell(fit.sbic),
        ]);
    }

    // Without any model there is no sample either.
    let (n, (tmin, tmax), n_gaps) = match rows_data.is_empty() {
        true => (0, (0.0, 0.0), 0),
        false => (models.n_obs(), models.time_range(), models.n_gaps()),
    };
    let time_format = (session.dataset().ts_var())
        .and_then(|time| session.dataset().variable(time))
        .map_or_else(|| "%9.0g".to_string(), |time| time.display_format.clone());
    let time = |t: f64| {
        let text = number(t, &time_format);
        text.trim().to_string()
    };
    LagOrders {
        lutkepohl: lutstats,
        times: (time(tmin), time(tmax)),
        gaps: n_gaps,
        rows: n,
        orders: &rows_data,
        separator,
        level,
        endogenous: &endog,
        exogenous: &exog_vars,
        constant: !noconstant,
    }
    .print(session);

    let col_names = ["lag", "LL", "LR", "df", "p", "FPE", "AIC", "HQIC", "SBIC"];
    let col_stripes: Vec<(String, String)> = col_names
        .iter()
        .map(|s| (String::new(), (*s).to_string()))
        .collect();
    let row_stripes: Vec<(String, String)> = (0..rows_data.len())
        .map(|i| {
            let lbl = if rows_data.len() >= 2 && i + 1 == rows_data.len() {
                "r1".to_string()
            } else {
                format!("r{}", i + 1)
            };
            (String::new(), lbl)
        })
        .collect();
    let mut vals = Vec::with_capacity(rows_data.len() * 9);
    for row in &rows_data {
        vals.extend_from_slice(row);
    }
    let stats_mat = StataMatrix::new(rows_data.len(), 9, row_stripes, col_stripes, vals);

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::Float(n as f64));
    r.set_scalar("mlag", StataScalar::Float(maxlag as f64));
    r.set_scalar("tmin", StataScalar::Float(tmin));
    r.set_scalar("tmax", StataScalar::Float(tmax));
    r.set_scalar("N_gaps", StataScalar::Float(n_gaps as f64));
    r.set_macro("endog", endog.join(" "));
    let mut exog_str = exog_vars.join(" ");
    if !noconstant {
        if !exog_str.is_empty() {
            exog_str.push_str("  ");
        }
        exog_str.push_str("_cons");
    }
    r.set_macro("exog", exog_str);
    if noconstant {
        r.set_macro("constant", "noconstant");
    }
    r.set_matrix("stats", stats_mat);
    Ok(())
}

/// Execute `var depvarlist [if] [in] [, lags(numlist) exog(varlist) noconstant dfk small level(#)]`.
pub fn exec_var(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_var_inner(session, rest))
}

#[allow(clippy::too_many_lines)]
fn exec_var_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut lags: Vec<usize> = vec![1, 2];
    let mut exog_vars: Vec<String> = Vec::new();
    let mut noconstant = false;
    let mut dfk = false;
    let mut small = false;
    let mut lutstats = false;
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;

    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if !l.is_empty() && "lags".starts_with(&l) {
            let parsed = expand_numlist(opt.arg.as_deref().unwrap_or(""))?;
            lags = parsed
                .into_iter()
                .map(|v| {
                    if v < 1.0 || v.fract() != 0.0 {
                        Err(SessionError::runtime(
                            198,
                            "lags() must contain positive integers",
                        ))
                    } else {
                        Ok(v as usize)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            lags.sort_unstable();
            lags.dedup();
        } else if l.len() >= 4 && "exog".starts_with(&l) {
            exog_vars.extend(resolve_ts_varlist(
                session,
                opt.arg.as_deref().unwrap_or(""),
            )?);
        } else if l.len() >= 3 && "noconstant".starts_with(&l) {
            noconstant = true;
        } else if l == "dfk" {
            dfk = true;
        } else if l == "small" {
            small = true;
        } else if l == "lutstats" {
            lutstats = true;
        } else if crate::estimation::result::is_level_option(&l) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if matches!(l.as_str(), "noheader" | "notable" | "var" | "sure") {
            // Accepted options.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (vars_raw, if_expr, in_range) = extract_if_in(main)?;
    let endog = resolve_ts_varlist(session, &vars_raw)?;
    if endog.is_empty() {
        return Err(SessionError::syntax("var requires at least one variable"));
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let mut series = var_series(session, &endog, &exog_vars, &mask, true)?;
    let kept = kept_exogenous(&series, &lags, !noconstant)?;
    series.keep_exogenous(&kept);
    let mut is_kept = kept.iter();
    exog_vars.retain(|_| is_kept.next() == Some(&true));
    let max_lag = lags.iter().copied().max().unwrap_or(0);
    let k = endog.len();
    let models = VarModels::new(&series, lags.clone(), lags.len(), !noconstant);
    let fit = models.fit(lags.len(), dfk, lutstats)?;
    let t_eff = models.n_obs();

    // Build equation-stacked `e(b)` (`1 x (k * p_per_eq)`) and Kronecker `e(V) = Sigma \otimes (X'X)^{-1}`.
    let p_eq = fit.p_per_eq;
    let total_k = k * p_eq;
    let mut stripes = Vec::with_capacity(total_k);
    let mut b_all = Vec::with_capacity(total_k);
    for eq in 0..k {
        // Black-box Stata 19.5: equation names replace `.` in TS-operated depvars with `_`
        // (e.g. `D.rw1` -> equation `D_rw1`, while lag regressor stripes keep `LD.rw1`).
        let eq_name = endog[eq].replace('.', "_");
        for src_name in &endog {
            for &lag in &lags {
                let raw_term = if lag == 1 {
                    format!("L.{src_name}")
                } else {
                    format!("L{lag}.{src_name}")
                };
                let term = canonical_term(&raw_term);
                stripes.push((eq_name.clone(), term));
            }
        }
        for ev in &exog_vars {
            stripes.push((eq_name.clone(), ev.clone()));
        }
        if !noconstant {
            stripes.push((eq_name.clone(), "_cons".to_string()));
        }
        b_all.extend_from_slice(&fit.b_per_eq[eq]);
    }
    let df_scale = if dfk {
        (t_eff as f64) / ((t_eff - p_eq) as f64)
    } else {
        1.0
    };
    let mut v_all = vec![0.0_f64; total_k * total_k];
    for eq1 in 0..k {
        for eq2 in 0..k {
            let s12 = fit.sigma_ml[eq1 * k + eq2] * df_scale;
            for a in 0..p_eq {
                for b in 0..p_eq {
                    v_all[(eq1 * p_eq + a) * total_k + (eq2 * p_eq + b)] =
                        s12 * fit.xtx_inv[a * p_eq + b];
                }
            }
        }
    }

    let mut esample = vec![false; session.dataset().n_obs()];
    for &i in &models.sample {
        esample[series.rows[i]] = true;
    }

    let mut scalars = BTreeMap::new();
    let mut put_s = |key: &str, val: f64| {
        scalars.insert(key.to_string(), StataScalar::from_f64(val));
    };
    put_s("N", t_eff as f64);
    put_s("k", total_k as f64);
    put_s("df_eq", p_eq as f64);
    put_s("rank", total_k as f64);
    put_s("tparms", total_k as f64);
    put_s("ll", fit.ll);
    put_s("aic", fit.aic);
    put_s("hqic", fit.hqic);
    put_s("sbic", fit.sbic);
    put_s("fpe", fit.fpe);
    put_s("mlag", max_lag as f64);
    let (tmin, tmax) = models.time_range();
    put_s("tmin", tmin);
    put_s("tmax", tmax);
    put_s("N_gaps", models.n_gaps() as f64);
    put_s("k_dv", k as f64);
    put_s("k_eq", k as f64);
    put_s("detsig", fit.det_sigma);
    put_s("detsig_ml", fit.det_sigma_ml);
    let df_r_val = (t_eff - p_eq) as f64;
    if small {
        put_s("df_r", df_r_val);
    }
    let m_slopes = (p_eq - usize::from(!noconstant)) as f64;
    for eq in 0..k {
        let idx = eq + 1;
        let equation = models.equation(&fit, eq, dfk);
        put_s(&format!("obs_{idx}"), t_eff as f64);
        put_s(&format!("k_{idx}"), p_eq as f64);
        put_s(&format!("rmse_{idx}"), equation.rmse);
        put_s(&format!("r2_{idx}"), equation.r2);
        put_s(&format!("ll_{idx}"), equation.ll);
        put_s(&format!("df_m{idx}"), m_slopes);
        if small {
            let f_stat = if m_slopes > 0.0 {
                equation.chi2 / m_slopes
            } else {
                0.0
            };
            put_s(&format!("F_{idx}"), f_stat);
            put_s(&format!("df_r{idx}"), df_r_val);
            put_s(&format!("p_{idx}"), f_tail(m_slopes, df_r_val, f_stat));
        } else {
            put_s(&format!("chi2_{idx}"), equation.chi2);
            put_s(&format!("p_{idx}"), chi2_tail(m_slopes, equation.chi2));
        }
    }

    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), "var".to_string());
    macros.insert("cmdline".to_string(), format!("var {}", rest.trim()));
    let eq_names_clean: Vec<String> = endog.iter().map(|s| s.replace('.', "_")).collect();
    macros.insert("depvar".to_string(), endog.join(" "));
    macros.insert("endog".to_string(), endog.join(" "));
    macros.insert("eqnames".to_string(), eq_names_clean.join(" "));
    macros.insert(
        "lags".to_string(),
        lags.iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    );
    macros.insert("timevar".to_string(), series.declared.time.clone());
    macros.insert("vce".to_string(), "unadjusted".to_string());
    macros.insert("title".to_string(), "Vector autoregression".to_string());
    macros.insert("properties".to_string(), "b V".to_string());
    if !exog_vars.is_empty() {
        macros.insert("exog".to_string(), exog_vars.join(" "));
    }
    if noconstant {
        macros.insert("nocons".to_string(), "nocons".to_string());
    }
    if lutstats {
        macros.insert("lutstats".to_string(), "lutstats".to_string());
    }

    let sig_stripes: Vec<(String, String)> =
        endog.iter().map(|s| (String::new(), s.clone())).collect();
    let sigma_mat = StataMatrix::new(
        k,
        k,
        sig_stripes.clone(),
        sig_stripes,
        fit.sigma_out.into_iter().map(MatrixCell::Finite).collect(),
    );
    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert("Sigma".to_string(), sigma_mat);

    let result = EstimationResult {
        cmd: "var".to_string(),
        depvar: endog.join(" "),
        title: "Vector autoregression".to_string(),
        stripes,
        b: b_all,
        v: v_all,
        scalars,
        macros,
        extra_matrices,
        esample,
        design: FittedDesignSpec {
            equation: String::new(),
            columns: Vec::new(),
            factor_levels: BTreeMap::new(),
            include_constant: !noconstant,
            aliases: None,
            alias_snapshot: None,
        },
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: small,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_to_session_at_level(session, level)
}

/// Execute `vargranger [, estimates(estname) separator(#)]`: Granger causality Wald tests after
/// `var` (black-box verified against StataNow/SE 19.5).
#[allow(clippy::too_many_lines)]
pub fn exec_vargranger(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (_, opts_raw) = split_options(rest);
    let mut est_name: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l.len() >= 3 && "estimates".starts_with(&l) && opt.arg.is_some() {
            est_name = opt.arg.map(|s| s.trim().to_string());
        } else if l.len() >= 3 && "separator".starts_with(&l) {
            // Cosmetic display option.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let e_store = if let Some(ref name) = est_name {
        session
            .stored_estimates()
            .get(name)
            .ok_or_else(|| {
                SessionError::runtime(111, format!("estimation result {name} not found"))
            })?
            .e_returns
            .clone()
    } else {
        session.e_returns().clone()
    };
    if e_store.get_macro("cmd") != Some("var") {
        return Err(SessionError::runtime(
            301,
            "vargranger is only valid after var",
        ));
    }
    let b_mat = e_store
        .get_matrix("b")
        .ok_or_else(|| SessionError::runtime(301, "e(b) not found"))?;
    let v_mat = e_store
        .get_matrix("V")
        .ok_or_else(|| SessionError::runtime(301, "e(V) not found"))?;
    let endog: Vec<String> = e_store
        .get_macro("endog")
        .or_else(|| e_store.get_macro("eqnames"))
        .unwrap_or("")
        .split_whitespace()
        .map(str::to_string)
        .collect();
    if endog.len() < 2 {
        return Err(SessionError::runtime(
            498,
            "vargranger requires at least 2 endogenous variables",
        ));
    }
    let p_total = b_mat.cols;
    let b_vals: Vec<f64> = (0..p_total)
        .map(|j| match b_mat.values[j] {
            MatrixCell::Finite(v) => v,
            MatrixCell::Missing(_) => 0.0,
        })
        .collect();
    let v_at = |r: usize, c: usize| -> f64 {
        match v_mat.values[r * p_total + c] {
            MatrixCell::Finite(v) => v,
            MatrixCell::Missing(_) => 0.0,
        }
    };

    let small_df_r: Option<f64> = match e_store.get_scalar("df_r") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v > 0.0 => Some(*v),
        _ => None,
    };
    let var_lags: Vec<usize> = e_store
        .get_macro("lags")
        .unwrap_or("")
        .split_whitespace()
        .filter_map(|s| s.parse::<usize>().ok())
        .collect();

    let wald_for_indices = |indices: &[usize]| -> (f64, usize, f64) {
        let m = indices.len();
        if m == 0 {
            return (0.0, 0, f64::NAN);
        }
        let mut v_sub = vec![0.0_f64; m * m];
        for (a, &ia) in indices.iter().enumerate() {
            for (b, &ib) in indices.iter().enumerate() {
                v_sub[a * m + b] = v_at(ia, ib);
            }
        }
        if let Some(vinv) = invert_sym(&v_sub, m) {
            let mut q = 0.0;
            for (a, &ia) in indices.iter().enumerate() {
                for (b, &ib) in indices.iter().enumerate() {
                    q += b_vals[ia] * vinv[a * m + b] * b_vals[ib];
                }
            }
            let chi2 = q.max(0.0);
            if let Some(dfr) = small_df_r {
                let f_stat = chi2 / (m as f64);
                (f_stat, m, f_tail(m as f64, dfr, f_stat))
            } else {
                (chi2, m, chi2_tail(m as f64, chi2))
            }
        } else {
            (f64::NAN, m, f64::NAN)
        }
    };

    let mut row_stripes: Vec<(String, String)> = Vec::new();
    let mut vals: Vec<MatrixCell> = Vec::new();
    let mut display_rows: Vec<(String, String, f64, usize, f64)> = Vec::new();

    for eq in &endog {
        let eq_clean = eq.replace('.', "_");
        let mut all_excl: Vec<usize> = Vec::new();
        for excl in &endog {
            if excl == eq {
                continue;
            }
            let expected_terms: Vec<String> = if !var_lags.is_empty() {
                var_lags
                    .iter()
                    .map(|&lag| {
                        let raw = if lag == 1 {
                            format!("L.{excl}")
                        } else {
                            format!("L{lag}.{excl}")
                        };
                        canonical_term(&raw)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let indices: Vec<usize> = b_mat
                .col_stripes
                .iter()
                .enumerate()
                .filter_map(|(idx, (e_nm, term))| {
                    if e_nm != &eq_clean && e_nm != eq {
                        return None;
                    }
                    if !expected_terms.is_empty() {
                        return expected_terms.iter().any(|et| et == term).then_some(idx);
                    }
                    let (op, base) = term.split_once('.')?;
                    let is_lag = op.eq_ignore_ascii_case("l")
                        || op
                            .strip_prefix(['L', 'l'])
                            .is_some_and(|rest| rest.chars().all(|c| c.is_ascii_digit()));
                    (is_lag && base == excl).then_some(idx)
                })
                .collect();
            let (stat, df, p) = wald_for_indices(&indices);
            all_excl.extend(indices);
            row_stripes.push((eq_clean.clone(), excl.clone()));
            vals.push(MatrixCell::Finite(stat));
            vals.push(MatrixCell::Finite(df as f64));
            if let Some(dfr) = small_df_r {
                vals.push(MatrixCell::Finite(dfr));
            }
            vals.push(if p.is_finite() {
                MatrixCell::Finite(p)
            } else {
                MatrixCell::Missing(StataMissing::Dot)
            });
            display_rows.push((eq_clean.clone(), excl.clone(), stat, df, p));
        }
        let (stat, df, p) = wald_for_indices(&all_excl);
        row_stripes.push((eq_clean.clone(), "ALL".to_string()));
        vals.push(MatrixCell::Finite(stat));
        vals.push(MatrixCell::Finite(df as f64));
        if let Some(dfr) = small_df_r {
            vals.push(MatrixCell::Finite(dfr));
        }
        vals.push(if p.is_finite() {
            MatrixCell::Finite(p)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        });
        display_rows.push((eq_clean.clone(), "ALL".to_string(), stat, df, p));
    }

    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line("   Granger causality Wald tests");
        if let Some(dfr) = small_df_r {
            session.write_output_line(
                "  +------------------------------------------------------------------------+",
            );
            session.write_output_line(
                "  |          Equation           Excluded |     F      df    df_r  Prob > F |",
            );
            session.write_output_line(
                "  |--------------------------------------+---------------------------------|",
            );
            for (eq, excl, stat, df, p) in &display_rows {
                session.write_output_line(&format!(
                    "  | {:>17} {:>18} | {:>8.3}  {:>4}  {:>6.0}   {:>7.4} |",
                    eq, excl, stat, df, dfr, p
                ));
            }
            session.write_output_line(
                "  +------------------------------------------------------------------------+",
            );
        } else {
            session.write_output_line(
                "  +------------------------------------------------------------------+",
            );
            session.write_output_line(
                "  |          Equation           Excluded |   chi2     df Prob > chi2 |",
            );
            session.write_output_line(
                "  |--------------------------------------+---------------------------|",
            );
            for (eq, excl, chi2, df, p) in &display_rows {
                session.write_output_line(&format!(
                    "  | {:>17} {:>18} | {:>8.3}  {:>4}    {:>7.3}  |",
                    eq, excl, chi2, df, p
                ));
            }
            session.write_output_line(
                "  +------------------------------------------------------------------+",
            );
        }
    }

    let (n_cols, col_stripes) = if small_df_r.is_some() {
        (
            4,
            vec![
                (String::new(), "F".to_string()),
                (String::new(), "df".to_string()),
                (String::new(), "df_r".to_string()),
                (String::new(), "p".to_string()),
            ],
        )
    } else {
        (
            3,
            vec![
                (String::new(), "chi2".to_string()),
                (String::new(), "df".to_string()),
                (String::new(), "p".to_string()),
            ],
        )
    };
    let gstats = StataMatrix::new(row_stripes.len(), n_cols, row_stripes, col_stripes, vals);
    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix("gstats", gstats);
    Ok(())
}

/// Cholesky lower-triangular factor `L` (`L L' = A`) for symmetric positive-definite `A` (`n x n`).
fn cholesky_spd(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-15 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Invert a lower-triangular matrix `L` (`n x n`).
fn invert_lower(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut s = 0.0;
            for k in j..i {
                s += l[i * n + k] * inv[k * n + j];
            }
            inv[i * n + j] = -s / l[i * n + i];
        }
    }
    inv
}

/// Osterwald-Lenum (1992) 5% and 1% trace critical values for all 5 Johansen trend
/// specifications (`index = k - r` in `1..=12`; returns `None` above 12).
fn trace_cv_for_trend(trend: &str, m: usize) -> Option<(f64, f64)> {
    const NONE: [(f64, f64); 12] = [
        (3.84, 6.51),
        (12.53, 16.31),
        (24.31, 29.75),
        (39.89, 45.58),
        (59.46, 66.52),
        (82.49, 90.45),
        (109.99, 118.50),
        (141.20, 152.32),
        (175.77, 187.31),
        (215.12, 228.29),
        (256.72, 272.59),
        (303.13, 319.60),
    ];
    const RCONSTANT: [(f64, f64); 12] = [
        (9.42, 12.97),
        (19.96, 24.60),
        (34.91, 41.07),
        (53.12, 60.16),
        (76.07, 84.45),
        (102.14, 111.01),
        (131.70, 143.09),
        (165.58, 177.20),
        (202.92, 215.74),
        (244.15, 257.68),
        (291.40, 307.64),
        (338.10, 353.20),
    ];
    const CONSTANT: [(f64, f64); 12] = [
        (3.76, 6.65),
        (15.41, 20.04),
        (29.68, 35.65),
        (47.21, 54.46),
        (68.52, 76.07),
        (94.15, 103.18),
        (124.24, 133.57),
        (156.00, 168.36),
        (192.89, 204.95),
        (233.13, 247.18),
        (277.71, 293.44),
        (325.00, 342.00),
    ];
    const RTREND: [(f64, f64); 12] = [
        (12.25, 16.26),
        (25.32, 30.45),
        (42.44, 48.45),
        (62.99, 70.05),
        (87.31, 96.58),
        (114.90, 124.75),
        (146.76, 158.49),
        (182.82, 196.08),
        (222.21, 234.41),
        (263.42, 279.07),
        (310.81, 327.45),
        (360.00, 377.00),
    ];
    const TREND: [(f64, f64); 12] = [
        (3.74, 6.40),
        (18.17, 23.46),
        (34.55, 40.49),
        (54.64, 61.21),
        (77.74, 85.78),
        (104.94, 114.36),
        (136.61, 145.99),
        (170.80, 182.51),
        (208.97, 222.46),
        (250.00, 263.94),
        (294.54, 309.90),
        (342.00, 358.00),
    ];
    let table = match trend {
        "none" => &NONE,
        "rconstant" => &RCONSTANT,
        "constant" => &CONSTANT,
        "rtrend" => &RTREND,
        "trend" => &TREND,
        _ => return None,
    };
    m.checked_sub(1).and_then(|i| table.get(i).copied())
}

/// Execute `vecrank depvarlist [if] [in] [, lags(#) trend(...) max ic level99 notrace noreport sinv]`:
/// Johansen cointegration rank tests (black-box verified against StataNow/SE 19.5).
pub fn exec_vecrank(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_vecrank_inner(session, rest))
}

#[allow(clippy::too_many_lines)]
fn exec_vecrank_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut lags = 2usize;
    let mut trend = "constant".to_string();
    let mut show_max = false;
    let mut show_ic = false;
    let mut level99 = false;
    let mut notrace = false;
    let mut sind_vars: Vec<String> = Vec::new();
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l.len() >= 3 && "lags".starts_with(&l) && opt.arg.is_some() {
            let v: usize = opt
                .arg
                .as_deref()
                .unwrap_or("")
                .trim()
                .parse()
                .map_err(|_| SessionError::runtime(198, "lags() must be a positive integer"))?;
            if v < 1 {
                return Err(SessionError::runtime(198, "lags() must be >= 1"));
            }
            lags = v;
        } else if l.len() >= 2 && "trend".starts_with(&l) && opt.arg.is_some() {
            let t = opt.arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            trend = match t.as_str() {
                "none" | "n" => "none".to_string(),
                "rconstant" | "rc" => "rconstant".to_string(),
                "constant" | "c" => "constant".to_string(),
                "rtrend" | "rt" => "rtrend".to_string(),
                "trend" | "t" => "trend".to_string(),
                other => {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid trend({other})"),
                    ));
                }
            };
        } else if l == "max" {
            show_max = true;
        } else if l == "ic" {
            show_ic = true;
        } else if l == "level99" {
            level99 = true;
        } else if l == "notrace" {
            notrace = true;
        } else if l.len() >= 3 && "sindicators".starts_with(&l) {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("sindicators() requires a varlist"))?;
            sind_vars.extend(resolve_ts_varlist(session, arg)?);
        } else if matches!(l.as_str(), "noreport" | "sinv") {
            // Accepted options.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let endog = resolve_ts_varlist(session, &varlist_raw)?;
    if endog.len() < 2 {
        return Err(SessionError::runtime(
            102,
            "vecrank requires at least 2 variables",
        ));
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let series = var_series(session, &endog, &sind_vars, &mask, false)?;

    let k = endog.len();
    let sample = series.with_lags(1..=lags);
    let t_eff = sample.len();
    if t_eff <= k * lags + sind_vars.len() + 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let ends = [sample[0], sample[t_eff - 1]].map(|i| series.key(i));
    if ends[1] - ends[0] != series.declared.periods(t_eff - 1) {
        return Err(SessionError::runtime(
            498,
            "vecrank: sample may not contain gaps",
        ));
    }
    let (tmin, tmax) = series.declared.range(&ends);
    let tf = t_eff as f64;

    let restricted_dim = usize::from(matches!(trend.as_str(), "rconstant" | "rtrend"));
    let m1 = k + restricted_dim;
    let n_sr_lags = lags.saturating_sub(1);
    let n_unrest_det = match trend.as_str() {
        "constant" | "rtrend" => 1,
        "trend" => 2,
        _ => 0,
    };
    let pz = k * n_sr_lags + n_unrest_det + sind_vars.len();

    // The columns of the short-run controls `Z` (`pz`), of `dY` (`k`) and of `Y_lag1` (`m1`). All
    // periods from the first lag of the first observation on are known, so the lags are next to each
    // other.
    let first = series.places[sample[0]] - lags;
    let changes = |values: &Vec<f64>| -> Vec<f64> {
        let steps = values[first..][..lags + t_eff].windows(2);
        steps.map(|v| v[1] - v[0]).collect()
    };
    let changes: Vec<Vec<f64>> = series.endog.iter().map(changes).collect();
    let change = |j: usize, lag: usize| Cow::Borrowed(&changes[j][lags - 1 - lag..][..t_eff]);
    let trend_values: Vec<f64> = (1..=t_eff).map(|period| period as f64).collect();
    let ones = vec![1.0; t_eff];
    let mut columns: Vec<Cow<'_, [f64]>> = Vec::with_capacity(pz + k + m1);
    for lag in 1..=n_sr_lags {
        columns.extend((0..k).map(|j| change(j, lag)));
    }
    let deterministic = [&ones[..], &trend_values].map(Cow::Borrowed);
    columns.extend(deterministic.into_iter().take(n_unrest_det));
    columns.extend(series.exog.iter().map(|x| values_at(x, &sample)));
    columns.extend((0..k).map(|j| change(j, 0)));
    let level = |values| Cow::Borrowed(&Vec::as_slice(values)[first + lags - 1..][..t_eff]);
    columns.extend(series.endog.iter().map(level));
    match trend.as_str() {
        "rconstant" => columns.push(Cow::Borrowed(&ones)),
        "rtrend" => columns.push(Cow::Borrowed(&trend_values)),
        _ => {}
    }

    // Residualize `dY` and `Y_lag1` on `Z` (if `pz > 0`).
    let mut left = columns.split_off(pz);
    if pz > 0 {
        columns.append(&mut left);
        let (controls, outcomes): (Vec<usize>, Vec<usize>) =
            ((0..pz).collect(), (pz..columns.len()).collect());
        let (b, _) = solve_each(&pair_sums(&columns, t_eff, 0.0), &controls, &outcomes)
            .ok_or_else(|| SessionError::runtime(498, "vecrank: singular short-run matrix"))?;
        let z: Vec<&[f64]> = columns[..pz].iter().map(|z| &**z).collect();
        let fits = outcomes.iter().zip(&b);
        left = fits
            .map(|(&y, b)| Cow::Owned(residuals(&z, b, &columns[y]).0))
            .collect();
    }
    let products = mean_products(&left, t_eff);
    let block = |rows: Range<usize>, cols: Range<usize>| -> Vec<f64> {
        rows.flat_map(|a| products[a * left.len()..][cols.clone()].to_vec())
            .collect()
    };
    let s00 = block(0..k, 0..k);
    let s11 = block(k..k + m1, k..k + m1);
    let s01 = block(0..k, k..k + m1);

    let s00_inv = invert_sym(&s00, k)
        .ok_or_else(|| SessionError::runtime(498, "vecrank: singular S00 matrix"))?;
    let det_s00 = matrix_det(&s00, k)
        .filter(|&d| d > 0.0)
        .ok_or_else(|| SessionError::runtime(498, "vecrank: singular S00 determinant"))?;
    let l11 = cholesky_spd(&s11, m1)
        .ok_or_else(|| SessionError::runtime(498, "vecrank: singular S11 matrix"))?;
    let l11_inv = invert_lower(&l11, m1);

    // Compute `B = S10 * S00^{-1} * S01` (`m1 x m1`), then symmetric `M = L11^{-1} * B * L11^{-T}`.
    let mut tmp = vec![0.0_f64; m1 * k];
    for a in 0..m1 {
        for c in 0..k {
            let mut s = 0.0;
            for b in 0..k {
                s += s01[b * m1 + a] * s00_inv[b * k + c];
            }
            tmp[a * k + c] = s;
        }
    }
    let mut b_mat = vec![0.0_f64; m1 * m1];
    for a in 0..m1 {
        for c in 0..m1 {
            let mut s = 0.0;
            for b in 0..k {
                s += tmp[a * k + b] * s01[b * m1 + c];
            }
            b_mat[a * m1 + c] = s;
        }
    }
    // `M = L11_inv * B * L11_inv^T`
    let mut lb = vec![0.0_f64; m1 * m1];
    for a in 0..m1 {
        for c in 0..m1 {
            let mut s = 0.0;
            for b in 0..m1 {
                s += l11_inv[a * m1 + b] * b_mat[b * m1 + c];
            }
            lb[a * m1 + c] = s;
        }
    }
    let mut m_sym = vec![0.0_f64; m1 * m1];
    for a in 0..m1 {
        for c in a..m1 {
            let mut s = 0.0;
            for b in 0..m1 {
                s += lb[a * m1 + b] * l11_inv[c * m1 + b];
            }
            m_sym[a * m1 + c] = s;
            m_sym[c * m1 + a] = s;
        }
    }

    let (mut eigvals, _) = sym_eigen(&m_sym, m1);
    eigvals.sort_by(|a, b| b.total_cmp(a));
    let lambdas: Vec<f64> = eigvals
        .into_iter()
        .take(k)
        .map(|v| v.clamp(0.0, 1.0 - 1e-15))
        .collect();

    let mut trace = vec![0.0_f64; k];
    let mut max_stat = vec![0.0_f64; k];
    for r in 0..k {
        max_stat[r] = -tf * (1.0 - lambdas[r]).ln();
        trace[r] = (r..k).map(|i| -tf * (1.0 - lambdas[i]).ln()).sum();
    }

    let kf = k as f64;
    let ll0 = -0.5 * tf * (kf * (1.0 + (2.0 * std::f64::consts::PI).ln()) + det_s00.ln());
    let mut ll_vec = Vec::with_capacity(k + 1);
    let mut k_rank_vec = Vec::with_capacity(k + 1);
    let mut aic_vec = Vec::with_capacity(k + 1);
    let mut sbic_vec = Vec::with_capacity(k + 1);
    let mut hqic_vec = Vec::with_capacity(k + 1);
    let mut cum_log = 0.0;
    for r in 0..=k {
        if r > 0 {
            cum_log += (1.0 - lambdas[r - 1]).ln();
        }
        let ll_r = ll0 - 0.5 * tf * cum_log;
        // Number of free parameters in VECM(lags) of rank `r`.
        let n_ce_parms = r * (k + m1 - r);
        let n_parms = (k * pz + n_ce_parms) as f64;
        ll_vec.push(ll_r);
        k_rank_vec.push(n_parms);
        aic_vec.push(-2.0 * ll_r / tf + 2.0 * n_parms / tf);
        sbic_vec.push(-2.0 * ll_r / tf + tf.ln() * n_parms / tf);
        hqic_vec.push(-2.0 * ll_r / tf + 2.0 * tf.ln().ln() * n_parms / tf);
    }

    let mut k_ce95: Option<usize> = None;
    let mut k_ce99: Option<usize> = None;
    for (r, &tr_val) in trace.iter().enumerate() {
        if let Some((cv5, cv1)) = trace_cv_for_trend(&trend, k - r) {
            if k_ce95.is_none() && tr_val < cv5 {
                k_ce95 = Some(r);
            }
            if k_ce99.is_none() && tr_val < cv1 {
                k_ce99 = Some(r);
            }
        }
    }
    let best_idx = |v: &[f64]| -> usize {
        v.iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i)
    };
    // Black-box Stata 19.5: `e(k_cesbic)` and `e(k_cehqic)` select the minimizing cointegration
    // rank strictly among `0..k` (excluding full-rank `r = k`).
    let k_cesbic = best_idx(&sbic_vec[..k]);
    let k_cehqic = best_idx(&hqic_vec[..k]);

    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line("Johansen tests for cointegration");
        session.write_output_line(&format!(
            "Trend: {:<12} Number of obs = {:>6}   Lags = {}",
            trend, t_eff, lags
        ));
        if !notrace {
            session.write_output_line(
                "-------------------------------------------------------------------------",
            );
            session.write_output_line(" maximum                                             trace");
            session
                .write_output_line("  rank    parms      LL       eigenvalue           statistic");
            session.write_output_line(
                "-------------------------------------------------------------------------",
            );
            for r in 0..=k {
                let eig_s = if r == 0 {
                    "         .".to_string()
                } else {
                    format!("{:>10.5}", lambdas[r - 1])
                };
                let tr_s = if r < k {
                    format!("{:>12.4}", trace[r])
                } else {
                    "           .".to_string()
                };
                session.write_output_line(&format!(
                    "   {:>2}     {:>4}  {:>10.4}    {}         {}",
                    r, k_rank_vec[r] as usize, ll_vec[r], eig_s, tr_s
                ));
            }
            session.write_output_line(
                "-------------------------------------------------------------------------",
            );
        }
        if show_max {
            session.write_output_line(" maximum                                              max");
            session
                .write_output_line("  rank    parms      LL       eigenvalue           statistic");
            for r in 0..=k {
                let eig_s = if r == 0 {
                    "         .".to_string()
                } else {
                    format!("{:>10.5}", lambdas[r - 1])
                };
                let mx_s = if r < k {
                    format!("{:>12.4}", max_stat[r])
                } else {
                    "           .".to_string()
                };
                session.write_output_line(&format!(
                    "   {:>2}     {:>4}  {:>10.4}    {}         {}",
                    r, k_rank_vec[r] as usize, ll_vec[r], eig_s, mx_s
                ));
            }
        }
        let _ = (show_ic, level99);
    }

    let mk_ce_mat = |row_lbl: &str, vals: &[f64], one_based: bool| -> StataMatrix {
        let cols: Vec<(String, String)> = (0..vals.len())
            .map(|i| (String::new(), format!("{}_ce", i + usize::from(one_based))))
            .collect();
        StataMatrix::new(
            1,
            vals.len(),
            vec![(String::new(), row_lbl.to_string())],
            cols,
            vals.iter().copied().map(MatrixCell::Finite).collect(),
        )
    };
    let trend_num = match trend.as_str() {
        "none" => 1.0,
        "rconstant" => 2.0,
        "constant" => 3.0,
        "rtrend" => 4.0,
        "trend" => 5.0,
        _ => 3.0,
    };
    let trend_text = match trend.as_str() {
        "none" => "Trend: None",
        "rconstant" => "Trend: Restricted constant",
        "constant" => "Trend: Constant",
        "rtrend" => "Trend: Restricted trend",
        "trend" => "Trend: Linear",
        _ => "Trend: Constant",
    };

    session.clear_estimation();
    {
        let e = session.e_returns_mut();
        e.set_macro("cmd", "vecrank");
        e.set_macro("cmdline", format!("vecrank {}", rest.trim()));
        e.set_macro("trend", trend);
        e.set_macro("tsfmt", "%9.0g");
        e.set_scalar("N", StataScalar::Float(tf));
        e.set_scalar("k_eq", StataScalar::Float(kf));
        e.set_scalar("k_dv", StataScalar::Float(kf));
        e.set_scalar("n_lags", StataScalar::Float(lags as f64));
        e.set_scalar("tmin", StataScalar::Float(tmin));
        e.set_scalar("tmax", StataScalar::Float(tmax));
        e.set_scalar(
            "k_ce95",
            k_ce95.map_or(StataScalar::Missing(StataMissing::Dot), |v| {
                StataScalar::Float(v as f64)
            }),
        );
        e.set_scalar(
            "k_ce99",
            k_ce99.map_or(StataScalar::Missing(StataMissing::Dot), |v| {
                StataScalar::Float(v as f64)
            }),
        );
        e.set_scalar("k_cesbic", StataScalar::Float(k_cesbic as f64));
        e.set_scalar("k_cehqic", StataScalar::Float(k_cehqic as f64));
        e.set_matrix("trace", mk_ce_mat("trace", &trace, false));
        e.set_matrix("max", mk_ce_mat("max", &max_stat, false));
        e.set_matrix("lambda", mk_ce_mat("eigenvalues", &lambdas, true));
        e.set_matrix("k_rank", mk_ce_mat("parameters", &k_rank_vec, false));
        e.set_matrix("ll", mk_ce_mat("LL", &ll_vec, false));
        e.set_matrix("aic", mk_ce_mat("AIC", &aic_vec, false));
        e.set_matrix("sbic", mk_ce_mat("SBIC", &sbic_vec, false));
        e.set_matrix("hqic", mk_ce_mat("HQIC", &hqic_vec, false));
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("trendnumber", StataScalar::Float(trend_num));
    r.set_macro("ttext", trend_text);
    Ok(())
}

/// Deterministic terms of a panel unit-root regression.
#[derive(Clone, Copy, PartialEq)]
enum UrTerms {
    None,
    Constant,
    Trend,
}

/// `lags(#)`, or `lags(aic|bic|hqic #)`: the best lag up to a maximum.
enum UrLags {
    Fixed(usize),
    Best(String, usize),
}

struct UrOptions {
    terms: UrTerms,
    lags: Option<UrLags>,
    demean: bool,
    /// `llc`: the kernel, and its lags unless they follow the Levin-Lin-Chu rule.
    kernel: (&'static str, Option<usize>),
    /// `fisher`: `dfuller` or `pperron`, and `drift`.
    command: Option<&'static str>,
    drift: bool,
}

/// The options of `xtunitroot`; none may be repeated.
const UR_OPTIONS: &str = "lags kernel trend noconstant demean dfuller pperron drift";

impl UrOptions {
    /// The lagged differences in the regressions of `fisher`; `pperron` has none.
    fn fisher_lags(&self) -> usize {
        match (&self.lags, self.command) {
            (Some(UrLags::Fixed(lags)), Some("dfuller")) => *lags,
            _ => 0,
        }
    }
}

fn parse_ur_options(test: &str, raw: &str) -> Result<UrOptions, SessionError> {
    let mut o = UrOptions {
        terms: UrTerms::Constant,
        lags: None,
        demean: false,
        kernel: ("bartlett", None),
        command: None,
        drift: false,
    };
    let fisher = test == "fisher";
    let mut seen = Vec::new();
    for opt in parse_options(raw)? {
        let bad = || SessionError::option_not_allowed(&opt.name);
        let name = opt.raw_name.as_str();
        let is = |min: usize, full: &str| name.len() >= min && full.starts_with(name);
        let full = UR_OPTIONS.split(' ').find(|full| full.starts_with(name));
        if full.is_none_or(|full| seen.contains(&full)) {
            return Err(bad());
        }
        seen.extend(full);
        let arg = opt.arg.as_deref().unwrap_or("");
        let words: Vec<&str> = arg.split_whitespace().collect();
        let number = |w: &str| match w.parse::<i32>() {
            Ok(n) if n >= 0 => Ok(n as usize),
            _ => Err(bad()),
        };
        if is(1, "lags") {
            o.lags = match words[..] {
                [] if opt.arg.is_some() => None,
                [n] if number(n).is_ok() => Some(UrLags::Fixed(number(n)?)),
                [ic, ..] if words.len() <= 2 && !fisher => {
                    let ic = ic.to_ascii_lowercase();
                    let max = words.get(1).map_or(Ok(1), |n| number(n))?;
                    if max == 0 || !matches!(ic.as_str(), "aic" | "bic" | "hqic") {
                        return Err(bad());
                    }
                    Some(UrLags::Best(ic, max))
                }
                _ => return Err(bad()),
            };
        } else if is(3, "kernel") && test == "llc" {
            if words.is_empty() && opt.arg.is_some() {
                continue;
            }
            let [given, lags] = words[..] else {
                return Err(bad());
            };
            let mut kernels = ["bartlett", "parzen", "quadraticspectral"].into_iter();
            let kernel = kernels.find(|k| given.len() >= 2 && k.starts_with(given));
            let kernel = kernel.ok_or_else(bad)?;
            if lags.len() >= 2 && "nwest".starts_with(lags) {
                return Err(SessionError::not_implemented("xtunitroot kernel(nwest)"));
            }
            let lags = (lags != "llc").then(|| number(lags)).transpose()?;
            o.kernel = (kernel, lags);
        } else if opt.arg.is_some() {
            return Err(bad());
        } else if is(1 + usize::from(fisher), "trend") && o.terms == UrTerms::Constant {
            o.terms = UrTerms::Trend;
        } else if is(6, "noconstant") && o.terms == UrTerms::Constant && test == "llc" {
            o.terms = UrTerms::None;
        } else if is(3, "noconstant") && fisher {
            return Err(SessionError::runtime(498, "p-values are not available"));
        } else if name == "demean" {
            o.demean = true;
        } else if fisher && o.command.is_none() && is(3, "dfuller") {
            o.command = Some("dfuller");
        } else if fisher && o.command.is_none() && is(2, "pperron") {
            o.command = Some("pperron");
        } else if fisher && is(2, "drift") {
            o.drift = true;
        } else {
            return Err(bad());
        }
    }
    // A regression takes no more than 100 lags; the Newey-West lags of `pperron` have no limit.
    if let (Some(UrLags::Fixed(most) | UrLags::Best(_, most)), None | Some("dfuller")) =
        (&o.lags, o.command)
        && *most > 100
    {
        return Err(SessionError::runtime(198, "too many lags"));
    }
    let no_drift = o.command == Some("pperron") || o.terms == UrTerms::Trend;
    if fisher && (o.command.is_none() || o.lags.is_none()) || o.drift && no_drift {
        return Err(SessionError::runtime(198, "invalid combination of options"));
    }
    Ok(o)
}

/// One panel: its rows in the order of time, which of them are in the sample, and the `step` from
/// one period to the next. A missing value or time is `NaN`, and a row without a time comes last.
#[derive(Clone)]
struct UrPanel {
    id: u64,
    step: f64,
    t: Vec<f64>,
    y: Vec<f64>,
    on: Vec<bool>,
}

impl UrPanel {
    fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.y.len()).filter(|&i| self.on[i])
    }

    fn periods(&self) -> f64 {
        self.rows().count() as f64
    }

    /// Whether the rows `i - j` to `i` are successive periods.
    fn run(&self, i: usize, j: usize) -> bool {
        i >= j && self.t[i] - self.t[i - j] == j as f64 * self.step
    }
}

/// The panels of the dataset; every missing value of the panel variable is a panel, too.
fn ur_panels(
    session: &StataSession,
    name: &str,
    mask: &[bool],
) -> Result<Vec<UrPanel>, SessionError> {
    let ds = session.dataset();
    let column = |n: Option<&str>| n.and_then(|n| ds.variable(n));
    let (Some(ids), Some(times), false) =
        (column(ds.ts_panel()), column(ds.ts_var()), mask.is_empty())
    else {
        return Err(SessionError::runtime(
            459,
            "panel and time variables not set; use xtset",
        ));
    };
    let y = column(Some(name)).ok_or_else(|| SessionError::runtime(111, "variable not found"))?;
    if !y.storage_type().is_numeric() {
        return Err(SessionError::type_mismatch(format!(
            "{name} is a string variable"
        )));
    }
    let value = |v: &StataVariable, r: usize| {
        let known = v.data().get_num(r).and_then(StataNum::finite);
        known.unwrap_or(f64::NAN)
    };
    let mut rows = Vec::new();
    for (r, &sampled) in mask.iter().enumerate() {
        let id = ids.data().get_num(r).map_or(u64::MAX, StataNum::sort_key);
        let v = value(y, r);
        rows.push((id, value(times, r), v, sampled && v.is_finite()));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut panels: Vec<UrPanel> = Vec::new();
    for (id, t, v, on) in rows {
        if panels.last().is_none_or(|p| p.id != id) {
            panels.push(UrPanel {
                id,
                step: ts_delta(ds),
                t: Vec::new(),
                y: Vec::new(),
                on: Vec::new(),
            });
        }
        let Some(p) = panels.last_mut() else { continue };
        if p.t.last().is_some_and(|last| t - last < p.step) {
            return Err(SessionError::runtime(
                451,
                "repeated time values within panel",
            ));
        }
        p.t.push(t);
        p.y.push(v);
        p.on.push(on);
    }
    Ok(panels)
}

/// Subtract the sample mean of each period, which leaves nothing outside the sample, nor off the
/// grid of periods that starts at `first`.
fn ur_demean(panels: &mut [UrPanel], first: f64) {
    let mut means: HashMap<u64, (f64, f64)> = HashMap::new();
    for p in panels.iter() {
        for i in p.rows() {
            let m = means.entry(p.t[i].to_bits()).or_default();
            *m = (m.0 + p.y[i], m.1 + 1.0);
        }
    }
    for p in panels {
        for i in 0..p.y.len() {
            let grid = p.on[i] && (p.t[i] - first) % p.step == 0.0;
            let mean = means.get(&p.t[i].to_bits()).filter(|_| grid);
            p.y[i] -= mean.map_or(f64::NAN, |m| m.0 / m.1);
        }
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A sum of squares below this share of the one it is left from is only rounding noise.
const UR_NOISE: f64 = 1e-26;
/// `regress` reports a perfect fit if the residuals keep no more than this share of the total.
pub(crate) const UR_PERFECT: f64 = 1e-14;
/// `regress` omits a column of which the others leave no more than this share, or whose sum of
/// squares left is no larger than the second number, whatever the scale of the others.
pub(crate) const UR_COLLINEAR: [f64; 2] = [1e-9, 1e-19];

/// The residuals of `y` from the columns `xs`, by Gram-Schmidt with a second pass. A column or a
/// residual that is only rounding noise counts as zero. With them, the rank of the columns.
fn ur_residuals<const K: usize>(mut y: [Vec<f64>; K], xs: Vec<Vec<f64>>) -> ([Vec<f64>; K], usize) {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let sweep = |v: &mut Vec<f64>, basis: &[Vec<f64>]| {
        let before = dot(v, v);
        for q in basis.iter().chain(basis) {
            let c = dot(q, v);
            v.iter_mut().zip(q).for_each(|(v, q)| *v -= c * q);
        }
        let after = dot(v, v);
        if after <= UR_NOISE * before {
            v.fill(0.0);
        }
        after.sqrt()
    };
    for mut x in xs {
        let norm = sweep(&mut x, &basis);
        if x.iter().any(|&v| v != 0.0) {
            x.iter_mut().for_each(|v| *v /= norm);
            basis.push(x);
        }
    }
    y.iter_mut().for_each(|v| {
        sweep(v, &basis);
    });
    (y, basis.len())
}

/// Which of the columns `regress` keeps, next to a constant if `centered`: it takes the one with
/// the largest sum of squares left and omits those of which the others leave too small a share.
/// Of equal ones it takes the one that has lost the least, and then the first.
pub(crate) fn ur_kept(mut cols: Vec<Vec<f64>>, centered: bool) -> Vec<bool> {
    let mut kept = vec![false; cols.len()];
    if centered {
        for x in &mut cols {
            let first = x.first().copied().unwrap_or(0.0);
            let mean = x.iter().map(|v| v - first).sum::<f64>() / x.len() as f64;
            x.iter_mut().for_each(|v| *v = *v - first - mean);
        }
    }
    let full: Vec<f64> = cols.iter().map(|x| dot(x, x)).collect();
    loop {
        let mut best = (0, 0.0);
        for (i, x) in cols.iter().enumerate().filter(|&(i, _)| !kept[i]) {
            let (left, most) = (dot(x, x), full[best.0]);
            let better = if (left - best.1).abs() <= 1e-14 * full[i].max(most) {
                full[i] < most * (1.0 - 1e-9)
            } else {
                left > best.1
            };
            let least = (UR_COLLINEAR[0] * full[i]).max(UR_COLLINEAR[1]);
            if left > least && (better || best.1 == 0.0) {
                best = (i, left);
            }
        }
        if best.1 == 0.0 {
            return kept;
        }
        kept[best.0] = true;
        let q = cols[best.0].clone();
        for x in &mut cols {
            for _ in 0..2 {
                let c = dot(&q, x) / best.1;
                x.iter_mut().zip(&q).for_each(|(x, q)| *x -= c * q);
            }
        }
    }
}

/// The deterministic columns of a regression on the periods `rows`.
fn ur_terms(terms: UrTerms, p: &UrPanel, rows: &[usize]) -> Vec<Vec<f64>> {
    let time = |&i: &usize| (p.t[i] - p.t[0]) / p.step;
    let trend = rows.iter().map(time).collect();
    let mut cols = vec![vec![1.0; rows.len()], trend];
    cols.truncate(terms as usize);
    cols
}

/// An augmented Dickey-Fuller regression with the short-run and deterministic terms partialled
/// out of the difference `d` and of the lagged level `v`, whose sum of squares is `vv`; `k` is
/// the rank.
struct UrAdf {
    rows: Vec<usize>,
    d: Vec<f64>,
    v: Vec<f64>,
    vv: f64,
    slope: f64,
    tss: f64,
    rss: f64,
    k: usize,
    lags: usize,
}

impl UrAdf {
    /// Whether the panel is constant, apart from the deterministic terms.
    fn is_flat(&self, terms: UrTerms) -> bool {
        let zero = |x: &[f64]| x.iter().all(|&v| v == 0.0);
        zero(&self.d) && (terms == UrTerms::None || self.vv == 0.0)
    }

    /// Whether the regression leaves residuals that `regress` does not take for a perfect fit.
    fn has_errors(&self) -> bool {
        self.d.len() > self.k && self.rss > UR_PERFECT * self.tss
    }
}

/// Fit with `lags` lagged differences on the rows that `most` lagged differences allow. Values
/// before the sample count as lags, except that `llc` takes only differences of the sample.
/// Its last regression is `pooled`: it partials the level out and so never omits it.
fn ur_adf(
    p: &UrPanel,
    terms: UrTerms,
    [lags, most]: [usize; 2],
    test: &str,
    pooled: bool,
) -> UrAdf {
    let inside = test == "llc";
    let known = |t: usize| (!inside || p.on[t]) && p.y[t - 1].is_finite();
    let used = |&t: &usize| p.run(t, most + 1) && (0..=most).all(|j| known(t - j));
    let rows: Vec<usize> = p.rows().filter(used).collect();
    let diff = |j: usize| {
        rows.iter()
            .map(|&t| p.y[t - j] - p.y[t - j - 1])
            .collect::<Vec<f64>>()
    };
    let mut xs = ur_terms(terms, p, &rows);
    let last = if rows.is_empty() { 0 } else { lags };
    xs.extend((1..=last).map(diff));
    // The constant takes up any shift of the level, which keeps a nearly constant one exact.
    let shifted = rows.first().filter(|_| terms != UrTerms::None);
    let base = shifted.map_or(0.0, |&t| p.y[t - 1]);
    let mut level: Vec<f64> = rows.iter().map(|&t| p.y[t - 1] - base).collect();
    // `regress` omits a column that depends on the others. Only `fisher` has the time variable
    // itself as the trend, the other tests count the periods.
    let fixed = usize::from(terms != UrTerms::None);
    let trend = usize::from(terms == UrTerms::Trend);
    let mut order = xs[fixed..].to_vec();
    if test == "fisher" {
        let times = order[..trend].iter_mut().flatten();
        times.for_each(|t| *t *= p.step);
    }
    order.rotate_left(trend);
    if !pooled {
        order.insert(0, level.clone());
    }
    let mut kept = ur_kept(order, fixed == 1);
    if !pooled && !kept.remove(0) {
        level.fill(0.0);
    }
    kept.rotate_right(trend);
    let mut kept = std::iter::repeat_n(true, fixed).chain(kept);
    xs.retain(|_| kept.next() == Some(true));
    let [total] = ur_residuals([diff(0)], xs[..fixed].to_vec()).0;
    let ([d, v], rank) = ur_residuals([diff(0), level], xs);
    let vv = dot(&v, &v);
    let slope = if vv > 0.0 { dot(&d, &v) / vv } else { 0.0 };
    let mut rss = d.iter().zip(&v).map(|(d, v)| (d - slope * v).powi(2)).sum();
    if rss <= UR_NOISE * dot(&d, &d) {
        rss = 0.0;
    }
    UrAdf {
        rows,
        d,
        v,
        vv,
        slope,
        tss: dot(&total, &total),
        rss,
        k: rank + usize::from(vv > 0.0),
        lags,
    }
}

/// The regression of one panel at its fixed or best lag. The information criteria compare the
/// lags on the rows of the longest one and keep the constant even under `noconstant`.
fn ur_adf_at(
    p: &UrPanel,
    terms: UrTerms,
    lags: &UrLags,
    test: &str,
) -> Result<UrAdf, SessionError> {
    let enough = |fit: UrAdf| match fit.d.len() {
        0 => Err(SessionError::runtime(2000, "no observations")),
        1 => Err(SessionError::runtime(2001, "insufficient observations")),
        _ => Ok(fit),
    };
    let lag = match lags {
        UrLags::Fixed(lag) => *lag,
        UrLags::Best(ic, max) => {
            let terms = if terms == UrTerms::None {
                UrTerms::Constant
            } else {
                terms
            };
            // The last of equal lags wins, and a perfect fit loses to every other.
            let mut best = (0, f64::INFINITY);
            for lag in 0..=*max {
                let fit = enough(ur_adf(p, terms, [lag, *max], test, false))?;
                let n = fit.d.len() as f64;
                let penalty = match ic.as_str() {
                    "aic" => 2.0,
                    "bic" => n.ln(),
                    _ => 2.0 * n.ln().ln(),
                };
                let mut value = n * (fit.rss / n).ln() + penalty * fit.k as f64;
                if !fit.has_errors() {
                    value = f64::INFINITY;
                }
                if value <= best.1 + 1e-9 * best.1.abs().min(1e9) {
                    best = (lag, value);
                }
            }
            best.0
        }
    };
    enough(ur_adf(p, terms, [lag; 2], test, test == "llc"))
}

/// The long-run variance of `d` with a kernel over `lags` lags and divisor `d.len()`.
fn ur_long_run(d: &[f64], kernel: &str, lags: usize) -> f64 {
    let weight = |j: usize| {
        let z = j as f64 / (lags as f64 + 1.0);
        match kernel {
            "quadraticspectral" => {
                let x = 1.2 * std::f64::consts::PI * z;
                3.0 / (x * x) * (x.sin() / x - x.cos())
            }
            _ if z >= 1.0 => 0.0,
            "parzen" if z > 0.5 => 2.0 * (1.0 - z).powi(3),
            "parzen" => 1.0 - 6.0 * z * z * (1.0 - z),
            _ => 1.0 - z,
        }
    };
    let last = if kernel == "quadraticspectral" {
        d.len()
    } else {
        d.len().min(lags + 1)
    };
    let tail = (1..last).map(|j| 2.0 * weight(j) * dot(&d[j..], d));
    (dot(d, d) + tail.sum::<f64>()) / d.len() as f64
}

/// Linear interpolation in the table `values` at the points `knots`; the ends hold beyond it.
fn ur_interpolate(knots: &[f64], values: &[f64], x: f64) -> f64 {
    let hi = knots.partition_point(|&k| k < x);
    if hi == 0 || hi == knots.len() {
        return values[hi.min(knots.len() - 1)];
    }
    let w = (x - knots[hi - 1]) / (knots[hi] - knots[hi - 1]);
    values[hi - 1] * (1.0 - w) + values[hi] * w
}

/// Levin-Lin-Chu mean and standard-deviation adjustments by average regression length, without
/// terms, with a constant, and with a trend: the published values except `.971` (published
/// `.871`), which is what Stata 19.5 returns at length 40 with a trend.
const LLC_T: [f64; 12] = [
    25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 250.0,
];
const LLC: [f64; 72] = [
    0.004, 0.003, 0.002, 0.002, 0.001, 0.001, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 1.049, 1.035, 1.027,
    1.021, 1.017, 1.014, 1.011, 1.008, 1.007, 1.006, 1.005, 1.001, -0.554, -0.546, -0.541, -0.537,
    -0.533, -0.531, -0.527, -0.524, -0.521, -0.52, -0.518, -0.509, 0.919, 0.889, 0.867, 0.85,
    0.837, 0.826, 0.81, 0.798, 0.789, 0.782, 0.776, 0.742, -0.703, -0.674, -0.653, -0.637, -0.624,
    -0.614, -0.598, -0.587, -0.578, -0.571, -0.566, -0.533, 1.003, 0.949, 0.906, 0.971, 0.842,
    0.818, 0.78, 0.751, 0.728, 0.71, 0.695, 0.603,
];

/// Im-Pesaran-Shin mean and variance of `t`, then of `t-tilde`, by number of periods.
const IPS_T: [f64; 14] = [
    6.0, 7.0, 8.0, 9.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 100.0, 500.0, 1000.0,
];
const IPS: [f64; 56] = [
    -1.52, -1.514, -1.501, -1.501, -1.504, -1.514, -1.522, -1.52, -1.526, -1.523, -1.527, -1.532,
    -1.531, -1.529, 1.745, 1.414, 1.228, 1.132, 1.069, 0.923, 0.851, 0.809, 0.789, 0.77, 0.76,
    0.735, 0.715, 0.707, -1.125, -1.178, -1.214, -1.244, -1.274, -1.349, -1.395, -1.423, -1.439,
    -1.463, -1.477, -1.504, -1.526, -1.526, 0.497, 0.506, 0.506, 0.527, 0.521, 0.565, 0.592, 0.609,
    0.623, 0.639, 0.656, 0.683, 0.704, 0.702,
];

/// Im-Pesaran-Shin mean (nine rows, by lags) and variance (nine rows) of `t` in thousandths by
/// number of periods, with a constant and then with a trend. Zero: not tabulated.
const IPS_LAG_T: [f64; 10] = [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 100.0];
const IPS_LAG: [i16; 360] = [
    -1504, -1514, -1522, -1520, -1526, -1523, -1527, -1519, -1524, -1532, -1488, -1503, -1516,
    -1514, -1519, -1520, -1524, -1519, -1522, -1530, -1319, -1387, -1428, -1443, -1460, -1476,
    -1493, -1490, -1498, -1514, -1306, -1366, -1413, -1433, -1453, -1471, -1489, -1486, -1495,
    -1512, -1171, -1260, -1329, -1363, -1394, -1428, -1454, -1458, -1470, -1495, 0, 0, -1313,
    -1351, -1384, -1421, -1451, -1454, -1467, -1494, 0, 0, 0, -1289, -1331, -1380, -1418, -1427,
    -1444, -1476, 0, 0, 0, -1273, -1319, -1371, -1411, -1423, -1441, -1474, 0, 0, 0, -1212, -1266,
    -1329, -1377, -1393, -1415, -1456, 1069, 923, 851, 809, 789, 770, 760, 749, 736, 735, 1255,
    1011, 915, 861, 831, 803, 781, 770, 753, 745, 1421, 1078, 969, 905, 865, 830, 798, 789, 766,
    754, 1759, 1181, 1037, 952, 907, 858, 819, 802, 782, 761, 2080, 1279, 1097, 1005, 946, 886,
    842, 819, 801, 771, 0, 0, 1171, 1055, 980, 912, 863, 839, 814, 781, 0, 0, 0, 1114, 1023, 942,
    886, 858, 834, 795, 0, 0, 0, 1164, 1062, 968, 910, 875, 851, 806, 0, 0, 0, 1217, 1105, 996,
    929, 896, 871, 818, -2166, -2167, -2168, -2167, -2172, -2173, -2176, -2174, -2174, -2177,
    -2173, -2169, -2172, -2172, -2173, -2177, -2180, -2178, -2176, -2179, -1914, -1999, -2047,
    -2074, -2095, -2120, -2137, -2143, -2146, -2158, -1922, -1977, -2032, -2065, -2091, -2117,
    -2137, -2142, -2146, -2158, -1750, -1823, -1911, -1968, -2009, -2057, -2091, -2103, -2114,
    -2135, 0, 0, -1888, -1955, -1998, -2051, -2087, -2101, -2111, -2135, 0, 0, 0, -1868, -1923,
    -1995, -2042, -2065, -2081, -2113, 0, 0, 0, -1851, -1912, -1986, -2036, -2063, -2079, -2112, 0,
    0, 0, -1761, -1835, -1925, -1987, -2204, -2046, -2088, 1132, 869, 763, 713, 690, 655, 633, 621,
    610, 597, 1453, 975, 845, 769, 734, 687, 654, 641, 627, 605, 1627, 1036, 882, 796, 756, 702,
    661, 653, 634, 613, 2482, 1214, 983, 861, 808, 735, 688, 674, 650, 625, 3947, 1332, 1052, 913,
    845, 759, 705, 685, 662, 629, 0, 0, 1165, 991, 899, 792, 730, 705, 673, 638, 0, 0, 0, 1055,
    945, 828, 753, 725, 689, 650, 0, 0, 0, 1145, 1009, 872, 786, 747, 713, 661, 0, 0, 0, 1208,
    1063, 902, 808, 766, 728, 670,
];

/// Im-Pesaran-Shin critical values of t-bar in negative hundredths by number of periods: eight
/// rows by number of panels for each of 1%, 5% and 10%, with a constant and then with a trend.
const IPS_CV_N: [f64; 7] = [5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 50.0];
const IPS_CV_T: [f64; 10] = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0];
const IPS_CV: [i16; 528] = [
    379, 266, 254, 250, 246, 244, 243, 242, 242, 240, 240, 345, 247, 238, 233, 232, 231, 229, 228,
    228, 228, 227, 306, 232, 224, 221, 219, 218, 216, 216, 216, 216, 215, 279, 214, 210, 208, 207,
    205, 204, 205, 204, 204, 204, 261, 206, 202, 200, 199, 199, 198, 198, 198, 197, 197, 251, 201,
    197, 195, 194, 194, 193, 193, 193, 193, 192, 220, 185, 183, 182, 182, 182, 181, 181, 181, 181,
    181, 200, 175, 174, 173, 173, 173, 173, 173, 173, 173, 173, 276, 228, 221, 219, 218, 216, 216,
    215, 216, 215, 215, 257, 217, 211, 209, 208, 207, 207, 206, 206, 206, 205, 242, 206, 202, 199,
    199, 199, 198, 198, 197, 198, 197, 228, 195, 192, 191, 190, 190, 190, 189, 189, 189, 189, 218,
    189, 187, 186, 185, 185, 185, 185, 184, 184, 184, 211, 185, 183, 182, 182, 182, 182, 181, 181,
    181, 181, 195, 175, 174, 173, 173, 173, 173, 173, 173, 173, 173, 184, 168, 167, 167, 167, 167,
    167, 167, 167, 167, 167, 238, 210, 206, 204, 204, 202, 202, 202, 202, 202, 201, 227, 201, 198,
    196, 195, 195, 195, 195, 194, 195, 194, 217, 193, 190, 189, 188, 188, 188, 188, 188, 188, 188,
    206, 185, 183, 182, 182, 182, 181, 181, 181, 181, 181, 200, 180, 179, 178, 178, 178, 178, 178,
    178, 177, 177, 196, 177, 176, 175, 175, 175, 175, 175, 175, 175, 175, 185, 170, 169, 169, 169,
    169, 168, 168, 168, 168, 169, 177, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 812, 342,
    321, 313, 309, 305, 303, 302, 300, 300, 299, 736, 320, 303, 297, 294, 293, 290, 288, 288, 287,
    286, 644, 303, 288, 284, 282, 279, 278, 277, 276, 275, 275, 572, 286, 274, 271, 269, 268, 267,
    265, 266, 265, 264, 554, 275, 267, 263, 262, 261, 259, 260, 259, 258, 258, 516, 269, 261, 258,
    258, 256, 255, 255, 255, 254, 254, 450, 253, 248, 246, 245, 245, 244, 244, 244, 244, 243, 400,
    242, 239, 238, 237, 237, 236, 236, 236, 236, 236, 466, 298, 287, 282, 280, 279, 277, 276, 275,
    275, 275, 438, 285, 276, 272, 270, 269, 268, 267, 267, 266, 266, 411, 274, 266, 263, 262, 260,
    260, 259, 259, 258, 258, 388, 263, 257, 255, 253, 253, 252, 252, 252, 251, 251, 373, 256, 252,
    249, 248, 248, 248, 247, 247, 246, 246, 362, 252, 248, 246, 245, 245, 244, 244, 244, 244, 243,
    335, 242, 238, 238, 237, 237, 236, 236, 236, 236, 236, 313, 234, 232, 232, 231, 231, 231, 231,
    231, 231, 231, 373, 277, 270, 267, 265, 264, 263, 262, 263, 262, 262, 360, 268, 262, 259, 258,
    257, 257, 256, 256, 255, 255, 345, 259, 254, 252, 251, 251, 250, 250, 250, 249, 249, 333, 252,
    247, 246, 245, 245, 244, 244, 244, 244, 244, 326, 247, 244, 242, 241, 241, 241, 240, 240, 240,
    240, 318, 244, 240, 239, 239, 238, 238, 238, 238, 238, 238, 302, 236, 233, 233, 233, 232, 232,
    232, 232, 232, 232, 290, 230, 229, 228, 228, 228, 228, 228, 228, 228, 228,
];

/// Returned scalars and macros.
type UrResults = (Vec<(&'static str, f64)>, Vec<(&'static str, String)>);

/// Execute `xtunitroot {llc|ips|fisher} varname [if] [in] [, options]`: panel unit-root tests,
/// black-box verified against Stata 19.5. The other tests are refused by name.
pub fn exec_xtunitroot(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let done = with_ts_columns(session, true, |session| {
        exec_xtunitroot_inner(session, rest)
    });
    if done.is_err() {
        session.r_returns_mut().clear();
    }
    done
}

fn exec_xtunitroot_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options_relocated(rest)?;
    let main = main.trim();
    let (test, body) = main.split_at(main.find(char::is_whitespace).unwrap_or(main.len()));
    match test {
        "llc" | "ips" | "fisher" => {}
        "ht" | "breitung" | "hadri" => {
            return Err(SessionError::not_implemented(format!("xtunitroot {test}")));
        }
        _ => return Err(SessionError::runtime(198, format!("invalid test {test}"))),
    }
    let o = parse_ur_options(test, &opts_raw)?;
    let (varlist, if_expr, in_range) = extract_if_in(body)?;
    if varlist.contains('[') {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let names = resolve_ts_varlist(session, &varlist)?;
    let name = match &names[..] {
        [] => return Err(SessionError::runtime(100, "varlist required")),
        [name] => name,
        _ => return Err(SessionError::runtime(103, "too many variables specified")),
    };
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let mut panels = ur_panels(session, name, &mask)?;
    let gap = |p: &UrPanel| p.rows().any(|i| i > 0 && !p.run(i, 1));
    if test != "fisher" && panels.iter().any(gap) {
        return Err(SessionError::runtime(498, "the time variable has gaps"));
    }
    let first = panels.iter().map(|p| p.t[0]).fold(f64::INFINITY, f64::min);
    panels.retain(|p| p.on.contains(&true));
    if let (Some(p), "fisher") = (panels.first(), test) {
        ur_adf_at(p, o.terms, &UrLags::Fixed(o.fisher_lags()), "fisher")?;
    }
    if o.demean {
        ur_demean(&mut panels, first);
    }
    // Balanced: panels of one length, and every period with the same number of them.
    let mut sizes: HashMap<u64, usize> = HashMap::new();
    for p in &panels {
        p.rows()
            .for_each(|i| *sizes.entry(p.t[i].to_bits()).or_default() += 1);
    }
    let mut sizes = sizes.into_values();
    let size = sizes.next();
    let balanced = sizes.all(|n| Some(n) == size)
        && panels.windows(2).all(|w| w[0].periods() == w[1].periods());
    if !balanced && test == "llc" {
        return Err(SessionError::runtime(498, "llc needs balanced panels"));
    }
    // Stata's results for a sample with holes are not reproduced for this test.
    let hole = |p: &UrPanel| p.rows().zip(p.rows().skip(1)).any(|(a, b)| b != a + 1);
    if test == "llc" && panels.iter().any(hole) {
        return Err(SessionError::not_implemented("xtunitroot llc with holes"));
    }
    let (mut scalars, mut macros) = match test {
        "llc" => ur_llc(&o, &panels)?,
        "ips" => ur_ips(&o, &panels, balanced)?,
        _ => ur_fisher(&o, &panels)?,
    };
    let n = panels.len() as f64;
    let obs = panels.iter().map(UrPanel::periods).sum::<f64>();
    scalars.extend([("N_g", n), ("N_t", obs / n)]);
    macros.push(("test", test.to_string()));
    if test == "fisher" {
        scalars.push(("N", obs));
    } else {
        let terms = ["noconstant", "constant", "trend"][o.terms as usize];
        macros.push(("deterministics", terms.to_string()));
    }
    if o.demean {
        macros.push(("demean", "demean".to_string()));
    }
    session.write_output_line(&format!("Panel unit-root test ({test}) for {name}"));
    for (name, value) in &scalars {
        session.write_output_line(&format!("{name:>12} = {value:.4}"));
    }
    let r = session.r_returns_mut();
    r.clear();
    for (name, value) in scalars {
        r.set_scalar(name, StataScalar::from_f64(value));
    }
    for (name, value) in macros {
        r.set_macro(name, value);
    }
    Ok(())
}

/// Levin, Lin and Chu (2002): a pooled regression of the residualized differences on the
/// residualized levels, both scaled by the panel's error standard deviation.
fn ur_llc(o: &UrOptions, panels: &[UrPanel]) -> Result<UrResults, SessionError> {
    let lags = o.lags.as_ref().unwrap_or(&UrLags::Fixed(1));
    let (kernel, hac) = o.kernel;
    let n = panels.len() as f64;
    let short = || SessionError::runtime(2000, "no observations");
    let (mut rows, mut used, mut rule, mut ratio) = (0.0, 0.0, 0.0, 0.0);
    let (mut flat, mut moving, mut within) = (0.0, 0.0, 0.0);
    // The slope of every panel and its weight in the pooled regression.
    let mut slopes: Vec<(f64, f64)> = Vec::new();
    for p in panels {
        let fit = ur_adf_at(p, o.terms, lags, "llc").map_err(|_| short())?;
        // The rule counts the rows of the panel in the dataset, not in the sample.
        let own = (3.21 * (p.y.len() as f64).cbrt()).floor();
        rows += fit.d.len() as f64;
        used += fit.lags as f64;
        rule += own;
        // The regression that gives the variance omits a level of the smallest scale, and then
        // the whole difference is left as its residuals.
        let total = dot(&fit.d, &fit.d);
        let (left, rank) = if fit.vv <= UR_COLLINEAR[1] {
            (total, fit.k - usize::from(fit.vv > 0.0))
        } else {
            (fit.rss, fit.k)
        };
        if fit.is_flat(o.terms) || fit.d.len() > rank && left <= UR_PERFECT * total {
            // A panel without errors counts, but adds nothing to the regression.
            flat += 1.0;
            continue;
        }
        moving += fit.d.len() as f64;
        if fit.d.len() <= rank {
            return Err(short());
        }
        let variance = left / fit.d.len() as f64;
        within += fit.rss / variance;
        slopes.push((fit.slope, fit.vv / variance));
        let at: Vec<usize> = p
            .rows()
            .filter(|&t| p.run(t, 1) && p.y[t - 1].is_finite())
            .collect();
        let steps = at.iter().map(|&t| p.y[t] - p.y[t - 1]).collect();
        let [steps] = ur_residuals([steps], ur_terms(o.terms, p, &at)).0;
        ratio += (ur_long_run(&steps, kernel, hac.unwrap_or(own as usize)) / variance).sqrt();
    }
    if flat == n {
        return Err(short());
    }
    ratio /= n - flat;
    let vv = slopes.iter().map(|(_, w)| w).sum::<f64>();
    // Without a level that varies in any panel, the slope and its standard error are zero.
    let by_level = |x: f64| if vv > 0.0 { x / vv } else { 0.0 };
    let delta = by_level(slopes.iter().map(|(b, w)| b * w).sum::<f64>());
    let between = slopes.iter().map(|(b, w)| (b - delta).powi(2) * w);
    let variance = (within + between.sum::<f64>()) / moving;
    let se = by_level(variance).sqrt();
    let ttilde = rows / n;
    let terms = o.terms as usize;
    let (mean, sd) = if ttilde > 250.0 {
        [(0.0, 1.0), (-0.5, 0.707), (-0.5, 0.5)][terms]
    } else {
        let at = |j: usize| ur_interpolate(&LLC_T, &LLC[12 * (2 * terms + j)..], ttilde);
        (at(0), at(1))
    };
    let td = delta / se;
    let tds = (td - rows * ratio / variance * se * mean) / sd;
    let mut scalars = vec![
        ("tds", tds),
        ("p_tds", norm_cdf(tds)),
        ("td", td),
        ("delta", delta),
    ];
    scalars.extend([
        ("se_delta", se),
        ("Var_ep", variance),
        ("sbar", ratio),
        ("ttilde", ttilde),
    ]);
    scalars.extend([("mu_adj", mean), ("sig_adj", sd), ("N", rows)]);
    let mut macros = vec![("hac_kernel", kernel.to_string())];
    if o.terms == UrTerms::None {
        let p = if td.is_finite() {
            norm_cdf(td)
        } else {
            f64::NAN
        };
        scalars.push(("p_td", p));
    }
    match lags {
        UrLags::Fixed(lags) => scalars.push(("adf_lags", *lags as f64)),
        UrLags::Best(ic, _) => {
            scalars.push(("adf_lagm", used / n));
            macros.push(("adf_method", ic.clone()));
        }
    }
    if let Some(lags) = hac {
        scalars.push(("hac_lags", lags as f64));
    } else {
        scalars.push(("hac_lagm", rule / n));
        macros.push(("hac_method", "llc".to_string()));
    }
    Ok((scalars, macros))
}

/// Mean and variance of a panel's Dickey-Fuller `t` with `lags` lagged differences, if tabulated.
fn ur_ips_lag_moments(trend: usize, lags: usize, periods: f64) -> Option<[f64; 2]> {
    let table = |j: usize| {
        let row = IPS_LAG.chunks(10).nth(9 * (2 * trend + j) + lags)?;
        let row: Vec<f64> = row.iter().map(|&m| f64::from(m) / 1000.0).collect();
        let first = row.iter().position(|&m| m != 0.0)?;
        (first == 0 || periods >= IPS_LAG_T[first])
            .then(|| ur_interpolate(&IPS_LAG_T, &row, periods))
    };
    if lags > 8 {
        None
    } else {
        Some([table(0)?, table(1)?])
    }
}

/// Im, Pesaran and Shin (2003): the average of the panels' Dickey-Fuller statistics.
fn ur_ips(o: &UrOptions, panels: &[UrPanel], balanced: bool) -> Result<UrResults, SessionError> {
    let n = panels.len() as f64;
    let trend = usize::from(o.terms == UrTerms::Trend);
    let (mut rows, mut used, mut shortest) = (0.0, 0.0, f64::INFINITY);
    // Averages over the panels: the statistic, its mean, and its variance, for `t` and `t-tilde`.
    let mut sums = [[0.0; 3]; 2];
    for p in panels {
        let lags = o.lags.as_ref().unwrap_or(&UrLags::Fixed(0));
        let periods = p.periods();
        // A lag criterion takes every period from the first to the last one of the sample.
        let mut whole = p.clone();
        if let (UrLags::Best(..), Some(first), Some(last)) =
            (lags, p.rows().next(), p.rows().last())
        {
            if !p.run(last, last - first) || p.y[first..=last].iter().any(|v| v.is_nan()) {
                return Err(SessionError::not_implemented(
                    "xtunitroot lag criteria with missing values inside a panel",
                ));
            }
            whole.on[first..=last].fill(true);
        }
        let p = &whole;
        let fit = ur_adf_at(p, o.terms, lags, "ips")?;
        let len = fit.d.len() as f64;
        let freedom = len - fit.k as f64;
        let tested = fit.vv > 0.0 && fit.has_errors();
        let missing = if tested { 0.0 } else { f64::NAN };
        let t = |variance: f64| fit.slope / (variance / fit.vv).sqrt() + missing;
        // `t-tilde` takes the error variance of a random walk with drift.
        let walk = ur_adf(p, UrTerms::Constant, [0; 2], "ips", false).d;
        let stats = [t(fit.rss / freedom), t(dot(&walk, &walk) / (len - 1.0))];
        for i in 0..2 {
            let [mean, variance] = if o.lags.is_some() {
                ur_ips_lag_moments(trend, fit.lags, periods)
                    .ok_or_else(|| SessionError::runtime(498, "no moments for these lags"))?
            } else if periods > 1000.0 {
                [-1.533, 0.706]
            } else {
                [0, 1].map(|j| ur_interpolate(&IPS_T, &IPS[14 * (2 * i + j)..], periods))
            };
            for (sum, v) in sums[i].iter_mut().zip([stats[i], mean, variance]) {
                *sum += v / n;
            }
        }
        rows += len;
        used += fit.lags as f64;
        shortest = shortest.min(periods);
    }
    let z = sums.map(|[stat, mean, variance]| n.sqrt() * (stat - mean) / variance.sqrt());
    let mut scalars = vec![("N", rows)];
    let mut macros = Vec::new();
    match &o.lags {
        None => {
            let least = if balanced { 6.0 + trend as f64 } else { 10.0 };
            let p = if shortest >= least {
                norm_cdf(z[1])
            } else {
                f64::NAN
            };
            let [tbar, ttildebar] = sums.map(|s| if n > 0.0 { s[0] } else { f64::NAN });
            scalars.extend([("tbar", tbar), ("ttildebar", ttildebar), ("zt", z[0])]);
            scalars.extend([("zttildebar", z[1]), ("p_zttildebar", p)]);
        }
        Some(lags) => {
            scalars.extend([("wtbar", z[0]), ("p_wtbar", norm_cdf(z[0]))]);
            if let UrLags::Best(ic, _) = lags {
                scalars.push(("lagm", used / n.max(1.0)));
                macros.push(("adf_method", ic.clone()));
            } else {
                scalars.push(("lags", used / n.max(1.0)));
            }
        }
    }
    if balanced && o.lags.is_none() {
        let row = IPS_CV_N.partition_point(|&k| k < n);
        let column = IPS_CV_T.partition_point(|&k| k < shortest);
        for (i, name) in ["cv_1", "cv_5", "cv_10"].into_iter().enumerate() {
            let value = IPS_CV[11 * (8 * (3 * trend + i) + row) + column];
            scalars.push((name, -f64::from(value) / 100.0));
        }
    }
    Ok((scalars, macros))
}

/// Fisher-type tests (Choi 2001): combine the p-values of a unit-root test on every panel. A
/// panel too short for the test does not count, but the first one stops the command.
fn ur_fisher(o: &UrOptions, panels: &[UrPanel]) -> Result<UrResults, SessionError> {
    if panels.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let command = o.command.unwrap_or("dfuller");
    let terms = match o.terms {
        UrTerms::Trend => "trend ",
        _ if o.drift => "drift ",
        _ => "",
    };
    let lags = match o.lags {
        Some(UrLags::Fixed(lags)) => lags,
        _ => 0,
    };
    let options = format!("{terms}lags({lags})");
    let mut p_values = Vec::new();
    for p in panels {
        let own = UrLags::Fixed(o.fisher_lags());
        let Ok(mut fit) = ur_adf_at(p, o.terms, &own, "fisher") else {
            continue;
        };
        if command == "pperron" {
            // Its regression has the level on the left, with the same residuals.
            let level = fit.rows.iter().map(|&t| p.y[t]).collect();
            let [level] = ur_residuals([level], vec![vec![1.0; fit.rows.len()]]).0;
            fit.tss = dot(&level, &level);
        }
        if fit.vv > 0.0 && fit.has_errors() {
            p_values.push(ur_panel_p_value(o, p, &fit, lags).max(f64::EPSILON));
        } else if !o.drift {
            // A perfect fit has no statistic, which counts as a p-value of one.
            p_values.push(1.0);
        }
    }
    let n = p_values.len() as f64;
    let chi = (2.0 * p_values.iter().map(|p| p.ln()).sum::<f64>()).abs();
    let modified = (chi - 2.0 * n) / (2.0 * n.sqrt());
    // The other two statistics leave out p-values of one, which they would send to infinity.
    p_values.retain(|&p| p < 1.0);
    let m = p_values.len() as f64;
    let sum = |f: fn(f64) -> f64| p_values.iter().map(|&p| f(p)).sum::<f64>();
    let z = sum(norm_inv) / m.sqrt();
    let scale = 3.0 * (5.0 * m + 3.0) / (m * (5.0 * m + 2.0));
    let l = scale.sqrt() / std::f64::consts::PI * sum(|p| (p / (1.0 - p)).ln());
    let df = 5.0 * m + 4.0;
    let tail = 0.5 * two_sided_tail(l, Some(df));
    let mut scalars = vec![
        ("P", chi),
        ("df_P", 2.0 * n),
        ("p_P", chi2_tail(2.0 * n, chi) + 0.0 * modified),
    ];
    scalars.extend([("Z", z), ("p_Z", norm_cdf(z)), ("L", l), ("df_L", df)]);
    scalars.extend([
        ("p_L", if l < 0.0 { tail } else { 1.0 - tail }),
        ("Pm", modified),
    ]);
    scalars.push(("p_Pm", norm_cdf(-modified)));
    Ok((
        scalars,
        vec![("options", options), ("urtest", command.to_string())],
    ))
}

/// The p-value of `dfuller`, or of `pperron` with `lags` Newey-West lags, from a panel's regression.
fn ur_panel_p_value(o: &UrOptions, p: &UrPanel, fit: &UrAdf, lags: usize) -> f64 {
    let n = fit.d.len() as f64;
    let freedom = n - fit.k as f64;
    let mut t = fit.slope / (fit.rss / freedom / fit.vv).sqrt();
    if o.command == Some("pperron") {
        let errors = fit.d.iter().zip(&fit.v).map(|(d, v)| d - fit.slope * v);
        let errors: Vec<f64> = errors.collect();
        let short = fit.rss / n;
        let mut long = short;
        for (i, &row) in fit.rows.iter().enumerate() {
            for (j, &other) in fit.rows[..i].iter().enumerate().rev() {
                let lag = (p.t[row] - p.t[other]) / p.step;
                if lag > lags as f64 {
                    break;
                }
                long += 2.0 * (1.0 - lag / (lags as f64 + 1.0)) * errors[i] * errors[j] / n;
            }
        }
        let spread = n / fit.vv.sqrt();
        t = (short / long).sqrt() * t - 0.5 * (long - short) / long.sqrt() * spread;
    }
    if o.drift {
        let tail = 0.5 * two_sided_tail(t, Some(freedom));
        // One less the upper tail, as in Stata, which rounds the smallest values.
        return 1.0 - if t <= 0.0 { 1.0 - tail } else { tail };
    }
    if t.is_finite() {
        mackinnon_p(t, o.terms == UrTerms::Trend)
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------------------------
// prais
// ---------------------------------------------------------------------------------------------

/// How `prais` estimates the autocorrelation from the residuals (`rhotype()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PraisRho {
    Regress,
    Freg,
    Tscorr,
    Dw,
    Theil,
    Nagar,
}

/// The names of `rhotype()` with the shortest abbreviation that `prais` takes.
const PRAIS_RHO: [(&str, usize, PraisRho); 6] = [
    ("regress", 3, PraisRho::Regress),
    ("freg", 4, PraisRho::Freg),
    ("tscorr", 3, PraisRho::Tscorr),
    ("dw", 2, PraisRho::Dw),
    ("theil", 2, PraisRho::Theil),
    ("nagar", 3, PraisRho::Nagar),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PraisVce {
    Ols,
    Robust,
    Hc2,
    Hc3,
    Cluster(String),
}

struct PraisOptions {
    corc: bool,
    twostep: bool,
    ssesearch: bool,
    rhotype: PraisRho,
    /// What `e(rhotype)` says.
    rhotype_name: String,
    vce: PraisVce,
    noconstant: bool,
    hascons: bool,
    savespace: bool,
    nodw: bool,
    nolog: bool,
    max_iterations: i64,
    tolerance: f64,
    level: f64,
    display: DisplayOptions,
    /// An error in the options that Stata finds only after it has looked at the sample.
    late_error: Option<SessionError>,
}

/// The coefficient-table options, with their shortest abbreviations at a fit and at a replay.
/// They change the display only.
const PRAIS_DISPLAY: [(&str, usize, usize); 24] = [
    ("coeflegend", 5, 5),
    ("nocoeflegend", 7, 7),
    ("selegend", 8, 8),
    ("omitted", 4, 4),
    ("noomitted", 6, 6),
    ("emptycells", 5, 5),
    ("noemptycells", 7, 7),
    ("baselevels", 4, 4),
    ("nobaselevels", 6, 6),
    ("allbaselevels", 7, 7),
    ("noallbaselevels", 9, 9),
    ("fvlabel", 5, 5),
    ("nofvlabel", 7, 7),
    ("lstretch", 4, 8),
    ("nolstretch", 6, 10),
    ("cnsreport", 4, 4),
    ("vsquish", 7, 7),
    ("novsquish", 9, 9),
    ("noci", 4, 4),
    ("nopvalues", 4, 4),
    ("noabbrev", 8, 8),
    ("markdown", 8, 8),
    ("fvwrap", 6, 6),
    ("fvwrapon", 8, 8),
];

/// The table option that `t` is, if any, or an error in it. `seen` are the ones before it.
fn prais_table_option(
    t: &OptionToken,
    replay: bool,
    seen: &mut Vec<&'static str>,
) -> Result<bool, SessionError> {
    let (name, arg) = (t.name.as_str(), t.arg.as_deref());
    let bad = |rc| SessionError::runtime(rc, format!("option {} invalid", t.raw));
    let text = arg.unwrap_or_default().trim().trim_matches('"').trim();
    // At a fit, the shortened forms of a format are an option of their own beside the full one.
    let formats = ["cformat", "pformat", "sformat"];
    let format = formats.into_iter().find_map(|full| match name {
        _ if name == full => Some(full),
        _ if !replay && abbrev(name, full, 2) => Some(&full[..2]),
        _ => None,
    });
    if let Some(format) = format {
        if arg.is_none() || seen.contains(&format) {
            return Err(bad(198));
        }
        seen.push(format);
        return match text.is_empty() || is_valid_numeric_stata_fmt(text) {
            true => Ok(true),
            false => Err(bad(7)),
        };
    }
    let known = PRAIS_DISPLAY
        .iter()
        .find(|(n, fit, again)| abbrev(name, n, if replay { *again } else { *fit }));
    let Some((key, ..)) = known else {
        return Ok(false);
    };
    let valid = match *key {
        "fvwrap" => arg.is_some() && (text.is_empty() || text.parse::<u32>().is_ok()),
        "fvwrapon" => {
            let to = ["word", "width"].iter().any(|to| abbrev(text, to, 2));
            arg.is_some() && (text.is_empty() || to)
        }
        _ => arg.is_none(),
    };
    // Most negations may be repeated, and stand beside what they negate if that is the default.
    let harmless =
        (key.starts_with("no") || *key == "cnsreport") && !["noci", "nopvalues"].contains(key);
    let opposite = |other: &&&str| {
        let negated = |a: &str, b: &str| a.strip_prefix("no") == Some(b);
        let free = ["vsquish", "coeflegend"].iter().any(|n| key.ends_with(n));
        !free && (negated(key, other) || negated(other, key))
    };
    let pair = |a: &str, b: &str| *key == a && seen.contains(&b) || *key == b && seen.contains(&a);
    let exclusive = [
        ("noci", "nopvalues"),
        ("nobaselevels", "allbaselevels"),
        ("coeflegend", "selegend"),
    ];
    if !valid
        || seen.contains(key) && !harmless
        || seen.iter().any(|other| opposite(&other))
        || exclusive.iter().any(|(a, b)| pair(a, b))
    {
        return Err(bad(198));
    }
    seen.push(key);
    Ok(true)
}

/// The variable named in `cluster()`: none, one, or an error (`r(103)` for more).
fn prais_cluster(session: &StataSession, names: &str) -> Result<PraisVce, SessionError> {
    let names = names.trim();
    if names.is_empty() {
        return Ok(PraisVce::Ols);
    }
    if names.contains(['.', '#']) {
        let what = "factor-variable and time-series operators not allowed";
        return Err(SessionError::runtime(101, what));
    }
    if names.starts_with(|c: char| c.is_ascii_digit()) {
        return Err(SessionError::runtime(198, format!("{names} invalid name")));
    }
    let mut names = resolve_varlist(session.dataset(), names, false)?;
    match names.len() {
        1 => Ok(PraisVce::Cluster(names.remove(0))),
        _ => Err(SessionError::runtime(103, "cluster(): too many variables")),
    }
}

/// The level of the table from all `level()` options, of which the first counts. The second and
/// the third must be the default, and only a fit takes a fourth. A level within the relative
/// distance 1e-3 of the default is the default.
fn prais_level(session: &StataSession, given: &[&str], fit: bool) -> Result<f64, SessionError> {
    let default = confidence_level(session);
    let mut level = default;
    for (i, text) in given.iter().enumerate() {
        let value = match text.is_empty() {
            true => default,
            false => parse_level_option(Some(text))?,
        };
        let is_default = (value - default).abs() <= 1e-3 * (default + 1.0);
        if (1..3).contains(&i) && !is_default || i >= 3 + usize::from(fit) {
            let what = "option level() may be specified only once";
            return Err(SessionError::runtime(198, what));
        }
        if i == 0 && !is_default {
            level = value;
        }
    }
    Ok(level)
}

/// The options of `prais`. Errors in the table options, in `level()` and in the types of standard
/// errors come at once, all others go to `late_error`.
fn parse_prais_options(
    session: &mut StataSession,
    raw: &str,
) -> Result<PraisOptions, SessionError> {
    let mut o = PraisOptions {
        corc: false,
        twostep: false,
        ssesearch: false,
        rhotype: PraisRho::Regress,
        rhotype_name: String::new(),
        vce: PraisVce::Ols,
        noconstant: false,
        hascons: false,
        savespace: false,
        nodw: false,
        nolog: false,
        max_iterations: 100,
        tolerance: 1e-6,
        level: confidence_level(session),
        display: DisplayOptions::default(),
        late_error: None,
    };
    let invalid = |t: &OptionToken| SessionError::runtime(198, format!("option {} invalid", t.raw));
    let mut late = |t: &OptionToken| {
        o.late_error.get_or_insert_with(|| invalid(t));
    };
    let mut constant = false;
    let (mut seen, mut table): (Vec<&str>, Vec<&'static str>) = Default::default();
    // `vce()`, and `robust` and `cluster()`, which go together with some of its types.
    let (mut hc, mut robust, mut cluster, mut vce_token) = (None, false, None, None);
    let tokens = split_option_tokens(raw);
    let mut levels = Vec::new();
    for t in &tokens {
        let (name, arg) = (t.name.as_str(), t.arg.as_deref());
        if prais_table_option(t, false, &mut table)? {
            continue;
        }
        let with_argument = [
            ("rhotype", 3),
            ("iterate", 2),
            ("tolerance", 3),
            ("level", 1),
            ("vce", 3),
            ("cluster", 2),
            ("eform", 2),
            ("depname", 3),
        ];
        let known = with_argument.iter().find(|(n, min)| abbrev(name, n, *min));
        let key = if let Some((key, _)) = known {
            if arg.is_none() {
                late(t);
                continue;
            }
            *key
        } else {
            let plain = [
                ("corc", 4),
                ("twostep", 3),
                ("ssesearch", 3),
                ("noconstant", 3),
                ("constant", 1),
                ("hascons", 1),
                ("savespace", 4),
                ("nodw", 4),
                ("dw", 2),
                ("nolog", 4),
                ("log", 2),
                ("robust", 1),
                ("hc2", 3),
                ("hc3", 3),
                ("noheader", 3),
                ("header", 2),
                ("notable", 5),
                ("table", 3),
                ("beta", 1),
                ("trace", 2),
                ("detail", 3),
                ("plus", 4),
                ("mse1", 4),
                ("nobeta", 3),
                ("notrace", 4),
                ("nodetail", 5),
                ("nosavespace", 6),
                ("nocorc", 6),
                ("notwostep", 5),
                ("nohascons", 4),
                ("norobust", 3),
                ("nohc2", 5),
                ("nohc3", 5),
                ("nossesearch", 5),
                ("nomse1", 3),
            ];
            match plain.iter().find(|(n, min)| abbrev(name, n, *min)) {
                Some((key, _)) if arg.is_none() => *key,
                _ => {
                    late(t);
                    continue;
                }
            }
        };
        // Shorter forms than `nocon` and `con` reach only some of the regressions, and other
        // single letters none.
        if ["noc", "noco", "c", "co", "b"].contains(&name) {
            let what = format!("prais with option {name} is not implemented");
            return Err(SessionError::not_implemented(what));
        }
        // These negations may be repeated, and some options stand beside what they negate.
        let free = "nobeta nohascons norobust nohc2 nohc3".split(' ');
        let negates = |a: &str, b: &str| a.strip_prefix("no") == Some(b);
        let mut opposites = seen.iter().filter(|b| negates(key, b) || negates(b, key));
        let beside = ["nobeta", "nohascons", "noconstant"];
        if opposites.any(|b| !beside.iter().any(|f| f == b || *f == key)) {
            late(t);
            continue;
        }
        // An empty `cluster()` before another one does not count.
        let empty = key == "cluster" && arg.is_some_and(|names| names.trim().is_empty());
        if empty && !seen.contains(&key) {
            continue;
        }
        // Of a repeated `level()` the first counts, and a second `noconstant` adds nothing.
        if seen.contains(&key) {
            match key {
                "level" => {}
                "noconstant" | "constant" | "beta" => continue,
                _ if free.clone().any(|f| f == key) => continue,
                "hascons" => {
                    let what = "prais with hascons twice is not implemented";
                    return Err(SessionError::not_implemented(what));
                }
                _ => {
                    late(t);
                    continue;
                }
            }
        }
        seen.push(key);
        match key {
            "corc" => o.corc = true,
            "twostep" => o.twostep = true,
            "noconstant" => o.noconstant = true,
            "constant" => constant = true,
            "hascons" => o.hascons = true,
            "savespace" => o.savespace = true,
            "nodw" => o.nodw = true,
            "nolog" => o.nolog = true,
            "robust" => robust = true,
            "noheader" => o.display.noheader = true,
            "notable" => o.display.notable = true,
            "eform" => o.display.eform = true,
            "hc2" | "hc3" => {
                if hc.is_some() {
                    return Err(invalid(t));
                }
                hc = Some(if key == "hc2" {
                    PraisVce::Hc2
                } else {
                    PraisVce::Hc3
                });
            }
            "ssesearch" => o.ssesearch = true,
            "mse1" => {}
            // Its variable is read like the one of `cluster()`, and then refused.
            "depname" => {
                if prais_cluster(session, arg.unwrap_or_default())? != PraisVce::Ols {
                    return Err(invalid(t));
                }
            }
            "level" => {
                levels.extend(arg);
                o.level = prais_level(session, &levels, true)?;
            }
            "iterate" => match parse_stata_real(arg.unwrap_or_default().trim().as_bytes()) {
                StataNum::Finite(count)
                    if count.fract() == 0.0
                        && (-2_147_483_648.0..=2_147_483_647.0).contains(&count) =>
                {
                    o.max_iterations = count as i64;
                }
                _ => late(t),
            },
            "tolerance" => {
                let text = arg.unwrap_or_default().trim();
                // A missing value, also one from an overflow, ends the iterations before the first.
                let digits = text.bytes().any(|b| b.is_ascii_digit());
                let missing = StataMissing::parse_tag(text).is_some()
                    || digits && text.parse::<f64>().is_ok_and(|v| v > 0.0);
                match parse_stata_real(text.as_bytes()) {
                    StataNum::Finite(value) => o.tolerance = value,
                    StataNum::Missing(_) if missing => o.tolerance = f64::INFINITY,
                    StataNum::Missing(_) => late(t),
                }
            }
            "rhotype" => {
                // Quotes keep the blanks between words, and `syntax` drops them.
                let typed = format!(", rhotype({})", arg.unwrap_or_default());
                let mut read = read_call(session, "[, rhotype(string)]", &typed)?;
                let name = read.remove("rhotype").unwrap_or_default();
                o.rhotype_name = name.trim().to_string();
            }
            "cluster" => cluster = Some(prais_cluster(session, arg.unwrap_or_default())?),
            "vce" if arg == Some("") => {}
            "vce" if arg.is_some_and(|a| a.trim().is_empty()) => return Err(invalid(t)),
            "vce" => vce_token = Some(t),
            _ => {}
        }
    }
    // The type of `vce()` is read after all of the options, and refused beside `hc2` and `hc3`.
    let cluster = cluster.filter(|c| *c != PraisVce::Ols);
    let mut vce = hc;
    if let Some(t) = vce_token {
        if vce.is_some() {
            return Err(invalid(t));
        }
        let words: Vec<&str> = t.arg.iter().flat_map(|a| a.split_whitespace()).collect();
        vce = match words.as_slice() {
            ["ols"] => Some(PraisVce::Ols),
            ["hc2"] => Some(PraisVce::Hc2),
            ["hc3"] => Some(PraisVce::Hc3),
            [kind] if abbrev(kind, "robust", 1) => Some(PraisVce::Robust),
            [kind, name] if abbrev(kind, "cluster", 2) => {
                let name = resolve_vce_cluster_var(session.dataset(), name)?;
                Some(PraisVce::Cluster(name))
            }
            [kind, _, ..] if abbrev(kind, "cluster", 2) && cluster.is_some() => {
                let what = "only one cluster variable is allowed";
                return Err(SessionError::runtime(100, what));
            }
            [kind, _, ..] if abbrev(kind, "cluster", 2) => {
                late(t);
                None
            }
            _ => return Err(invalid(t)),
        };
    }
    // `ssesearch` has no use for `rhotype()`, and posts whatever it says.
    if !o.ssesearch {
        let known = |(n, min, _): &&(&str, usize, _)| abbrev(&o.rhotype_name, n, *min);
        match PRAIS_RHO.iter().find(known) {
            Some((name, _, rhotype)) => (o.rhotype, o.rhotype_name) = (*rhotype, name.to_string()),
            None if o.rhotype_name.is_empty() => o.rhotype_name = "regress".to_string(),
            None => {
                let what = format!("option rhotype({}) invalid", o.rhotype_name);
                let error = SessionError::runtime(198, what);
                o.late_error.get_or_insert(error);
            }
        }
    }
    o.vce = match (vce, robust, cluster) {
        (Some(PraisVce::Cluster(a)), _, Some(b)) if PraisVce::Cluster(a.clone()) != b => {
            let what = "only one cluster variable is allowed";
            return Err(SessionError::runtime(100, what));
        }
        (Some(PraisVce::Ols | PraisVce::Hc2 | PraisVce::Hc3), true, _)
        | (Some(PraisVce::Ols | PraisVce::Robust | PraisVce::Hc2 | PraisVce::Hc3), _, Some(_)) => {
            let what = "only one of vce(), robust and cluster() is allowed";
            return Err(SessionError::runtime(198, what));
        }
        (Some(PraisVce::Cluster(c)), ..) => PraisVce::Cluster(c),
        (_, _, Some(c)) => c,
        (Some(v), ..) => v,
        (None, true, None) => PraisVce::Robust,
        (None, false, None) => PraisVce::Ols,
    };
    if o.ssesearch && o.twostep {
        let what = "ssesearch and twostep may not be combined";
        return Err(SessionError::runtime(198, what));
    }
    if seen.contains(&"mse1") && o.late_error.is_none() {
        let what = "prais with option mse1 is not implemented";
        return Err(SessionError::not_implemented(what));
    }
    if constant && o.noconstant {
        let what = "prais with both constant and noconstant is not implemented";
        return Err(SessionError::not_implemented(what));
    }
    if o.twostep {
        o.max_iterations = 1;
    }
    Ok(o)
}

/// A least-squares fit: coefficients (zero for a column that the earlier ones span), the
/// inverse cross products, the residuals and the number of columns kept.
pub(crate) struct PraisFit {
    pub(crate) b: Vec<f64>,
    pub(crate) inverse: Vec<f64>,
    pub(crate) residuals: Vec<f64>,
    pub(crate) kept: Vec<bool>,
}

/// Which of `k` transformed columns with the cross products `cross` a regression without a constant
/// keeps: Stata takes the one with the largest remaining sum of squares first, and omits those with
/// a share of at most 1e-9 left. Rounding decides between two columns that span each other, also in
/// Stata.
fn kept_by_size(cross: &[f64], k: usize) -> Vec<bool> {
    let inverse = sym_invsym_pivoted(cross, k).0;
    (0..k).map(|j| inverse[j * k + j] > 0.0).collect()
}

/// Regressors with so few numbers take less time in the plain way than any preparation.
const FEW_CELLS: usize = 1_000;

/// The sums of products of all pairs of `columns`, as a matrix.
fn cross_products(columns: &[impl AsRef<[f64]>]) -> Vec<f64> {
    let k = columns.len();
    let n = columns.first().map_or(0, |x| x.as_ref().len());
    let column = |j: usize| columns[j].as_ref().iter().copied();
    let sums = (k * n > FEW_CELLS)
        .then(|| PairSums::new(k, &vec![1.0; n], WeightOrder::Last, -0.0, column));
    let mut cross = vec![0.0; k * k];
    for a in 0..k {
        for c in 0..=a {
            let sum = match &sums {
                Some(sums) => sums.get(a, c),
                None => dot(columns[a].as_ref(), columns[c].as_ref()),
            };
            cross[a * k + c] = sum;
            cross[c * k + a] = sum;
        }
    }
    cross
}

/// Whether each of `columns` and `y` is clearly no sum of the others. Then no rounding makes
/// [`prais_ols`] leave out a column or leave no residuals.
pub(crate) fn are_independent(columns: &[Vec<f64>], y: &[f64]) -> bool {
    let all: Vec<&[f64]> = columns.iter().map(Vec::as_slice).chain([y]).collect();
    has_clear_shares(&cross_products(&all), all.len(), y.len())
}

/// Whether each of `k` vectors with `n` numbers and the products `cross` is clearly no sum of the
/// others.
///
/// If the vectors have length one, what the others leave of any of them is no less than the smallest
/// eigenvalue of their products, and that is no less than the reciprocal of the sum of the diagonal
/// of the inverse. Elimination gives the inverse as `X' D^{-1} X`. As every pivot in `D` is positive,
/// that diagonal is a sum of squares, in which nothing cancels. The errors of the products and of the
/// elimination, at most `n + k` roundings for each number, change an eigenvalue by no more than `k`
/// times that.
pub(crate) fn has_clear_shares(cross: &[f64], k: usize, n: usize) -> bool {
    // A column or the residuals count as nothing only at far smaller shares.
    const LEAST: f64 = 1e-7;
    let square = |j: usize| cross[j * k + j];
    let scale: Vec<f64> = (0..k).map(|j| square(j).sqrt().recip()).collect();
    // The products of the scaled vectors. Row by row, `X` takes the place of what is eliminated.
    let scaled = |at: usize| cross[at] * scale[at / k] * scale[at % k];
    let mut rows: Vec<f64> = (0..k * k).map(scaled).collect();
    let mut sum = 0.0;
    for j in 0..k {
        let (done, rest) = rows.split_at_mut((j + 1) * k);
        let row = &mut done[j * k..];
        let pivot = std::mem::replace(&mut row[j], 1.0);
        if pivot.is_nan() || pivot <= LEAST {
            return false;
        }
        sum += row[..=j].iter().map(|x| x * x).sum::<f64>() / pivot;
        for other in rest.chunks_exact_mut(k) {
            let factor = std::mem::take(&mut other[j]) / pivot;
            if factor != 0.0 {
                let cells = other.iter_mut().zip(&*row);
                cells.for_each(|(other, x)| *other -= factor * x);
            }
        }
    }
    let share = sum.recip();
    let error = k as f64 * (n + k) as f64 * f64::EPSILON * (1.0 + sum);
    share > LEAST.max(error) && (0..k).all(|j| square(j) * share > 10.0 * UR_COLLINEAR[1])
}

/// [`has_clear_shares`] of `y` and the `kept` columns, which have the products `cross` with each other
/// and `xy` with `y`.
fn fits_clearly(cross: &[f64], xy: &[f64], y: &[f64], kept: &[bool]) -> bool {
    let k = xy.len();
    // `k` stands for `y`.
    let used: Vec<usize> = (0..k).filter(|&j| kept[j]).chain([k]).collect();
    let cell = |a: usize, b: usize| match (a == k, b == k) {
        (true, true) => dot(y, y),
        (true, false) => xy[b],
        (false, true) => xy[a],
        (false, false) => cross[a * k + b],
    };
    let pairs = used.iter().flat_map(|&a| used.iter().map(move |&b| (a, b)));
    let cross: Vec<f64> = pairs.map(|(a, b)| cell(a, b)).collect();
    has_clear_shares(&cross, used.len(), y.len())
}

/// The coefficients of the `kept` columns with the cross products `cross`, and `b'X'y`, with the
/// arithmetic of Stata's `regress` (black-box Stata 19.5, every bit): the Cholesky factor of the
/// correlations, of which each entry is rounded once. `prais` needs the same bits, because
/// rounding alone decides whether `tolerance(0)` converges and whether `e(r2)` of a model with only
/// a constant is zero or missing. `None` if the columns hardly differ, so that nothing is certain.
fn regress_coefficients(cross: &[f64], xy: &[f64], kept: &[bool]) -> Option<(Vec<f64>, f64)> {
    const SPANNED: f64 = 1e-10;
    let k = xy.len();
    let used: Vec<usize> = (0..k).filter(|&j| kept[j]).collect();
    let scale: Vec<f64> = used.iter().map(|&j| cross[j * k + j].sqrt()).collect();
    if scale.iter().any(|s| *s == 0.0 || !s.is_finite()) {
        return None;
    }
    // The last row is the forward solution.
    let mut l: Vec<Vec<f64>> = Vec::with_capacity(used.len() + 1);
    for i in 0..=used.len() {
        let mut row: Vec<f64> = Vec::with_capacity(used.len());
        for j in 0..used.len().min(i + 1) {
            let whole = match used.get(i) {
                Some(a) => cross[a * k + used[j]] / (scale[i] * scale[j]),
                None => xy[used[j]] / scale[j],
            };
            let other = if i == j { &row } else { &l[j] };
            let known = row.iter().zip(other).map(|(a, b)| -(a * b)).take(j);
            let rest = compensated_sum(std::iter::once(whole).chain(known));
            if i == j && (rest <= SPANNED || rest.is_nan()) {
                return None;
            }
            row.push(if i == j { rest.sqrt() } else { rest / l[j][j] });
        }
        l.push(row);
    }
    let mut z = l.pop()?;
    for j in (0..z.len()).rev() {
        let known = (j + 1..z.len()).map(|i| -(l[i][j] * z[i]));
        z[j] = compensated_sum(std::iter::once(z[j]).chain(known)) / l[j][j];
    }
    let mut b = vec![0.0; k];
    for ((&j, z), s) in used.iter().zip(z).zip(scale) {
        b[j] = z / s;
    }
    let explained = compensated_sum(b.iter().zip(xy).map(|(b, xy)| b * xy));
    (b.iter().all(|b| b.is_finite()) && explained.is_finite()).then_some((b, explained))
}

/// [`regress_coefficients`] beside the column of ones `constant`: the cross products are those of
/// the deviations from the exact means.
fn regress_with_constant(
    columns: &[Vec<f64>],
    y: &[f64],
    kept: &[bool],
    constant: usize,
) -> Option<Vec<f64>> {
    let mean = |v: &[f64]| compensated_sum(v.iter().copied()) / v.len() as f64;
    let deviations = |v: &[f64], mean: f64| v.iter().map(|v| v - mean).collect::<Vec<f64>>();
    let mut kept = kept.to_vec();
    kept[constant] = false;
    let means: Vec<f64> = columns.iter().map(|v| mean(v)).collect();
    let around: Vec<Vec<f64>> = columns
        .iter()
        .zip(&means)
        .map(|(v, mean)| deviations(v, *mean))
        .collect();
    let y_mean = mean(y);
    let y = deviations(y, y_mean);
    let xy: Vec<f64> = around.iter().map(|v| dot(v, &y)).collect();
    let (mut b, _) = regress_coefficients(&cross_products(&around), &xy, &kept)?;
    b[constant] = y_mean - compensated_sum(b.iter().zip(&means).map(|(b, mean)| b * mean));
    Some(b)
}

/// Least squares by Gram-Schmidt with a second pass, in the order of the columns, on those that
/// `keep` names, or else on those that the earlier ones do not span.
pub(crate) fn prais_ols(columns: &[Vec<f64>], y: &[f64], keep: Option<&[bool]>) -> PraisFit {
    let k = columns.len();
    let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let basis = basis_of(&columns, keep);
    let mut fit = PraisFit {
        b: vec![0.0; k],
        inverse: vec![0.0; k * k],
        residuals: y.to_vec(),
        kept: vec![false; k],
    };
    sweep(&mut fit.residuals, basis.iter().chain(&basis), &mut fit.b);
    for direction in &basis {
        fit.kept[direction.column] = true;
        // The columns behind its own have the weight zero.
        let weights = match direction.weights.iter().all(|w| w.is_finite()) {
            true => &direction.weights[..=direction.column],
            false => &direction.weights[..],
        };
        for (a, line) in weights.iter().zip(fit.inverse.chunks_exact_mut(k)) {
            let cells = line.iter_mut().zip(weights);
            cells.for_each(|(cell, c)| *cell += a * c);
        }
    }
    fit
}

/// The sum of squares of `v`, around the mean if `centered`.
fn sum_of_squares(v: &[f64], centered: bool) -> f64 {
    let first = v.first().copied().unwrap_or(0.0);
    let mean = if centered && !v.is_empty() {
        first + v.iter().map(|x| x - first).sum::<f64>() / v.len() as f64
    } else {
        0.0
    };
    v.iter().map(|x| (x - mean).powi(2)).sum()
}

/// The Durbin-Watson statistic of the residuals `u`, over the observations that follow another.
/// Like those of [`prais_rho`], its sums are exact (black-box Stata 19.5, every bit).
fn durbin_watson(u: &[f64], follows: &[bool]) -> f64 {
    let steps = (1..u.len()).filter(|&i| follows[i]);
    compensated_sum(steps.map(|i| (u[i] - u[i - 1]).powi(2))) / exact_square(u)
}

fn exact_square(u: &[f64]) -> f64 {
    compensated_sum(u.iter().map(|u| u * u))
}

/// The autocorrelation of the residuals `u` by `rhotype()`, or `None` for a regression without
/// observations. `k` counts the listed columns, the constant and one more.
fn prais_rho(kind: PraisRho, u: &[f64], follows: &[bool], k: usize) -> Option<f64> {
    let steps: Vec<usize> = (1..u.len()).filter(|&i| follows[i]).collect();
    let sum = |f: &dyn Fn(usize) -> f64| compensated_sum(steps.iter().map(|&i| f(i)));
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let (n, k) = (u.len() as f64, k as f64);
    let cross = sum(&|i| u[i] * u[i - 1]);
    if steps.is_empty() && !matches!(kind, PraisRho::Tscorr | PraisRho::Dw) {
        return None;
    }
    let dw = 1.0 - 0.5 * durbin_watson(u, follows);
    Some(match kind {
        PraisRho::Regress => ratio(cross, sum(&|i| u[i - 1].powi(2))),
        PraisRho::Freg => ratio(cross, sum(&|i| u[i].powi(2))),
        PraisRho::Tscorr => ratio(cross, exact_square(u)),
        PraisRho::Dw => dw,
        PraisRho::Theil => ratio(cross, exact_square(u)) * (n - k) / steps.len() as f64,
        PraisRho::Nagar => (dw * n * n + k * k) / (n * n - k * k),
    })
}

/// The search of `prais, ssesearch` for the `rho` with the least sum of squared residuals: the best
/// value so far between two others, each with its sum of squares.
///
/// Black-box verified against StataNow/SE 19.5 through `iterate()` on 700 synthetic series. Near the
/// least sum its rounding decides about the next step, so the formulas are those that give Stata's
/// values in every bit.
struct SseSearch {
    a: (f64, f64),
    best: (f64, f64),
    c: (f64, f64),
    /// How many improvements in a row went the same way, and whether that is the way to `c`.
    run: (u32, bool),
    /// After a step without a new value, the search goes towards `c` until it finds a better one.
    towards_c: bool,
}

impl SseSearch {
    /// The share of a golden section, with the digits that Stata has.
    const GOLDEN: f64 = 0.38197;

    /// The first step: growing strides downhill from -1 and -0.8, until the sum rises.
    fn start<E>(sse: &mut impl FnMut(f64) -> Result<f64, E>) -> Result<Self, E> {
        const GROWTH: f64 = (1.0 - SseSearch::GOLDEN) / SseSearch::GOLDEN;
        let mut a = (-1.0, sse(-1.0)?);
        let mut best = (-0.8, sse(-0.8)?);
        let mut stride = GROWTH * 0.2;
        if best.1 >= a.1 {
            (a, best, stride) = (best, a, -0.2);
        }
        let mut next = best.0 + stride;
        let mut c = (next, sse(next)?);
        while c.1 < best.1 {
            stride *= GROWTH;
            next = c.0 + stride;
            (a, best, c) = (best, c, (next, sse(next)?));
        }
        Ok(Self {
            a,
            best,
            c,
            run: (0, false),
            towards_c: false,
        })
    }

    fn width(&self) -> f64 {
        (self.c.0 - self.a.0).abs()
    }

    /// Take `new` for the best value.
    fn improve(&mut self, new: (f64, f64)) {
        let to_c = (new.0 - self.best.0) * (self.c.0 - self.best.0) > 0.0;
        if to_c {
            self.a = self.best;
        } else {
            self.c = self.best;
        }
        self.best = new;
        self.run = match self.run {
            _ if self.towards_c => (0, false),
            (count, way) if count > 0 && way == to_c => (count + 1, way),
            _ => (1, to_c),
        };
        self.towards_c = false;
    }

    /// One more step: the vertex of the parabola through the three values, or, if that is no better
    /// or three improvements went the same way, a golden section.
    fn step<E>(&mut self, sse: &mut impl FnMut(f64) -> Result<f64, E>) -> Result<(), E> {
        let ((a, sum_a), (b, sum_b), (c, sum_c)) = (self.a, self.best, self.c);
        if !self.towards_c {
            // The end that is more than five times as far away as the other one moves to the same
            // distance, if the sum is higher there.
            let (to_a, to_c) = ((b - a).abs(), (c - b).abs());
            let mut moved = false;
            if to_a.min(to_c) < 0.2 * to_a.max(to_c) {
                let (near, far) = match to_a > to_c {
                    true => (c, &mut self.a),
                    false => (a, &mut self.c),
                };
                let mirrored = 2.0 * b - near;
                let sum = sse(mirrored)?;
                if sum > sum_b {
                    *far = (mirrored, sum);
                    moved = true;
                }
            }
            let (rise_a, rise_c) = (sum_b - sum_a, sum_b - sum_c);
            let above = (b - a).powi(2) * rise_c - (b - c).powi(2) * rise_a;
            let below = (b - a) * rise_c - (b - c) * rise_a;
            let vertex = b - 0.5 * (above / below);
            if self.run.0 < 3 && (moved || vertex == b) {
                sse(b)?;
                self.a = self.best;
                self.towards_c = true;
                return Ok(());
            }
            if self.run.0 < 3 && (vertex - a) * (vertex - c) < 0.0 {
                let sum = sse(vertex)?;
                if sum <= sum_b {
                    self.improve((vertex, sum));
                    return Ok(());
                }
            }
        }
        let (to_a, to_c) = (self.a.0 - b, self.c.0 - b);
        // Rounding leaves two ends at the same distance not quite there.
        let to_longer_a = !self.towards_c && to_a.abs() > to_c.abs() * (1.0 + 1e-9);
        let golden = b + Self::GOLDEN * if to_longer_a { to_a } else { to_c };
        let new = (golden, sse(golden)?);
        // Unlike a vertex, it has to be better, and after three improvements the count starts anew.
        if new.1 < sum_b {
            let forced = self.run.0 >= 3;
            self.improve(new);
            if forced {
                self.run = (0, false);
            }
        } else {
            self.run = (0, false);
            *(if to_longer_a {
                &mut self.a
            } else {
                &mut self.c
            }) = new;
        }
        Ok(())
    }
}

/// The data of `prais` transformed with `rho`.
struct PraisData {
    used: Vec<usize>,
    x: Vec<Vec<f64>>,
    ystar: Vec<f64>,
}

impl PraisData {
    fn xy(&self) -> Vec<f64> {
        self.x.iter().map(|x| dot(x, &self.ystar)).collect()
    }
}

/// The sums of squares of a regression of `prais`: residual, total and model.
struct PraisSums {
    rss: f64,
    total: f64,
    mss: f64,
}

impl PraisSums {
    /// Those of `regress, noconstant`, with `centered` those of `regress, noconstant tsscons`
    /// (black-box Stata 19.5, every bit). `None` if rounding leaves no residuals.
    fn of_regress(data: &PraisData, b: &[f64], explained: f64, centered: bool) -> Option<Self> {
        let y = &data.ystar;
        let whole = dot(y, y);
        let sums = if centered {
            let sum = y.iter().sum::<f64>();
            let mean = sum * sum / y.len() as f64;
            Self {
                rss: whole - explained,
                total: whole - mean,
                mss: explained - mean,
            }
        } else {
            let x: Vec<&[f64]> = data.x.iter().map(Vec::as_slice).collect();
            let rss = compensated_sum(residuals(&x, b, y).0.iter().map(|r| r.powi(2)));
            Self {
                rss,
                total: whole,
                mss: whole - rss,
            }
        };
        (sums.rss > 0.0 && sums.total > 0.0).then_some(sums)
    }
}

/// One regression of `prais`.
struct PraisRun {
    data: PraisData,
    kept: Vec<bool>,
    /// `None` as long as nothing depends on it.
    fit: Option<PraisFit>,
    /// The coefficients if they are not those of `fit`.
    exact: Option<Vec<f64>>,
    sums: PraisSums,
}

/// The covariance matrix of `fit` on the transformed columns `x`, and the number of clusters.
pub(crate) fn prais_variance(
    vce: &PraisVce,
    x: &[Vec<f64>],
    fit: &PraisFit,
    s2: f64,
    clusters: Option<&[usize]>,
) -> Vec<f64> {
    let k = x.len();
    if *vce == PraisVce::Ols || k == 0 {
        return fit.inverse.iter().map(|v| v * s2).collect();
    }
    let n = fit.residuals.len();
    let rank = fit.kept.iter().filter(|k| **k).count();
    let groups = clusters.map_or(n, |c| c.iter().max().map_or(0, |m| m + 1));
    let mut scores = vec![0.0; groups * k];
    // The inverse, which is symmetric, times the row of `x` with these cells.
    let multiply = |cells: &[(usize, f64)], z: &mut [f64]| {
        z.fill(-0.0);
        for &(c, x) in cells {
            let line = z.iter_mut().zip(&fit.inverse[c * k..]);
            line.for_each(|(z, inverse)| *z += inverse * x);
        }
    };
    let is_finite = fit.inverse.iter().all(|v| v.is_finite());
    let (mut cells, mut z) = (Vec::with_capacity(k), vec![0.0; k]);
    for i in 0..n {
        let row = || x.iter().map(|x| x[i]).enumerate();
        cells.clear();
        // Next to finite numbers a zero, as most dummies are, adds nothing.
        cells.extend(row().filter(|(_, x)| *x != 0.0));
        multiply(&cells, &mut z);
        if !is_finite || !z.iter().all(|z| z.is_finite()) {
            cells.clear();
            cells.extend(row());
            multiply(&cells, &mut z);
        }
        let free = 1.0 - cells.iter().map(|&(c, x)| z[c] * x).sum::<f64>();
        let u = match vce {
            PraisVce::Hc2 | PraisVce::Hc3 if free <= 1e-12 => 0.0,
            PraisVce::Hc2 => fit.residuals[i] / free.sqrt(),
            PraisVce::Hc3 => fit.residuals[i] / free,
            _ => fit.residuals[i],
        };
        let g = clusters.map_or(i, |c| c[i]);
        for a in 0..k {
            scores[g * k + a] += u * z[a];
        }
    }
    let (nf, freedom, g) = (n as f64, (n - rank) as f64, groups as f64);
    let factor = match vce {
        PraisVce::Hc2 | PraisVce::Hc3 => 1.0,
        PraisVce::Cluster(_) => g / (g - 1.0) * (nf - 1.0) / freedom,
        _ => nf / freedom,
    };
    if !factor.is_finite() {
        return vec![0.0; k * k];
    }
    // The factor goes to the column `a` of the cell `(a, c)`, that of the pair with the larger number.
    // So the columns in the opposite order give the cells above the diagonal.
    let sums = |column: &dyn Fn(usize) -> usize| {
        let of_column = |j: usize| scores.iter().skip(column(j)).step_by(k).copied();
        let weights = vec![factor; groups];
        PairSums::new(k, &weights, WeightOrder::First, 0.0, of_column)
    };
    let (below, above) = (sums(&|j| j), sums(&|j| k - 1 - j));
    let cell = |at: usize| match (at / k, at % k) {
        (a, c) if c <= a => below.get(a, c),
        (a, c) => above.get(k - 1 - a, k - 1 - c),
    };
    (0..k * k).map(cell).collect()
}

/// Execute `prais depvar [indepvars] [if] [in] [, options]` and its replay.
///
/// Black-box verified against StataNow/SE 19.5: `prais` starts from least squares, takes the
/// autocorrelation from the residuals of the untransformed data by `rhotype()`, regresses
/// `y_t - rho y_{t-1}` on the regressors treated alike, and repeats this until two successive
/// values of `rho` are within `tolerance()` (`twostep`: once). The first observation after a gap or
/// a change of the panel is scaled by `sqrt(1 - rho^2)`; `corc` drops it, and so does Prais-Winsten
/// if `|rho| > 1`. Reaching `iterate()` posts the results and ends in `r(430)`. All statistics are
/// those of the last regression, whose sums of squares are centered unless `noconstant`.
/// `ssesearch` looks for the least sum of squares ([`SseSearch`]): `e(rho)` is the best value, but
/// all else is still of the last one tried.
pub fn exec_prais(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, options) = split_options_relocated(rest)?;
    if main.trim().is_empty() {
        return replay_prais(session, &options);
    }
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            exec_prais_inner(session, rest, &main, &options)
        })
    })
}

fn replay_prais(session: &mut StataSession, options: &str) -> Result<(), SessionError> {
    if session.e_returns().get_macro("cmd") != Some("prais") {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let tokens = split_option_tokens(options);
    let (mut levels, mut table, mut seen) = (Vec::new(), Vec::new(), Vec::new());
    let mut unknown = None;
    for t in &tokens {
        let (name, arg) = (t.name.as_str(), t.arg.as_deref());
        if prais_table_option(t, true, &mut table)? {
            continue;
        }
        if let Some(arg) = arg.filter(|_| is_level_option(name)) {
            levels.push(arg);
            prais_level(session, &levels, false)?;
            continue;
        }
        let known = ["corc", "nocorc", "nodw", "dw"].contains(&name) && arg.is_none();
        let opposite = |other: &&str| {
            name.strip_prefix("no") == Some(*other) || other.strip_prefix("no") == Some(name)
        };
        if !known || seen.contains(&name) || seen.iter().any(opposite) {
            unknown.get_or_insert_with(|| format!("option {} not allowed", t.raw));
        }
        seen.push(name);
    }
    if let Some(what) = unknown {
        return Err(SessionError::runtime(198, what));
    }
    let level = prais_level(session, &levels, false)?;
    show_prais(session, level, DisplayOptions::default())?;
    prais_converged(session)
}

/// The error of results that did not converge, which a fit and each replay end in.
fn prais_converged(session: &mut StataSession) -> Result<(), SessionError> {
    if session.e_returns().get_macro("converge") != Some("false") {
        return Ok(());
    }
    session.write_output_line("convergence not achieved");
    Err(SessionError::runtime(430, "convergence not achieved"))
}

/// Display the active `prais` results, which also leaves the table in `r()`.
fn show_prais(
    session: &mut StataSession,
    level: f64,
    display: DisplayOptions,
) -> Result<(), SessionError> {
    let Some(est) = session.active_estimation().cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    est.replay_display_as(session, "regress", level, display)?;
    if display.eform || display.notable {
        // `r(table)` always holds the coefficients themselves, also without a table.
        let shown = session.output_enabled();
        session.set_output_enabled(false);
        let posted = est.replay_display_as(session, "regress", level, DisplayOptions::default());
        session.set_output_enabled(shown);
        posted?;
        if shown {
            let titles = 1 + usize::from(session.e_returns().get_macro("vcetype").is_some());
            let r = session.r_returns_mut();
            for (name, value) in [("cnotes", 0), ("legend", 0)] {
                r.set_scalar(
                    format!("PT_has_{name}"),
                    StataScalar::from_f64(f64::from(value)),
                );
            }
            r.set_scalar("PT_k_ctitles", StataScalar::from_f64(titles as f64));
        }
    }
    if est.b.is_empty() {
        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("level", StataScalar::from_f64(level));
        r.set_scalar("k_eform", StataScalar::from_f64(0.0));
    }
    if display.notable {
        return Ok(());
    }
    let value = |name: &str| match session.e_returns().get_scalar(name) {
        Some(StataScalar::Float(v)) => Some(*v),
        _ => None,
    };
    let mut lines = Vec::new();
    if let Some(rho) = value("rho") {
        lines.push(format!("{:>13} |  {rho:>10.7}", "rho"));
        lines.push("-".repeat(78));
    }
    for (name, which) in [("dw_0", "(original)   "), ("dw", "(transformed)")] {
        if let Some(dw) = value(name) {
            lines.push(format!("Durbin\u{2013}Watson statistic {which} = {dw:.6}"));
        }
    }
    for line in lines {
        session.write_output_line(&line);
    }
    Ok(())
}

/// The values of one factor of a design column at the observations of the sample.
fn component_values(
    session: &StataSession,
    factor: &FittedComponent,
    sample: &SampleIndexMap,
) -> Result<Vec<f64>, SessionError> {
    match factor {
        FittedComponent::Constant => Ok(vec![1.0; sample.n_kept()]),
        FittedComponent::Continuous { var, .. } => kept_values(session, var, sample),
        FittedComponent::FactorLevel { var, level, .. } => {
            let is_level = |v: f64| f64::from(u8::from(v == *level as f64));
            let values = kept_values(session, var, sample)?;
            Ok(values.into_iter().map(is_level).collect())
        }
    }
}

#[allow(clippy::too_many_lines)]
fn exec_prais_inner(
    session: &mut StataSession,
    rest: &str,
    main: &str,
    options: &str,
) -> Result<(), SessionError> {
    // Stata reads the variables first, then the options, `tsset`, the weights and the sample.
    let (body, weight) = extract_weight_clause_with_default(main, WeightKind::Analytic)?;
    let (names, if_expr, in_range) = extract_if_in(&body)?;
    let parsed = parse_and_validate_varlist_ltr(session, &names, false)?;
    extract_depvar_from_term(&parsed.dep_term, false, false)?;
    validate_syntax_if_in_weight(session, if_expr.as_deref(), in_range.as_ref(), None)?;
    let o = parse_prais_options(session, options)?;
    // `savespace` keeps only the variables of the model, and their names must be plain.
    let plain = |t: &InteractionTerm| matches!(t.atoms.as_slice(), [FactorAtom::Continuous { omitted, .. }] if !omitted);
    if o.savespace && !parsed.rhs.terms.iter().all(plain) {
        let what = "factor-variable operators not allowed with savespace";
        return Err(SessionError::runtime(198, what));
    }
    let Some(time) = session.dataset().ts_var().map(str::to_string) else {
        let what = "time variable not set, use tsset varname ...";
        return Err(SessionError::runtime(111, what));
    };
    if weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let cluster = match &o.vce {
        PraisVce::Cluster(name) => Some(name),
        _ => None,
    };
    let has_constant = !(o.noconstant || o.hascons);
    let mut md = build_model_data(
        session,
        &body,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: has_constant,
            extra_numeric: std::slice::from_ref(&time),
            extra_any: &[],
            allowed_weights: &[],
            deferred_weights: &[],
            has_depvar: true,
        },
    )
    .map_err(|e| match e.rc() {
        // A string variable has no numbers, so that it only leaves no observations.
        109 => SessionError::runtime(2000, "no observations"),
        _ => e,
    })?;
    let n = md.sample.n_kept();
    // Observations without a cluster stay out of the regressions, but the next ones still take
    // their lags from them.
    let inside: Vec<usize> = match cluster {
        Some(name) => {
            let var = session.dataset().variable(name).expect("resolved above");
            let missing = |&i: &usize| cell_is_missing(var, md.sample.kept_rows()[i]);
            (0..n).filter(|i| !missing(i)).collect()
        }
        None => (0..n).collect(),
    };
    let no_observations = || SessionError::runtime(2000, "no observations");
    let enough = |n: usize| match n {
        0 => Err(no_observations()),
        1 => Err(SessionError::runtime(2001, "insufficient observations")),
        _ => Ok(()),
    };
    enough(inside.len())?;
    let rows: Vec<usize> = (0..n).collect();
    let k_total = md.expanded.spec.n_cols();
    // `regress` omits a regressor that hardly varies in absolute terms, whatever the others are.
    for c in md.expanded.spec.active_col_indices() {
        let column = &md.expanded.full_columns[c].as_slice()[..n];
        let is_constant = has_constant && c + 1 == k_total;
        if !is_constant && sum_of_squares(column, has_constant) <= UR_COLLINEAR[1] {
            md.expanded.spec.mark_collinear_omitted(c);
        }
    }
    let cols = screen_collinear(&mut md.expanded, &rows, &md.w, false);
    let k = cols.len();
    let raw: Vec<Vec<f64>> = cols
        .iter()
        .map(|&c| md.expanded.full_columns[c].as_slice()[..n].to_vec())
        .collect();
    let y = &md.y;
    let overflow = has_constant && !sum_of_squares(y, true).is_finite();

    // An outcome that the regressors span, or a constant one beside a constant, cannot be fitted.
    // For few numbers the regressions below cost less than the proof that they are not needed.
    let is_large = k * n > FEW_CELLS;
    let independent = is_large && are_independent(&raw, y);
    let mut whole = None;
    if md.expanded.spec.stripes().iter().any(|(_, s)| s != "_cons") {
        let total = sum_of_squares(y, has_constant);
        let least = (1e-9 * dot(y, y)).max(UR_COLLINEAR[1]);
        let (rank, is_spanned) = if independent {
            (k, false)
        } else {
            let fit = whole.insert(prais_ols(&raw, y, None));
            let rss = dot(&fit.residuals, &fit.residuals);
            let rank = fit.kept.iter().filter(|k| **k).count();
            (rank, rss <= 1e-9 * total)
        };
        if n <= rank || !overflow && (is_spanned || total <= least) {
            return Err(SessionError::runtime(459, "perfect fit"));
        }
    }
    if o.savespace {
        if k < k_total {
            let what = "savespace: collinear variables not allowed";
            return Err(SessionError::runtime(101, what));
        }
        let panel = session.dataset().ts_panel();
        // A lag keeps its variable.
        let mut kept = parsed.all_vars.iter().filter_map(|v| v.rsplit('.').next());
        if cluster.is_some_and(|c| *c != time && Some(&**c) != panel && !kept.any(|v| v == c)) {
            return Err(SessionError::runtime(198, "cluster variable not found"));
        }
    }

    // The regression without autocorrelation, always with a constant for `hascons`.
    let select = |v: &[f64]| -> Vec<f64> { inside.iter().map(|&i| v[i]).collect() };
    let mut start_columns = raw.clone();
    if o.hascons && !o.noconstant {
        start_columns.insert(0, vec![1.0; n]);
    }
    let start_inside: Vec<Vec<f64>> = start_columns.iter().map(|v| select(v)).collect();
    let start_y = select(y);
    // Mostly it is the regression from above.
    let is_whole = inside.len() == n && start_columns.len() == k;
    let independent = match is_whole {
        true => independent,
        false => is_large && are_independent(&start_inside, &start_y),
    };
    let start = (!independent).then(|| {
        let whole = whole.filter(|_| is_whole);
        whole.unwrap_or_else(|| prais_ols(&start_inside, &start_y, None))
    });
    let start_kept = match &start {
        Some(start) => start.kept.clone(),
        None => vec![true; start_columns.len()],
    };
    if let Some(error) = o.late_error {
        return Err(error);
    }
    // One that is constant in the regressions only still has residuals, and lags, elsewhere.
    if sum_of_squares(y, !o.noconstant) == 0.0 {
        return Err(no_observations());
    }
    // The constant is the last column, or the first one that `hascons` adds.
    let constant = (0..start_columns.len()).find(|&j| match o.hascons {
        true => j == 0,
        false => !o.noconstant && cols[j] + 1 == k_total,
    });
    let exact = match constant {
        Some(at) => regress_with_constant(&start_inside, &start_y, &start_kept, at),
        None => {
            let xy: Vec<f64> = start_inside.iter().map(|x| dot(x, &start_y)).collect();
            regress_coefficients(&cross_products(&start_inside), &xy, &start_kept).map(|f| f.0)
        }
    };
    let start_b = exact.or(start.map(|start| start.b));
    let start_b = start_b.unwrap_or_else(|| prais_ols(&start_inside, &start_y, None).b);
    // The fitted values add up the constant last.
    let errors = |columns: &[Vec<f64>], b: &[f64]| -> Vec<f64> {
        let first = columns.len() - raw.len();
        let order = (first..columns.len()).chain(0..first);
        let (x, b): (Vec<&[f64]>, Vec<f64>) = order.map(|j| (&columns[j][..], b[j])).unzip();
        residuals(&x, &b, y).0
    };
    let data = session.dataset();
    crate::dataset::ts_ops::resolve_layout(data)?;
    if overflow {
        return Err(no_observations());
    }
    let times = kept_values(session, &time, &md.sample)?;
    let delta = ts_delta(data);
    // The observations without a panel are a panel, too, one for each missing value.
    let panel = data.ts_panel().and_then(|name| data.variable(name));
    let same_panel = |a: usize, b: usize| panel.is_none_or(|p| p.data().cmp_rows(a, b).is_eq());
    let kept = md.sample.kept_rows();
    let follows: Vec<bool> = (0..n)
        .map(|i| i > 0 && same_panel(kept[i - 1], kept[i]) && times[i] - times[i - 1] == delta)
        .collect();
    let steps = follows.iter().filter(|f| **f).count();
    let mut u = errors(&start_columns, &start_b);
    let dw_0 = durbin_watson(&u, &follows);
    let (mut rho, mut change, mut iterations) = (0.0_f64, 2.0_f64, 0_i64);
    // `v_t - rho v_{t-1}`, and `sqrt(1 - rho^2) v_t` where there is no observation before.
    let quasi_difference = |v: &[f64], rho: f64, used: &[usize]| -> Vec<f64> {
        let first = (1.0 - rho * rho).sqrt();
        let value = |&i: &usize| match follows[i] {
            true => v[i] - rho * v[i - 1],
            false => first * v[i],
        };
        used.iter().map(value).collect()
    };
    let transform = |rho: f64| -> Result<PraisData, SessionError> {
        let used: Vec<usize> = inside
            .iter()
            .copied()
            .filter(|&i| follows[i] || !o.corc && rho.abs() <= 1.0)
            .collect();
        enough(used.len())?;
        let differenced = |v: &Vec<f64>| quasi_difference(v, rho, &used);
        let x: Vec<Vec<f64>> = raw.iter().map(differenced).collect();
        let ystar = quasi_difference(y, rho, &used);
        Ok(PraisData { used, x, ystar })
    };
    let regress = |rho: f64| -> Result<PraisRun, SessionError> {
        let data = transform(rho)?;
        let cross = cross_products(&data.x);
        let kept = kept_by_size(&cross, data.x.len());
        let xy = data.xy();
        let total = sum_of_squares(&data.ystar, !o.noconstant);
        let exact = |kept: &[bool]| {
            let (b, explained) = regress_coefficients(&cross, &xy, kept)?;
            let sums = PraisSums::of_regress(&data, &b, explained, !o.noconstant)?;
            Some((b, sums))
        };
        if is_large
            && fits_clearly(&cross, &xy, &data.ystar, &kept)
            && let Some((b, sums)) = exact(&kept)
        {
            return Ok(PraisRun {
                data,
                kept,
                fit: None,
                exact: Some(b),
                sums,
            });
        }
        let fit = prais_ols(&data.x, &data.ystar, Some(&kept));
        let rss = dot(&fit.residuals, &fit.residuals);
        let rank = fit.kept.iter().filter(|k| **k).count();
        let (exact, sums) = if data.used.len() <= rank || rss <= 1e-15 * total {
            let (rss, mss) = (0.0, total);
            (None, PraisSums { rss, total, mss })
        } else if let Some((b, sums)) = exact(&fit.kept) {
            (Some(b), sums)
        } else {
            let mss = total - rss;
            (None, PraisSums { rss, total, mss })
        };
        Ok(PraisRun {
            data,
            kept,
            fit: Some(fit),
            exact,
            sums,
        })
    };
    // Only the coefficients, for the next `rho`.
    let coefficients = |rho: f64| -> Result<Vec<f64>, SessionError> {
        let data = transform(rho)?;
        let cross = cross_products(&data.x);
        let kept = kept_by_size(&cross, data.x.len());
        let exact = regress_coefficients(&cross, &data.xy(), &kept).map(|f| f.0);
        Ok(exact.unwrap_or_else(|| prais_ols(&data.x, &data.ystar, Some(&kept)).b))
    };
    let mut last = None;
    let listed = 1 + k_total;
    let mut log = Vec::new();
    if o.ssesearch {
        let mut sse = |rho: f64| regress(rho).map(|run| last.insert(run).sums.rss);
        let mut search = SseSearch::start(&mut sse)?;
        loop {
            iterations += 1;
            rho = search.best.0;
            let criterion = format_display(StataNum::Finite(-search.best.1), "%10.0g");
            let criterion = criterion.unwrap_or_default();
            let step = format!("Iteration {iterations}:");
            log.push(format!(
                "{step:<13} rho = {rho:>7.4}, criterion = {criterion:>10}"
            ));
            if search.width() <= 2.0 * o.tolerance || iterations >= o.max_iterations {
                break;
            }
            search.step(&mut sse)?;
        }
    } else {
        log.push(format!("Iteration 0:  rho = {rho:.4}"));
    }
    while !o.ssesearch && change > o.tolerance && iterations < o.max_iterations {
        iterations += 1;
        // Without a value of `rho` no transformed observation is left.
        let next = prais_rho(o.rhotype, &u, &follows, listed)
            .filter(|rho| rho.is_finite())
            .ok_or_else(no_observations)?;
        change = (next - rho).abs();
        rho = next;
        log.push(format!("Iteration {iterations}:  rho = {rho:.4}"));
        u = errors(&raw, &coefficients(rho)?);
    }
    if !o.ssesearch && iterations > 0 {
        last = Some(regress(rho)?);
    }
    // `tolerance(2)` or `iterate(0)` leave nothing to report.
    let Some(run) = last else {
        return Err(SessionError::runtime(111, "rho not found"));
    };
    let PraisRun {
        data: PraisData { used, x, ystar },
        kept,
        fit,
        exact,
        sums: PraisSums { rss, total, mss },
    } = run;
    let mut fit = fit.unwrap_or_else(|| prais_ols(&x, &ystar, Some(&kept)));
    if let Some(b) = exact {
        fit.b = b;
    }
    let converged = o.twostep || iterations != o.max_iterations;

    let rank = fit.kept.iter().filter(|k| **k).count();
    let nf = used.len() as f64;
    let freedom = nf - rank as f64;
    // The residuals for `e(dw)` take `e(rho)`, which leaves out the first observation if it is
    // above one. An interaction is its first factor, quasi-differenced, times the plain values of
    // the others.
    let shown: Vec<usize> = used
        .iter()
        .copied()
        .filter(|&i| follows[i] || rho.abs() <= 1.0)
        .collect();
    let mut fitted = vec![0.0; shown.len()];
    for (j, &c) in cols.iter().enumerate().filter(|(j, _)| fit.kept[*j]) {
        let factors = &md.expanded.spec.columns[c].components;
        let mut column = match factors.as_slice() {
            [first, _, ..] => {
                let first = component_values(session, first, &md.sample)?;
                quasi_difference(&first, rho, &shown)
            }
            _ => quasi_difference(&raw[j], rho, &shown),
        };
        for factor in factors.iter().skip(1) {
            let other = component_values(session, factor, &md.sample)?;
            let values = column.iter_mut().zip(&shown);
            values.for_each(|(v, &i)| *v *= other[i]);
        }
        let terms = fitted.iter_mut().zip(&column);
        terms.for_each(|(fitted, v)| *fitted += fit.b[j] * v);
    }
    let mut e = quasi_difference(y, rho, &shown);
    e.iter_mut()
        .zip(fitted)
        .for_each(|(e, fitted)| *e -= fitted);
    let follows_shown: Vec<bool> = (0..shown.len())
        .map(|j| j > 0 && follows[shown[j]] && shown[j - 1] + 1 == shown[j])
        .collect();
    let dw = durbin_watson(&e, &follows_shown);
    if rss == 0.0 {
        fit.residuals.fill(0.0);
    }
    let s2 = if freedom > 0.0 { rss / freedom } else { 0.0 };
    let clusters = match cluster {
        Some(name) => Some(cluster_groups(session, name, &md.sample, &used)?),
        None => None,
    };
    let groups = clusters.as_ref().map(|(ids, _)| ids.as_slice());
    let v = prais_variance(&o.vce, &x, &fit, s2, groups);
    let v_rank = sym_invsym_pivoted(&v, k).1;
    let constant_rank = usize::from(!o.noconstant);
    let df_r = clusters.as_ref().map_or(freedom, |(_, g)| *g as f64 - 1.0);
    // Rounding may leave less than nothing to the model.
    let r2 = 1.0 - rss / total;
    let (r2, mss) = (if r2 < 0.0 { f64::NAN } else { r2 }, mss.max(0.0));
    // The model test leaves out the last column, where the constant is, or the only one, unless
    // `noconstant`.
    let is_last = |&j: &usize| fit.kept[j] && (cols[j] + 1 == k_total || rank == 1);
    let last_column = (0..k).rev().find(is_last).filter(|_| !o.noconstant);
    let (df_m, f) = if o.vce == PraisVce::Ols {
        let df_m = rank as f64 - constant_rank as f64;
        let f = if df_m == 0.0 {
            0.0
        } else if df_m < 0.0 || rss == 0.0 {
            f64::NAN
        } else {
            mss / df_m / s2
        };
        (df_m, f)
    } else {
        let tested: Vec<usize> = (0..k)
            .filter(|&j| fit.kept[j] && Some(j) != last_column)
            .collect();
        let f = if tested.is_empty() && (rank > 0 || k == 0 && o.noconstant) {
            0.0
        } else if tested.is_empty() || v_rank < rank || rss == 0.0 || df_r <= 0.0 {
            f64::NAN
        } else {
            wald_invsym(&fit.b, &v, k, &tested).0 / tested.len() as f64
        };
        let lost = usize::from(last_column.is_some());
        (v_rank.saturating_sub(lost) as f64, f)
    };

    let mut scalars = BTreeMap::new();
    let tau = 2.0 * std::f64::consts::PI;
    let ll = -0.5 * nf * ((tau * rss / nf).ln() + 1.0);
    for (name, value) in [
        ("N", nf),
        ("N_gaps", (n - 1 - steps) as f64),
        ("sum_w", nf),
        ("df_m", df_m),
        ("df_r", df_r),
        ("F", f),
        ("r2", r2),
        (
            "r2_a",
            1.0 - (1.0 - r2) * (nf - constant_rank as f64) / freedom,
        ),
        ("rss", rss),
        ("mss", mss),
        ("rmse", s2.sqrt()),
        ("rho", rho),
        ("ic", iterations as f64),
        ("max_ic", o.max_iterations as f64),
        ("tol", o.tolerance),
    ] {
        put(&mut scalars, name, value);
    }
    if rss > 0.0 {
        put(&mut scalars, "ll", ll);
    }
    if !o.nodw {
        put(&mut scalars, "dw", dw);
        put(&mut scalars, "dw_0", dw_0);
    }
    if let Some((_, g)) = &clusters {
        put(&mut scalars, "N_clust", *g as f64);
    }
    if k_total > 0 {
        put(&mut scalars, "rank", v_rank as f64);
    }
    let title = "Prais\u{2013}Winsten AR(1) regression";
    let method = match (o.ssesearch, o.twostep) {
        (true, _) => "SSE search",
        (_, true) => "twostep",
        _ => "iterated",
    };
    let (vce, vcetype) = match &o.vce {
        PraisVce::Ols => ("ols", ""),
        PraisVce::Robust => ("robust", "Semirobust"),
        PraisVce::Hc2 => ("hc2", "Semirobust HC2"),
        PraisVce::Hc3 => ("hc3", "Semirobust HC3"),
        PraisVce::Cluster(_) => ("cluster", "Semirobust"),
    };
    let mut macros: BTreeMap<String, String> = [
        ("cmd", "prais"),
        ("predict", "prais_p"),
        ("title", title),
        ("marginsok", "XB default"),
        ("properties", "b V"),
        ("_r_z__CL", "t"),
        ("_r_z_abs__CL", "|t|"),
        ("method", method),
        ("tranmeth", if o.corc { "corc" } else { "prais" }),
        ("rhotype", &o.rhotype_name),
        ("vce", vce),
        ("vcetype", vcetype),
        ("cons", if o.noconstant { "noconstant" } else { "" }),
        ("converge", if converged { "" } else { "false" }),
    ]
    .iter()
    .filter(|(name, text)| !text.is_empty() && (k_total > 0 || !name.starts_with("_r_z")))
    .map(|(name, text)| ((*name).to_string(), (*text).to_string()))
    .collect();
    macros.insert("depvar".to_string(), md.depvar.clone());
    macros.insert("cmdline".to_string(), format!("prais {}", rest.trim()));
    if let Some(name) = cluster {
        macros.insert("clustvar".to_string(), name.clone());
    }

    let (b_full, v_full) = embed(&fit.b, &v, &cols, k_total);
    let stripes = md.expanded.spec.stripes();
    let cells = |values: &[f64]| -> Vec<MatrixCell> {
        let cell = |&v: &f64| match v.is_finite() {
            true => MatrixCell::Finite(v),
            false => MatrixCell::Missing(StataMissing::Dot),
        };
        values.iter().map(cell).collect()
    };
    let mut extra_matrices = BTreeMap::new();
    if o.vce != PraisVce::Ols {
        let (_, inverse) = embed(&fit.b, &fit.inverse, &cols, k_total);
        let square = cells(&inverse);
        let square = StataMatrix::new(k_total, k_total, stripes.clone(), stripes.clone(), square);
        extra_matrices.insert("V_modelbased".to_string(), square);
    }
    if k_total > 0 && clusters.is_none() {
        // The coefficients in standard deviations of the transformed variables.
        let mut beta = vec![f64::NAN; k_total];
        let spread = sum_of_squares(&ystar, true);
        for (j, &c) in cols.iter().enumerate() {
            let own = sum_of_squares(&x[j], true);
            if own > 1e-28 * dot(&x[j], &x[j]) {
                beta[c] = fit.b[j] * (own / spread).sqrt();
            }
        }
        let names = vec![(String::new(), "y1".to_string())];
        let row = StataMatrix::new(1, k_total, names, stripes.clone(), cells(&beta));
        extra_matrices.insert("beta".to_string(), row);
    }
    let rows = md.sample.kept_mask().len();
    let mut esample = vec![false; rows];
    if !o.savespace {
        for &i in &used {
            esample[md.sample.kept_rows()[i]] = true;
        }
    } else if let Some(before) = session.e_sample().filter(|s| s.len() == rows) {
        // `savespace` leaves `e(sample)` as it was.
        esample.copy_from_slice(before);
    }
    let result = EstimationResult {
        cmd: "prais".to_string(),
        depvar: md.depvar.clone(),
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample,
        design: md.expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    if !o.nolog {
        for line in &log {
            session.write_output_line(line);
        }
    }
    let quiet = DisplayOptions {
        noheader: true,
        notable: true,
        eform: false,
    };
    result.publish_owned_with_display(session, o.level, quiet)?;
    show_prais(session, o.level, o.display)?;
    prais_converged(session)
}

/// The macros that `syntax` sets for the call `text` under `declaration`. Empty ones are absent.
pub(crate) fn read_call(
    session: &mut StataSession,
    declaration: &str,
    text: &str,
) -> Result<BTreeMap<String, String>, SessionError> {
    session.push_local_frame();
    session.set_local_macro("0", text);
    let read = exec_syntax(session, declaration);
    let macros = session.pop_local_frame().unwrap_or_default();
    read.map(|()| macros)
}

/// The rows that the `if` and `in` of a call keep.
fn called_rows(
    session: &StataSession,
    call: &BTreeMap<String, String>,
) -> Result<Vec<bool>, SessionError> {
    let part = |name| call.get(name).map_or("", String::as_str);
    let (_, if_expr, in_range) = extract_if_in(&format!("{} {}", part("if"), part("in")))?;
    eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())
}

/// The name and the numbers of the one variable of a call, which may have time-series operators.
fn called_series(
    session: &mut StataSession,
    call: &BTreeMap<String, String>,
) -> Result<(String, Vec<f64>), SessionError> {
    let name = call.get("varlist").cloned().unwrap_or_default();
    with_ts_columns(session, true, |session| {
        materialize_ts_columns(session, std::slice::from_ref(&name))?;
        let values = numbers(session, &name)?;
        Ok((name, values))
    })
}

/// The names of the time and the panel variable of `tsset`, empty where there is none.
pub(crate) fn tsset_names(session: &StataSession) -> [String; 2] {
    let data = session.dataset();
    [data.ts_var(), data.ts_panel()].map(|name| name.unwrap_or_default().trim().to_string())
}

/// The panel variable of `tsset`, `None` where there is none. Black-box Stata 19.5: one that is no
/// longer in the data, as after some `collapse`s, is r(111), unless its name is short for another.
pub(crate) fn declared_panel(data: &StataDataset) -> Result<Option<&StataVariable>, SessionError> {
    let name = data.ts_panel().map_or("", str::trim);
    if name.is_empty() {
        return Ok(None);
    }
    let names = resolve_varlist(data, name, false)?;
    match names.first().and_then(|name| data.variable(name)) {
        Some(panel) => Ok(Some(panel)),
        None => Err(SessionError::runtime(
            111,
            format!("variable {name} not found"),
        )),
    }
}

/// Whether `collapse` read the panel variable into a statistic, so that the declaration names one
/// that is not in the data and `iis` still the one it was. Black-box Stata 19.5: `gmm` with HAC and
/// `tssmooth` can then take the rows as one panel; after `drop` of the variable they stop.
pub(crate) fn is_lost_panel(session: &StataSession, panel: &str) -> bool {
    let data = session.dataset();
    panel.starts_with("__0") && data.variable(panel).is_none() && data.iis_panel() != Some(panel)
}

pub(crate) fn time_not_set() -> SessionError {
    SessionError::runtime(111, "time variable not set, use tsset varname ...")
}

pub(crate) fn not_one_panel() -> SessionError {
    SessionError::runtime(459, "sample may not include multiple panels")
}

/// The numbers of the variable `name`. Missing values are NaNs whose bits differ by letter.
pub(crate) fn numbers(session: &StataSession, name: &str) -> Result<Vec<f64>, SessionError> {
    let found = session.dataset().variable(name);
    let missing = || SessionError::runtime(111, format!("variable {name} not found"));
    let data = found.ok_or_else(missing)?.data();
    let number = |row| match data.get_num(row) {
        Some(StataNum::Finite(value)) => value,
        Some(StataNum::Missing(tag)) => f64::from_bits(f64::NAN.to_bits() | tag as u64),
        None => f64::NAN,
    };
    Ok((0..session.dataset().n_obs()).map(number).collect())
}

/// The numbers of the panel variable, or zeros where there is none.
pub(crate) fn panel_numbers(session: &StataSession, panel: &str) -> Result<Vec<f64>, SessionError> {
    match panel {
        "" => Ok(vec![0.0; session.dataset().n_obs()]),
        panel => numbers(session, panel),
    }
}

/// The panel of each kept row that has one, and whether there are several.
pub(crate) fn kept_panels(panels: &[f64], kept: &[bool]) -> (Vec<f64>, bool) {
    let ids = panels.iter().zip(kept).filter(|(_, on)| **on);
    let ids: Vec<f64> = ids.map(|(id, _)| *id).filter(|id| !id.is_nan()).collect();
    let several = ids.iter().any(|id| *id != ids[0]);
    (ids, several)
}

/// `_ts [timevar [panelvar]] [if] [in] [, sort panel onepanel]`, a helper of programs: put the
/// names of the `tsset` variables in the locals `timevar` and `panelvar` of the caller, sort the
/// data, and refuse panel data (r(459)) unless `panel` or `onepanel` is given.
///
/// Black-box Stata 19.5: the locals are set before anything is refused; `onepanel` counts the
/// panels of the sample after the sort and leaves their summary in `r()`; without `sort` the
/// variables need not exist.
pub fn exec_ts(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let [time, panel] = tsset_names(session);
    let mut rest = rest.trim_start();
    for value in [&time, &panel] {
        let end = rest.find(|c: char| c.is_whitespace() || c == ',');
        let (name, behind) = rest.split_at(end.unwrap_or(rest.len()));
        let name = name.trim_start_matches(['`', '"']);
        let name = name.trim_end_matches(['"', '\'']);
        if name.is_empty() {
            break;
        }
        session.set_local_macro(name, value.as_str());
        rest = behind.trim_start();
    }
    let call = read_call(session, "[if] [in] [, Sort Panel Onepanel]", rest)?;
    called_rows(session, &call)?;
    if time.is_empty() {
        return Err(time_not_set());
    }
    let one = !panel.is_empty() && !call.contains_key("panel");
    if one && !call.contains_key("onepanel") {
        return Err(not_one_panel());
    }
    if call.contains_key("sort") {
        exec_sort(session, &format!("{panel} {time}"))?;
    }
    if one {
        let kept = called_rows(session, &call)?;
        let (ids, several) = kept_panels(&numbers(session, &panel)?, &kept);
        let (n, sum) = (ids.len() as f64, ids.iter().sum::<f64>());
        let min = ids.iter().copied().fold(f64::NAN, f64::min);
        let max = ids.iter().copied().fold(f64::NAN, f64::max);
        let results = [("N", n), ("sum_w", n), ("sum", sum)];
        let of_some = [("mean", sum / n), ("min", min), ("max", max)];
        let r = session.r_returns_mut();
        r.clear();
        for (name, value) in results.into_iter().chain(of_some) {
            if !value.is_nan() {
                r.set_scalar(name, StataScalar::Float(value));
            }
        }
        if several {
            return Err(not_one_panel());
        }
    }
    Ok(())
}

/// `wntestq varname [if] [in] [, lags(#)]`: the portmanteau (Q) test for white noise.
///
/// The formula and the display are in \[TS\] wntestq. Black-box Stata 19.5: the data end sorted by
/// panel and time, also where the sample is refused; rows without a panel value are a series of
/// their own; a lag without any pair counts as no correlation; a constant has zero degrees of
/// freedom. A row pairs with earlier ones, and the first row of the data with itself where its
/// period is so large that `t - 1` is `t`.
pub fn exec_wntestq(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let call = read_call(session, "varname(ts) [if] [in] [, Lags(integer 1)]", rest)?;
    let given = !split_options(rest).1.trim().is_empty();
    let [time, panel] = tsset_names(session);
    if time.is_empty() {
        return Err(time_not_set());
    }
    let kept = called_rows(session, &call)?;
    let values = called_series(session, &call)?.1;
    let times = numbers(session, &time)?;
    let panels = panel_numbers(session, &panel)?;
    exec_sort(session, &format!("{panel} {time}"))?;
    if kept_panels(&panels, &kept).1 {
        return Err(not_one_panel());
    }
    let used = |row: &usize| kept[*row] && !values[*row].is_nan() && !times[*row].is_nan();
    let used: Vec<usize> = (0..kept.len()).filter(used).collect();
    let n = used.len();
    match n {
        0 => return Err(SessionError::runtime(2000, "no observations")),
        1 => return Err(SessionError::runtime(2001, "insufficient observations")),
        _ => {}
    }
    let lags = call
        .get("lags")
        .filter(|_| given)
        .and_then(|text| text.parse::<i64>().ok());
    let lags = lags.unwrap_or((n as i64 / 2 - 2).clamp(1, 40));
    if lags < 1 || lags >= n as i64 {
        return Err(SessionError::runtime(498, "lags() out of range"));
    }

    let delta = ts_delta(session.dataset());
    let mut mean = used.iter().map(|&row| values[row]).sum::<f64>() / n as f64;
    mean += used.iter().map(|&row| values[row] - mean).sum::<f64>() / n as f64;
    // The panel, the period, and the deviation from the mean.
    let place = |row: usize| (panels[row], times[row]);
    let deviations = used.iter().map(|&row| (place(row), values[row] - mean));
    let mut series: Vec<((f64, f64), f64)> = deviations.collect();
    let order = |a: &(f64, f64), b: &(f64, f64)| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1));
    series.sort_by(|a, b| order(&a.0, &b.0));
    let total: f64 = series.iter().map(|(_, v)| v * v).sum();
    let (mut stat, mut df, mut p) = (0.0, 0.0, f64::NAN);
    let is_first = (0..kept.len()).all(|row| order(&series[0].0, &place(row)).is_le());
    if total > 0.0 && total.is_finite() {
        for lag in 1..=lags {
            // Of repeated periods the last one counts.
            let (mut sum, mut from) = (0.0, 0);
            for (nth, &((other, time), value)) in series.iter().enumerate() {
                let before = (other, time - lag as f64 * delta);
                while from < nth.max(is_first.into()) && order(&series[from].0, &before).is_le() {
                    from += 1;
                }
                if from > 0 && order(&series[from - 1].0, &before).is_eq() {
                    sum += value * series[from - 1].1;
                }
            }
            stat += (sum / total).powi(2) / (n as i64 - lag) as f64;
        }
        stat *= n as f64 * (n as f64 + 2.0);
        df = lags as f64;
        p = chi2_tail(df, stat);
    }

    let shown = |v: f64| match v.is_nan() {
        true => ".".to_string(),
        false => format!("{v:.4}"),
    };
    let label = format!(" Prob > chi2({df})");
    session.write_output_line("\nPortmanteau test for white noise");
    session.write_output_line(&"-".repeat(39));
    session.write_output_line(&format!(
        " Portmanteau (Q) statistic = {:>10}\n{label:<26} = {:>10}",
        shown(stat),
        shown(p)
    ));
    let r = session.r_returns_mut();
    for (name, value) in [("df", df), ("p", p), ("stat", stat)] {
        r.set_scalar(name, StataScalar::from_f64(value));
    }
    Ok(())
}

/// The 5% and 10% critical values of `dfgls`, without and with a trend, as weights of `1`, `1/n`,
/// `1/n^2`, `k/n`, `(k/n)^2` and `(k/n)^3` for `n` observations and `k` lags. The form is that of
/// Cheung and Lai (1995); least squares over 1,282 results of Stata 19.5 gives these numbers.
const DFGLS_SURFACE: [[[f64; 6]; 2]; 2] = [
    [
        [-1.948, -17.839, 104.086, 0.802, 5.558, -18.332],
        [-1.624, -19.888, 155.231, 0.709, 5.48, -16.055],
    ],
    [
        [-2.838, -20.328, 124.191, 1.267, 10.53, -24.6],
        [-2.55, -20.166, 155.215, 1.133, 9.808, -20.313],
    ],
];

/// The 1%, 5% and 10% critical values that `dfgls` interpolates by the length of the series.
/// Black-box Stata 19.5: with a trend, any series longer than 200 has the last of them.
fn dfgls_interpolated(trend: bool, periods: f64) -> [f64; 3] {
    let trend_values = [
        [-3.77, -3.58, -3.46],
        [-3.19, -3.03, -2.93],
        [-2.89, -2.74, -2.64],
    ];
    let level_values = [
        [-2.66, -2.62, -2.6, -2.58],
        [-1.95; 4],
        [-1.6, -1.61, -1.61, -1.62],
    ];
    match trend {
        true if periods > 200.0 => [-3.48, -2.89, -2.57],
        true => trend_values.map(|v| ur_interpolate(&[50.0, 100.0, 200.0], &v, periods)),
        false => level_values.map(|v| ur_interpolate(&[25.0, 50.0, 100.0, 250.0], &v, periods)),
    }
}

/// One regression of `dfgls`: the statistics that depend on it and whether the last lag counts at
/// the 10% level. NaN stands for what is missing.
struct DfglsFit {
    lags: usize,
    maic: f64,
    sic: f64,
    rmse: f64,
    stat: f64,
    last_counts: bool,
}

/// Regress the change of the detrended series `s` on its last value and its earlier changes,
/// without a constant, over the periods behind the first `skip`. The regressions differ in the number
/// of earlier changes, from the first to the last of `lags`.
fn dfgls_fits(s: &[f64], skip: usize, lags: RangeInclusive<usize>) -> Vec<DfglsFit> {
    let rows = s.len() - skip;
    let changes: Vec<f64> = s.windows(2).map(|s| s[1] - s[0]).collect();
    let change = |back: usize| &changes[skip - 1 - back..][..rows];
    let y = change(0);
    let mut x = vec![&s[skip - 1..][..rows]];
    x.extend((1..=*lags.end()).map(change));
    let column = |j: usize| x[j].iter().copied();
    let cross = PairSums::new(x.len(), &vec![1.0; rows], WeightOrder::Last, -0.0, column);
    let kept = |lags: usize| {
        let k = lags + 1;
        let cell = |at: usize| cross.get((at / k).max(at % k), (at / k).min(at % k));
        kept_by_size(&(0..k * k).map(cell).collect::<Vec<f64>>(), k)
    };
    let keeps: Vec<Vec<bool>> = lags.clone().map(kept).collect();
    let fits = nested_fits(&x, y, &keeps);
    let squares = [dot(y, y), cross.get(0, 0)];
    lags.zip(fits)
        .map(|(lags, fit)| dfgls_statistics(&fit, lags, rows as f64, squares))
        .collect()
}

/// The statistics of a regression with `n` observations and the sums of squares `yy` of the change and
/// `vv` of the last value.
fn dfgls_statistics(fit: &NestedFit, lags: usize, n: f64, [yy, vv]: [f64; 2]) -> DfglsFit {
    let free = n - fit.kept.iter().filter(|kept| **kept).count() as f64;
    let mut rss = fit.rss;
    if free == 0.0 || rss <= UR_PERFECT * yy {
        rss = 0.0;
    }
    let ms = rss / n;
    let inverse = |j: usize| fit.inverse_diagonal[j];
    // NaN after a perfect fit and for an omitted column.
    let t = |j: usize| match rss > 0.0 && fit.kept[j] {
        true => fit.b[j] / (rss / free * inverse(j)).sqrt(),
        false => f64::NAN,
    };
    let log = if ms > 0.0 { ms.ln() } else { f64::NAN };
    let tau = fit.b[0].powi(2) * vv / ms;
    let k = lags as f64;
    DfglsFit {
        lags,
        maic: log + 2.0 * (tau + k) / n,
        sic: log + (k + 1.0) * n.ln() / n,
        rmse: ms.sqrt(),
        stat: t(0),
        // Stata's `test` finds no result where the inverse is this small: a series in the billions.
        last_counts: inverse(lags) > 1e-19 && two_sided_tail(t(lags), Some(free)) < 0.1,
    }
}

/// Leave the regression of `dfgls` with one lag (without any after `maxlag(0)`) in `e()`, as Stata
/// does: under the name of a variable that no longer exists.
fn dfgls_leave_fit(
    session: &mut StataSession,
    rows: &[usize],
    s: &[f64],
    skip: usize,
) -> Result<(), SessionError> {
    let name = session.allocate_tempvar();
    let n_obs = session.dataset().n_obs();
    let columns = [("", 0), ("D.", 1), ("L.", 1), ("LD.", 2)];
    let columns = if skip > 1 {
        &columns[..]
    } else {
        &columns[..3]
    };
    let shown = session.output_enabled();
    with_ts_columns(session, true, |session| {
        for (operator, back) in columns {
            let mut column = vec![f64::NAN; n_obs];
            for i in if *back > 0 { skip } else { 0 }..s.len() {
                column[rows[i]] = match *operator {
                    "" => s[i],
                    "L." => s[i - 1],
                    _ => s[i + 1 - back] - s[i - back],
                };
            }
            let column = column
                .into_iter()
                .map(PackedDouble::from_f64_lossy)
                .collect();
            let column =
                StataVariable::new(format!("{operator}{name}"), ColumnData::Double(column));
            session.dataset_mut().add_variable(column)?;
        }
        let names = columns[1..]
            .iter()
            .map(|(operator, _)| format!("{operator}{name}"));
        let call = names.collect::<Vec<_>>().join(" ") + ", noconstant";
        session.set_output_enabled(false);
        let done = exec_regress(session, &call);
        session.set_output_enabled(shown);
        session.dataset_mut().remove_variable(&name)?;
        done
    })
}

/// `dfgls varname [if] [in] [, maxlag(#) notrend ers]`: the unit-root test of Elliott, Rothenberg
/// and Stock on a series detrended by generalized least squares.
///
/// The formulas are in \[TS\] dfgls. Black-box Stata 19.5: all lags share the sample of the largest
/// one; the lag by the sequential t test is -1 where none counts; one lag alone leaves no choice of
/// a lag in `r()`; `maxlag(0)` leaves scalars and no matrices; `e()` ends as the last regression.
pub fn exec_dfgls(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let options = "Maxlag(numlist integer >=0 max=1) noTrend ers";
    let call = read_call(
        session,
        &format!("varname(ts) [if] [in] [, {options}]"),
        rest,
    )?;
    let [time, panel] = tsset_names(session);
    if time.is_empty() {
        return Err(time_not_set());
    }
    let kept = called_rows(session, &call)?;
    let (name, values) = called_series(session, &call)?;
    let times = numbers(session, &time)?;
    let used = |row: &usize| kept[*row] && !values[*row].is_nan() && !times[*row].is_nan();
    let mut rows: Vec<usize> = (0..kept.len()).filter(used).collect();
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let panels = panel_numbers(session, &panel)?;
    if kept_panels(&panels, &kept).1 {
        return Err(not_one_panel());
    }
    // Rows without a panel value are a series of their own.
    let by_panel = |a: usize, b: usize| panels[a].total_cmp(&panels[b]);
    rows.sort_by(|a, b| by_panel(*a, *b).then(times[*a].total_cmp(&times[*b])));
    let delta = ts_delta(session.dataset());
    let broken = |w: &[usize]| times[w[1]] - times[w[0]] != delta || by_panel(w[0], w[1]).is_ne();
    if rows.windows(2).any(broken) {
        return Err(SessionError::runtime(498, "sample may not contain gaps"));
    }
    let periods = rows.len();
    let length = periods as f64;
    let most = match call.get("maxlag").and_then(|text| text.parse().ok()) {
        Some(lags) => lags,
        None => (12.0 * (length / 100.0).powf(0.25)).floor() as usize,
    };
    match most {
        _ if periods == 1 => return Err(SessionError::runtime(2001, "insufficient observations")),
        100.. => return Err(SessionError::runtime(198, "maxlag() too large")),
        99 => return Err(SessionError::runtime(1000, "system limit exceeded")),
        _ if periods < most + 2 => {
            session.clear_estimation();
            return Err(SessionError::runtime(2000, "no observations"));
        }
        _ if periods == most + 2 => {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        _ => {}
    }

    // `trend` holds the word `notrend`.
    let trend = !call.contains_key("trend");
    let alpha = 1.0 - if trend { 13.5 } else { 7.0 } / length;
    let quasi = |v: &dyn Fn(usize) -> f64| -> Vec<f64> {
        let change = |i| {
            if i == 0 {
                v(0)
            } else {
                v(i) - alpha * v(i - 1)
            }
        };
        (0..periods).map(change).collect()
    };
    let y = |i: usize| values[rows[i]];
    let mut terms = vec![quasi(&|_| 1.0), quasi(&|i| (i + 1) as f64)];
    terms.truncate(1 + usize::from(trend));
    let b = prais_ols(&terms, &quasi(&y), None).b;
    let slope = b.get(1).copied().unwrap_or(0.0);
    let s: Vec<f64> = (0..periods)
        .map(|i| y(i) - b[0] - slope * (i + 1) as f64)
        .collect();

    let skip = most + 1;
    let n = periods - skip;
    let mut fits = dfgls_fits(&s, skip, most.min(1)..=most);
    fits.reverse();
    let by_length = dfgls_interpolated(trend, length);
    let critical = |lags: usize| {
        let (n, share) = (n as f64, lags as f64 / n as f64);
        let powers = [
            1.0,
            1.0 / n,
            1.0 / (n * n),
            share,
            share.powi(2),
            share.powi(3),
        ];
        let surface = DFGLS_SURFACE[usize::from(trend)].map(|weights| dot(&weights, &powers));
        match call.contains_key("ers") {
            true => by_length,
            false => [by_length[0], surface[0], surface[1]],
        }
    };
    dfgls_leave_fit(session, &rows, &s, skip)?;
    session.r_returns_mut().clear();

    let shown = |v: f64, digits: usize| match v.is_nan() {
        true => ".".to_string(),
        false => format!("{v:.digits$}"),
    };
    let chosen = if call.contains_key("maxlag") {
        ""
    } else {
        " (Schwert criterion)"
    };
    session.write_output_line(&format!(
        "\nDF-GLS test for unit root\nVariable: {name}\nNumber of obs = {n}\nMaximum lag = {most}{chosen}\n"
    ));
    session.write_output_line(&format!(
        "{:>6} {:>12} {:>10} {:>10} {:>10}\n{}",
        "Lags",
        "DF-GLS tau",
        "1%",
        "5%",
        "10%",
        "-".repeat(52)
    ));
    for fit in &fits {
        let [one, five, ten] = critical(fit.lags).map(|v| shown(v, 3));
        let stat = shown(fit.stat, 3);
        session.write_output_line(&format!(
            "{:>6} {stat:>12} {one:>10} {five:>10} {ten:>10}",
            fit.lags
        ));
    }

    let number = |v: f64| StataScalar::from_f64(v);
    session.r_returns_mut().set_scalar("N", number(n as f64));
    if most == 0 {
        let [one, five, ten] = critical(0);
        let results = [("rmse0", fits[0].rmse), ("dft0", fits[0].stat)];
        for (name, v) in [("cv_1", one), ("cv_5", five), ("cv_10", ten)]
            .into_iter()
            .chain(results)
        {
            session.r_returns_mut().set_scalar(name, number(v));
        }
        return Ok(());
    }
    session
        .r_returns_mut()
        .set_scalar("maxlag", number(most as f64));
    let table = |titles: [&str; 5], row: &dyn Fn(&DfglsFit) -> [f64; 5]| {
        let stripe = |text: &str| (String::new(), text.to_string());
        let cell = |v: f64| match v.is_nan() {
            true => MatrixCell::Missing(StataMissing::Dot),
            false => MatrixCell::Finite(v),
        };
        let cells = fits.iter().flat_map(row).map(cell).collect();
        let rows = vec![stripe("r1"); fits.len()];
        StataMatrix::new(fits.len(), 5, rows, titles.map(stripe).to_vec(), cells)
    };
    let values = table(
        ["k", "DFGLS", "1% cvalue", "5% cvalue", "10% cvalue"],
        &|fit| {
            let [one, five, ten] = critical(fit.lags);
            [fit.lags as f64, fit.stat, one, five, ten]
        },
    );
    let results = table(["k", "MAIC", "SIC", "RMSE", "DFGLS"], &|fit| {
        [fit.lags as f64, fit.maic, fit.sic, fit.rmse, fit.stat]
    });
    session.r_returns_mut().set_matrix("cvalues", values);
    session.r_returns_mut().set_matrix("results", results);
    if most == 1 {
        return Ok(());
    }
    // The lag, its RMSE and the criterion; missing where every regression fits perfectly.
    let least = |criterion: &dyn Fn(&DfglsFit) -> f64| {
        let known = fits.iter().filter(|fit| !criterion(fit).is_nan());
        let best = known.min_by(|a, b| criterion(a).total_cmp(&criterion(b)));
        best.map_or([f64::NAN; 3], |fit| {
            [fit.lags as f64, fit.rmse, criterion(fit)]
        })
    };
    let (sic, maic) = (least(&|fit| fit.sic), least(&|fit| fit.maic));
    let sequential = fits.iter().find(|fit| fit.last_counts);
    let mut scalars = vec![
        ("siclag", sic[0]),
        ("sclag", sic[0]),
        ("sicrmse", sic[1]),
        ("sicmin", sic[2]),
        ("maiclag", maic[0]),
        ("maicrmse", maic[1]),
        ("maicmin", maic[2]),
        ("optlag", sequential.map_or(-1.0, |fit| fit.lags as f64)),
    ];
    let mut lines = vec![match sequential {
        Some(fit) => {
            scalars.push(("optrmse", fit.rmse));
            let rmse = shown(fit.rmse, 7);
            format!(
                "\nOpt lag (Ng-Perron seq t) = {} with RMSE = {rmse}",
                fit.lags
            )
        }
        None => "\nOpt lag (Ng-Perron seq t) = 0 [use maxlag(0)]".to_string(),
    }];
    for (name, [lag, rmse, least]) in [("SIC ", sic), ("MAIC", maic)] {
        let (least, lag, rmse) = (shown(least, 6), shown(lag, 0), shown(rmse, 7));
        lines.push(format!(
            "Min {name} = {least} at lag {lag} with RMSE = {rmse}"
        ));
    }
    session.write_output_line(&lines.join("\n"));
    for (name, value) in scalars {
        session.r_returns_mut().set_scalar(name, number(value));
    }
    Ok(())
}

/// What `tsreport` finds in one sample. A gap is the places of the rows around it, the panel, its
/// first and last period, and their number; NaN stands for what is missing.
struct GapReport {
    n_obs: usize,
    start: f64,
    end: f64,
    gaps: Vec<[f64; 6]>,
}

/// The gaps of the kept rows in data sorted by panel and time.
///
/// Black-box Stata 19.5: a panel ends in an open gap if its last period in the sample is before
/// that of all panels and it has later rows outside of the sample. With `changes` so do all panels
/// that end early or are followed by another one.
fn gap_report(
    (panels, times, delta): (&[f64], &[f64], f64),
    kept: &[bool],
    changes: bool,
) -> GapReport {
    let known = |row: &usize| !times[*row].is_nan() && !panels[*row].is_nan();
    let used: Vec<usize> = (0..kept.len())
        .filter(known)
        .filter(|&row| kept[row])
        .collect();
    let start = used.iter().map(|&row| times[row]).fold(f64::NAN, f64::min);
    let end = used.iter().map(|&row| times[row]).fold(f64::NAN, f64::max);
    let mut gaps = Vec::new();
    for (nth, &row) in used.iter().enumerate() {
        let same = |other: &usize| panels[*other] == panels[row];
        let next = used.get(nth + 1).copied();
        let later = Some(row + 1).filter(|row| *row < kept.len() && known(row));
        let mut gap = [f64::NAN; 6];
        gap[0] = row as f64 + 1.0;
        gap[2] = panels[row];
        gap[3] = times[row] + delta;
        let early = times[row] < end;
        let cut = early && later.as_ref().is_some_and(same);
        let mut open = cut || changes && (early || next.is_some());
        if let Some(next) = next.filter(same) {
            gap[1] = next as f64 + 1.0;
            gap[4] = times[next] - delta;
            gap[5] = (times[next] - times[row]) / delta - 1.0;
            open = gap[5] > 0.0;
        }
        gaps.extend(open.then_some(gap));
    }
    GapReport {
        n_obs: used.len(),
        start,
        end,
        gaps,
    }
}

/// The reports of a `tsreport` call on sorted data: one for each variable, or a single one. The
/// times of all rows are checked before the error `refused` of the options is given.
fn gap_reports(
    session: &mut StataSession,
    call: &BTreeMap<String, String>,
    names: &[String],
    [panel, time]: [&str; 2],
    refused: Option<SessionError>,
) -> Result<Vec<GapReport>, SessionError> {
    let kept = called_rows(session, call)?;
    let known = with_ts_columns(session, true, |session| {
        materialize_ts_columns(session, names)?;
        let known = |name: &String| {
            let values = numbers(session, name)?;
            Ok(values.iter().map(|value| !value.is_nan()).collect())
        };
        let known: Result<Vec<Vec<bool>>, SessionError> = names.iter().map(known).collect();
        known
    })?;
    let (times, panels) = (numbers(session, time)?, panel_numbers(session, panel)?);
    let delta = ts_delta(session.dataset());
    // Stata looks at all of the data here.
    let close = |row: usize| {
        panels[row].to_bits() == panels[row - 1].to_bits() && times[row] - times[row - 1] < delta
    };
    let whole = |time: &f64| time.is_nan() || time.fract() == 0.0;
    if (1..times.len()).any(close) || !times.iter().all(whole) {
        return Err(SessionError::runtime(451, "repeated time values in sample"));
    }
    if let Some(error) = refused {
        return Err(error);
    }
    let report = |variables: &[Vec<bool>]| {
        let on = |row: usize| kept[row] && variables.iter().all(|known| known[row]);
        let sample: Vec<bool> = (0..kept.len()).map(on).collect();
        let changes = !call.contains_key("panel");
        gap_report((&panels, &times, delta), &sample, changes)
    };
    Ok(match names.is_empty() || call.contains_key("casewise") {
        true => vec![report(&known)],
        false => known.chunks(1).map(report).collect(),
    })
}

/// `tsreport [if] [in] [, report report0 list panel]` under `version 12` or below, which stores the
/// number of gaps only: rows but the first without one a `delta()` earlier. Black-box Stata 19.5: `in`
/// counts the rows as they are, those without a panel value are a panel, and no gap is open.
fn exec_old_tsreport(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let declaration = "[if] [in] [, Detail List Panel Report Report0]";
    let call = read_call(session, declaration, rest)?;
    let [time, panel] = tsset_names(session);
    if time.is_empty() {
        return Err(time_not_set());
    }
    let kept = called_rows(session, &call)?;
    let (times, panels) = (numbers(session, &time)?, panel_numbers(session, &panel)?);
    let known = (0..kept.len()).filter(|&row| kept[row] && !times[row].is_nan());
    let mut used: Vec<(f64, f64)> = known.map(|row| (panels[row], times[row])).collect();
    let order = |a: &(f64, f64), b: &(f64, f64)| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1));
    used.sort_by(order);
    let delta = ts_delta(session.dataset());
    let is_gap = |pair: &&[(f64, f64)]| {
        let (panel, time) = pair[1];
        let begins = pair[0].0.to_bits() != panel.to_bits();
        let lag = (panel, time - delta);
        !(begins && call.contains_key("panel"))
            && used.binary_search_by(|x| order(x, &lag)).is_err()
    };
    let gaps = used.windows(2).filter(is_gap).count();
    if call.contains_key("report0") || call.contains_key("report") && gaps > 0 {
        session.write_output_line(&format!("Number of gaps in sample: {gaps}"));
    }
    let gaps = StataScalar::Float(gaps as f64);
    session.r_returns_mut().set_scalar("N_gaps", gaps);
    Ok(())
}

/// `tsreport [varlist] [if] [in] [, detail casewise panel]`: gaps in the time series.
///
/// Syntax, displays and stored results are in \[TS\] tsreport. Black-box Stata 19.5: the data are
/// sorted by panel and time for the command alone, so `in` and the numbers of the rows are those of
/// sorted data.
pub fn exec_tsreport(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    if session.version_num() < 13.0 {
        return exec_old_tsreport(session, rest);
    }
    let declaration = "[varlist(ts numeric default=none)] [if] [in] [, Detail Casewise Panel]";
    let call = read_call(session, declaration, rest)?;
    let flag = |name: &str| call.contains_key(name);
    let [time, panel] = tsset_names(session);
    if time.is_empty() {
        return Err(time_not_set());
    }
    let names = call.get("varlist").map_or("", String::as_str);
    let names: Vec<String> = names.split_whitespace().map(str::to_string).collect();
    // `nopanel` changes nothing, but needs a panel variable as `panel` does.
    let options = split_option_tokens(split_options(rest).1);
    let negated = options.iter().any(|t| t.raw.trim().starts_with("nop"));
    let refused = if (negated || flag("panel")) && panel.is_empty() {
        Some(SessionError::runtime(321, "panel variable not set"))
    } else if flag("casewise") && names.len() < 2 {
        Some(SessionError::syntax("casewise requires several variables"))
    } else {
        None
    };
    let data = session.dataset();
    let keys = [&panel, &time].map(|name| data.variable_index(name));
    let keys: Vec<usize> = keys.into_iter().flatten().collect();
    let reports = match data.sort_order_for_keys(&keys, 0, data.n_obs()) {
        Some(order) => {
            let original = data.clone();
            session.set_dataset(original.select_rows(&order)?);
            let reports = gap_reports(session, &call, &names, [&panel, &time], refused);
            session.set_dataset(original);
            reports?
        }
        None => gap_reports(session, &call, &names, [&panel, &time], refused)?,
    };
    let numbered = !names.is_empty() && !flag("casewise");
    let format = session.dataset().variable(&time);
    let format = format.map_or_else(String::new, |v| v.display_format.clone());
    for line in gap_displays(&reports, &names, &panel, &time, &format, &call) {
        session.write_output_line(&line);
    }
    let r = session.r_returns_mut();
    for (nth, report) in reports.iter().enumerate() {
        let id = match numbered {
            true => (nth + 1).to_string(),
            false => String::new(),
        };
        let mut values = [
            ("end", report.end),
            ("start", report.start),
            ("N_obs", report.n_obs as f64),
            ("N_gaps", report.gaps.len() as f64),
        ];
        if flag("casewise") {
            values.reverse();
        }
        for (name, value) in values {
            r.set_scalar(format!("{name}{id}"), StataScalar::from_f64(value));
        }
        if numbered {
            r.set_macro(format!("var{id}"), names[nth].clone());
        }
        if flag("detail") && !report.gaps.is_empty() {
            r.set_matrix(format!("table{id}"), gap_table(report, &panel));
        }
    }
    for (name, text) in [("tsfmt", format), ("timevar", time), ("panelvar", panel)] {
        if !text.is_empty() {
            r.set_macro(name, text);
        }
    }
    Ok(())
}

/// The rows around a gap: `4--6`, or `10` where a panel ends.
fn gap_places(gap: &[f64; 6]) -> String {
    match gap[1].is_nan() {
        true => gap[0].to_string(),
        false => format!("{}--{}", gap[0], gap[1]),
    }
}

/// The matrix `r(table)` of `tsreport, detail`.
fn gap_table(report: &GapReport, panel: &str) -> StataMatrix {
    let titles = format!("ObsBefore ObsAfter {panel} StartTime EndTime Obs");
    let name = |text: &str| (String::new(), text.to_string());
    let stripe: Vec<_> = titles.split_whitespace().map(name).collect();
    let width = stripe.len();
    let places = report.gaps.iter().map(|gap| name(&gap_places(gap)));
    let cells = report.gaps.iter().flat_map(|gap| {
        let columns = (0..6).filter(|&at| at != 2 || width == 6);
        columns.map(|at| match gap[at].is_nan() {
            true => MatrixCell::Missing(StataMissing::Dot),
            false => MatrixCell::Finite(gap[at]),
        })
    });
    let height = report.gaps.len();
    StataMatrix::new(height, width, places.collect(), stripe, cells.collect())
}

/// The displays of \[TS\] tsreport.
fn gap_displays(
    reports: &[GapReport],
    names: &[String],
    panel: &str,
    time: &str,
    format: &str,
    call: &BTreeMap<String, String>,
) -> Vec<String> {
    let flag = |name: &str| call.contains_key(name);
    let period = |v: f64| match v.is_nan() {
        true => ".".to_string(),
        false => format_display(StataNum::Finite(v), format).unwrap_or_else(|| v.to_string()),
    };
    let ends = reports.iter().flat_map(|report| [report.start, report.end]);
    let w = ends.map(|end| period(end).len()).max().unwrap_or(0).max(8);
    let mut lines = vec![String::new()];
    if !names.is_empty() && !flag("casewise") && !flag("detail") {
        let row = |name: &str, start: &str, end: &str, obs: &str, gaps: &str| {
            format!("{name:>12} | {start:>w$}  {end:>w$}  {obs:>8}  {gaps:>8}")
        };
        lines.push("Gap summary report".to_string());
        lines.push(row("Variable", "Start", "End", "Obs", "Gaps"));
        lines.push("-".repeat(2 * w + 37));
        for (report, name) in reports.iter().zip(names) {
            let counts = [report.n_obs, report.gaps.len()].map(|count| count.to_string());
            let (start, end) = (period(report.start), period(report.end));
            lines.push(row(name, &start, &end, &counts[0], &counts[1]));
        }
        return lines;
    }
    // An empty text without a panel variable.
    let of_panel = |text: String| match panel.is_empty() {
        true => String::new(),
        false => text,
    };
    for (nth, report) in reports.iter().enumerate() {
        match flag("casewise") {
            true => lines.push(format!("Variables: {}", names.join(" "))),
            false => lines.extend(names.get(nth).map(|name| format!("Variable: {name}"))),
        }
        lines.push(of_panel(format!("Panel variable: {panel}\n")) + "Time variable: " + time);
        lines.push("-".repeat(w + 18));
        lines.push(format!("Starting period = {:>w$}", period(report.start)));
        lines.push(format!("Ending period   = {:>w$}", period(report.end)));
        lines.push(format!("Number of obs   = {:>w$}", report.n_obs));
        let mut gaps = format!("Number of gaps  = {:>w$}", report.gaps.len());
        if !report.gaps.is_empty() && !flag("panel") {
            gaps += &of_panel(" (includes panel changes)".to_string());
        }
        lines.push(gaps);
        if !flag("detail") || report.gaps.is_empty() {
            continue;
        }
        let row = |places: &str, id: &str, [start, end, count]: [&str; 3]| {
            let id = of_panel(format!("{id:>12}  "));
            format!("{places:>12} | {id}{start:>w$}  {end:>w$}  {count:>8}")
        };
        lines.push("\nGap report".to_string());
        lines.push(row("Observations", panel, ["Start", "End", "N. obs"]));
        for gap in &report.gaps {
            let count = gap[5].to_string().replace("NaN", ".");
            let cells = [&period(gap[3]), &period(gap[4]), &count];
            lines.push(row(
                &gap_places(gap),
                &gap[2].to_string(),
                cells.map(String::as_str),
            ));
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`prais_variance`] one term after the other, for `robust`, `hc2`, `hc3` and clusters.
    fn plain_variance(
        vce: &PraisVce,
        x: &[Vec<f64>],
        fit: &PraisFit,
        clusters: Option<&[usize]>,
    ) -> Vec<f64> {
        let (n, k) = (fit.residuals.len(), x.len());
        let groups = clusters.map_or(n, |c| c.iter().max().map_or(0, |m| m + 1));
        let mut scores = vec![vec![0.0; k]; groups];
        for i in 0..n {
            let z = |a: usize| -> f64 { (0..k).map(|c| fit.inverse[a * k + c] * x[c][i]).sum() };
            let z: Vec<f64> = (0..k).map(z).collect();
            let free = 1.0 - (0..k).map(|c| z[c] * x[c][i]).sum::<f64>();
            let u = match vce {
                PraisVce::Hc2 | PraisVce::Hc3 if free <= 1e-12 => 0.0,
                PraisVce::Hc2 => fit.residuals[i] / free.sqrt(),
                PraisVce::Hc3 => fit.residuals[i] / free,
                _ => fit.residuals[i],
            };
            let score = &mut scores[clusters.map_or(i, |c| c[i])];
            (0..k).for_each(|a| score[a] += u * z[a]);
        }
        let rank = fit.kept.iter().filter(|k| **k).count();
        let (nf, freedom, g) = (n as f64, (n - rank) as f64, groups as f64);
        let factor = match vce {
            PraisVce::Hc2 | PraisVce::Hc3 => 1.0,
            PraisVce::Cluster(_) => g / (g - 1.0) * (nf - 1.0) / freedom,
            _ => nf / freedom,
        };
        let mut v = vec![0.0; k * k];
        for row in &scores {
            for (at, v) in v.iter_mut().enumerate() {
                *v += factor * row[at / k] * row[at % k];
            }
        }
        v
    }

    /// Two groups of four vectors, each of which is a sum of the three others of its group if `within`
    /// is 1/3. `between` is the product of any two vectors of different groups.
    fn two_groups(within: f64, between: f64) -> Vec<f64> {
        let cell = |a: usize, b: usize| match (a == b, a % 2 == b % 2) {
            (true, _) => 1.0,
            (_, true) => -within,
            (_, false) => between,
        };
        (0..64).map(|at| cell(at / 8, at % 8)).collect()
    }

    #[test]
    fn products_with_a_negative_eigenvalue_are_not_clear() {
        assert!(has_clear_shares(&two_groups(0.3, 0.0), 8, 100));
        assert!(!has_clear_shares(&two_groups(1.0 / 3.0, 0.0), 8, 100));
        // The eigenvalues `d` and `-d`, whose reciprocals cancel on the diagonal of the inverse.
        for power in 1..=16 {
            let d = 0.1_f64.powi(power);
            let cross = two_groups(1.0 / 3.0, d / 4.0);
            assert!(!has_clear_shares(&cross, 8, 100), "{d}");
        }
    }

    #[test]
    fn clear_shares_have_a_bound_from_below() {
        let mut state = 5_u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as f64 / (1_u64 << 30) as f64 - 1.0
        };
        let mut n_clear = 0;
        for round in 0..400 {
            let k = 2 + round % 7;
            // Between independent vectors and a matrix that no vectors have.
            let share = f64::from(round as u32 % 5) / 4.0;
            let mut cross = vec![1.0; k * k];
            for a in 0..k {
                for b in 0..a {
                    let cell = share * draw();
                    cross[a * k + b] = cell;
                    cross[b * k + a] = cell;
                }
            }
            let least = sym_eigen(&cross, k).0.into_iter().fold(f64::MAX, f64::min);
            let is_clear = has_clear_shares(&cross, k, 100);
            n_clear += usize::from(is_clear);
            assert_eq!(is_clear, least > 1e-6, "round {round}: {least}");
        }
        assert!((100..350).contains(&n_clear), "{n_clear}");
    }

    #[test]
    fn products_have_the_bits_of_plain_sums() {
        // Below, at and above the size from which they are added up in blocks.
        for (n, k) in [(0, 3), (20, 3), (100, 10), (101, 10), (300, 40)] {
            let value = |at: usize| ((at * 7919) % 1_013) as f64 / 17.0 - 29.0;
            let column = |j: usize| (0..n).map(|i| value(i * k + j)).collect();
            let columns: Vec<Vec<f64>> = (0..k).map(column).collect();
            let cross = cross_products(&columns);
            for (at, cell) in cross.iter().enumerate() {
                let plain = dot(&columns[at / k], &columns[at % k]);
                assert_eq!(cell.to_bits(), plain.to_bits(), "{n} {k}");
            }
        }
    }

    #[test]
    fn variances_of_prais_have_the_bits_of_plain_sums() {
        let value = |at: usize| ((at * 7919) % 1_013) as f64 / 17.0 - 29.0;
        // The levels of a factor with gaps, a variable and a constant.
        for (n, levels) in [(9, 1), (60, 7), (300, 40)] {
            let level =
                |level: usize| (0..n).map(move |i| f64::from(u8::from(i % levels == level)));
            let mut x: Vec<Vec<f64>> = vec![(0..n).map(value).collect()];
            x.extend((1..levels).map(|at| level(at).collect()));
            x.push(vec![1.0; n]);
            let y: Vec<f64> = (0..n).map(|i| value(3 * i + 1)).collect();
            let fit = prais_ols(&x, &y, None);
            let ids: Vec<usize> = (0..n).map(|i| i * 5 / n).collect();
            for vce in [
                PraisVce::Robust,
                PraisVce::Hc2,
                PraisVce::Hc3,
                PraisVce::Cluster(String::new()),
            ] {
                let clusters = matches!(vce, PraisVce::Cluster(_)).then_some(&ids[..]);
                let bits = |v: Vec<f64>| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(prais_variance(&vce, &x, &fit, 1.0, clusters)),
                    bits(plain_variance(&vce, &x, &fit, clusters)),
                    "{n} {vce:?}"
                );
            }
        }
    }
}
