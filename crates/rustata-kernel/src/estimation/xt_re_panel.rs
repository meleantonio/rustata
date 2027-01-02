//! `xttobit` and `xtologit`, `xtlogit, re` and `xtprobit, re`: tobit, ordered and binary regression
//! with a normal random effect for every panel.
//!
//! Gauss-Hermite quadrature integrates the effect out. Every rule named "black-box" was measured on
//! Stata 19.5 with synthetic data.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::commands::{extract_if_in, split_options};
use crate::dataset::StataDataset;
use crate::dataset::ts_ops::with_ts_columns;
use crate::estimation::censor_limits::outcome_range;
use crate::estimation::count_censored::{compute_vce, try_replay_cmd, wald_model_test};
use crate::estimation::discrete::categorize;
use crate::estimation::factor::{BaseSpec, FactorAtom, FittedComponent, InteractionTerm};
use crate::estimation::heavy_math::{
    aux_column_spec, gauss_hermite_normal_log, ln_norm_cdf, ln_norm_cdf_inv_mills_and_deriv,
    resolve_single_var, weighted_ols,
};
use crate::estimation::ml_common::{
    MlDerivs, MlFit, MlProblem, ModelData, ModelDataSpec, VceSpec, abbrev, build_model_data,
    chi2_tail, cluster_groups, embed, fmt_value, gather_x, is_ignorable_ml_option, kept_values,
    parse_iterate, parse_vce, put, put_macros, row_matrix, sym_invsym_pivoted,
};
use crate::estimation::panel_sums::{Cells, Outers, PanelShares, add_rows_by_node, same_bits};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink, is_level_option,
    parse_level_option,
};
use crate::estimation::row_lls::{Link, PanelRows};
use crate::estimation::sample::{SampleRoleSpec, WeightKind};
use crate::estimation::xtreg::{XtModel, float_matrix, resolve_panel_time, valid_panel_time};
use crate::estimation::zero_inflated::{
    DEFAULT_STOP, Stop, main_levels, maximize, named_base, number, refuse_other_forms,
    screen_by_size, typed_number,
};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::session::{CancelToken, SessionError, StataSession, format_macro_number};

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// Where an outcome stands: at the lower limit, between the limits, or at the upper one.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Lower,
    Inside,
    Upper,
}

/// The outcome of an observation.
#[derive(Clone, Copy)]
enum Outcome {
    /// The value, or the limit it stands at.
    Tobit(f64, Side),
    /// The number of the category, from 0.
    Ordered(usize),
}

/// Derivatives of the log likelihood of an observation by the index and at most two other
/// parameters, which stand `at` these places.
struct Point {
    at: [Option<usize>; 2],
    first: [f64; 3],
    second: [[f64; 3]; 3],
}

impl Point {
    /// Only the index counts.
    fn alone(first: f64, second: f64) -> Self {
        Self {
            at: [None; 2],
            first: [first, 0.0, 0.0],
            second: [[second, 0.0, 0.0], [0.0; 3], [0.0; 3]],
        }
    }
}

/// The parameters are the coefficients, then `sigma_u` and `sigma_e` for `xttobit`, the cutpoints and
/// the variance of the effect for `xtologit`, or the log of that variance for a binary outcome.
struct PanelMl<'a> {
    x: &'a [f64],
    px: usize,
    y: Vec<Outcome>,
    off: &'a [f64],
    /// Number of cutpoints, 0 for all but `xtologit`.
    cuts: usize,
    /// The link of a binary outcome, and 1 or -1 for each row in place of `y`.
    binary: Option<(Link, Vec<f64>)>,
    /// The weight of each panel, if there are weights.
    weight: Option<&'a [f64]>,
    /// The rows of each panel.
    panels: &'a [Vec<usize>],
    /// The nodes for a standard normal effect, and the logs of their weights.
    nodes: (Vec<f64>, Vec<f64>),
    /// The nodes follow mean and variance of the effect given the outcomes (`mvaghermite`).
    adaptive: bool,
    /// Black-box: for `vce(robust)` and `vce(cluster)`, an outcome further away than 6 (`probit`) or
    /// 18 (`logit`) counts as if it were there. Likely outcomes have no limit.
    near: bool,
    shares: PanelShares,
    state: Mutex<State>,
}

/// Parameters, whether the nodes followed the panels, and where they came to.
type Settled = (Vec<f64>, bool, Vec<[f64; 2]>);

/// The mean second derivatives of a row by the index, at most two other parameters and the effect,
/// and which the others are.
type RowSeconds = ([[f64; 4]; 4], [Option<usize>; 2]);

/// What the optimizer has come to.
struct State {
    /// Mean and spread of the nodes of each panel after the last step.
    at: Vec<[f64; 2]>,
    /// The log likelihood there, and whether the nodes stay for good: at their places (`true`), or
    /// in units of `sigma_u`.
    last: (f64, Option<bool>),
    /// Where [`PanelMl::settle`] has put the nodes for the last two parameters since that step: the
    /// optimizer goes on from one of these.
    settled: [Option<Settled>; 2],
}

impl Default for State {
    fn default() -> Self {
        Self {
            at: Vec::new(),
            last: (f64::NAN, None),
            settled: [None, None],
        }
    }
}

/// What [`PanelMl::evaluate`] adds up for some panels, one after the other.
#[derive(Default)]
struct PanelParts {
    ll: Vec<f64>,
    rows: Vec<RowSeconds>,
    /// The nodes, their weights, and the deviations of their gradients from the mean.
    v: Vec<f64>,
    weight: Vec<f64>,
    dev: Vec<f64>,
    mean: Vec<f64>,
}

/// The nodes of a panel, their posterior weights, its log likelihood, and the mean and spread of the
/// effect given the outcomes.
struct Integral {
    ll: f64,
    /// The least log likelihood of the panel at a node.
    least: f64,
    v: Vec<f64>,
    weight: Vec<f64>,
    next: [f64; 2],
}

fn logistic(t: f64) -> f64 {
    1.0 / (1.0 + (-t).exp())
}

impl PanelMl<'_> {
    /// The place of `sigma_u`, or of the variance.
    fn effect(&self) -> usize {
        self.px + self.cuts
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The log likelihood of a panel with a binary outcome for each of the `effects`, and the first two
    /// derivatives of its rows by the index if there is room for them in `derivs`.
    fn binary_rows(
        &self,
        panel: usize,
        eta: &[f64],
        effects: &[f64],
        mut derivs: Option<[&mut [f64]; 2]>,
    ) -> Option<Vec<f64>> {
        let (link, signs) = self.binary.as_ref()?;
        let of = |all: &[f64]| -> Vec<f64> { self.panels[panel].iter().map(|&i| all[i]).collect() };
        let rows = PanelRows {
            link: *link,
            signs: &of(signs),
            index: &of(eta),
        };
        let mut sums = vec![0.0; effects.len()];
        match &mut derivs {
            Some([d1, d2]) => rows.add_lls_with_derivs(effects, &mut sums, [d1, d2]),
            None => rows.add_lls(effects, &mut sums),
        }
        if self.near {
            let far = match link {
                Link::Logit => 18.0,
                Link::Probit => 6.0,
            };
            let n = rows.signs.len();
            for (node, (sum, effect)) in sums.iter_mut().zip(effects).enumerate() {
                let index = rows.signs.iter().zip(rows.index);
                let at = index.map(|(sign, eta)| sign * (eta + effect));
                if at.clone().all(|t| t >= -far) {
                    continue;
                }
                let cut = at.zip(rows.signs).map(|(t, sign)| sign * t.max(-far));
                let rows = PanelRows {
                    index: &cut.collect::<Vec<f64>>(),
                    ..rows
                };
                let (none, sum) = ([0.0], std::slice::from_mut(sum));
                sum[0] = 0.0;
                match &mut derivs {
                    Some([d1, d2]) => {
                        let own = node * n..(node + 1) * n;
                        let own = [&mut d1[own.clone()], &mut d2[own]];
                        rows.add_lls_with_derivs(&none, sum, own);
                    }
                    None => rows.add_lls(&none, sum),
                }
            }
        }
        Some(sums)
    }

    /// Whether the nodes stay for good, see [`State::last`].
    fn still(&self) -> Option<bool> {
        self.state().last.1
    }

    fn sigma_u(&self, b: &[f64]) -> f64 {
        match self.cuts {
            _ if self.binary.is_some() => (0.5 * b[self.effect()]).exp(),
            // Black-box: the optimizer may cross 0.
            0 => b[self.effect()].abs(),
            _ => b[self.effect()].sqrt(),
        }
    }

    /// The probability of category `k` at index `eta`, and the distances of the index to its limits.
    fn category(&self, k: usize, eta: f64, b: &[f64]) -> (f64, f64, f64) {
        let cuts = &b[self.px..][..self.cuts];
        let upper = cuts.get(k).map_or(f64::INFINITY, |cut| cut - eta);
        let lower = k
            .checked_sub(1)
            .map_or(f64::NEG_INFINITY, |k| cuts[k] - eta);
        let p = match lower > 0.0 {
            true => logistic(-lower) - logistic(-upper),
            false => logistic(upper) - logistic(lower),
        };
        (p, upper, lower)
    }

    fn loglik_at(&self, i: usize, eta: f64, b: &[f64]) -> f64 {
        match self.y[i] {
            Outcome::Ordered(k) => self.category(k, eta, b).0.ln(),
            Outcome::Tobit(y, side) => {
                let sigma = b[self.px + 1];
                let z = (y - eta) / sigma;
                match side {
                    Side::Inside => -0.5 * z * z - sigma.ln() - LN_SQRT_2PI,
                    Side::Lower => ln_norm_cdf(z),
                    Side::Upper => ln_norm_cdf(-z),
                }
            }
        }
    }

    fn point(&self, i: usize, eta: f64, b: &[f64]) -> Point {
        match self.y[i] {
            Outcome::Ordered(k) => {
                let (p, upper, lower) = self.category(k, eta, b);
                // The density at a limit, and its slope.
                let at = |t: f64| {
                    let f = logistic(t) * logistic(-t);
                    (f / p, f * (1.0 - 2.0 * logistic(t)) / p)
                };
                let ((fu, du), (fl, dl)) = (at(upper), at(lower));
                let first = [fl - fu, fu, -fl];
                let mut second = [[du - dl, -du, dl], [-du, du, 0.0], [dl, 0.0, -dl]];
                for (row, a) in second.iter_mut().zip(first) {
                    row.iter_mut().zip(first).for_each(|(h, b)| *h -= a * b);
                }
                let cuts = [(k < self.cuts).then_some(k), k.checked_sub(1)];
                let at = cuts.map(|k| Some(self.px + k?));
                Point { at, first, second }
            }
            Outcome::Tobit(y, side) => {
                let sigma = b[self.px + 1];
                let z = (y - eta) / sigma;
                // By `z`, and what else depends on `sigma`.
                let (d, dd, own) = match side {
                    Side::Inside => (-z, -1.0, 1.0),
                    Side::Lower => {
                        let (_, mills, slope) = ln_norm_cdf_inv_mills_and_deriv(z);
                        (mills, slope, 0.0)
                    }
                    Side::Upper => {
                        let (_, mills, slope) = ln_norm_cdf_inv_mills_and_deriv(-z);
                        (-mills, slope, 0.0)
                    }
                };
                let square = sigma * sigma;
                let cross = (dd * z + d) / square;
                let twice = (dd * z * z + 2.0 * d * z + own) / square;
                Point {
                    at: [Some(self.px + 1), None],
                    first: [-d / sigma, -(d * z + own) / sigma, 0.0],
                    second: [[dd / square, cross, 0.0], [cross, twice, 0.0], [0.0; 3]],
                }
            }
        }
    }

    /// The indices without the effect.
    fn indices(&self, b: &[f64]) -> Vec<f64> {
        let index = |(i, off): (usize, &f64)| {
            let row = self.x[i * self.px..][..self.px].iter();
            off + row.zip(b).map(|(x, b)| x * b).sum::<f64>()
        };
        self.off.iter().enumerate().map(index).collect()
    }

    /// Black-box: all but `xtologit` keep the nodes of the effect where they are when `sigma_u` changes, so
    /// that only their density does, unless that of `xttobit` is next to 0. `xtologit` keeps the
    /// nodes of the standardized effect.
    fn density(&self, b: &[f64]) -> bool {
        let moves = self.cuts > 0 || !self.adaptive || self.still() == Some(false);
        !moves && (self.binary.is_some() || self.sigma_u(b) > 5e-6)
    }

    fn integrate(&self, panel: usize, eta: &[f64], b: &[f64], [mean, sd]: [f64; 2]) -> Integral {
        let (z, ln_w) = &self.nodes;
        let sigma_u = self.sigma_u(b);
        let v: Vec<f64> = z.iter().map(|z| mean + sd * z).collect();
        let effects: Vec<f64> = v.iter().map(|v| sigma_u * v).collect();
        let at = |u: &f64| {
            let given = |&i: &usize| self.loglik_at(i, eta[i] + u, b);
            self.panels[panel].iter().map(given).sum()
        };
        let lls = self.binary_rows(panel, eta, &effects, None);
        let lls: Vec<f64> = lls.unwrap_or_else(|| effects.iter().map(at).collect());
        let node = |(((v, z), ln_w), ll): (((&f64, &f64), &f64), &f64)| {
            ln_w + f64::ln(sd) + 0.5 * (z * z - v * v) + ll
        };
        let nodes = v.iter().zip(z).zip(ln_w).zip(&lls);
        let mut weight: Vec<f64> = nodes.map(node).collect();
        let most = weight.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        weight.iter_mut().for_each(|t| *t = (*t - most).exp());
        let total: f64 = weight.iter().sum();
        weight.iter_mut().for_each(|t| *t /= total);
        let average =
            |f: &dyn Fn(f64) -> f64| -> f64 { v.iter().zip(&weight).map(|(v, w)| w * f(*v)).sum() };
        let mean = average(&|v| v);
        // A single node with all the weight says only that the others are too far away.
        let least = if self.binary.is_some() { 0.01 } else { 0.3 };
        let spread = average(&|v| (v - mean).powi(2)).sqrt().max(least * sd);
        Integral {
            ll: most + total.ln(),
            least: lls.iter().copied().fold(f64::INFINITY, f64::min),
            v,
            weight,
            next: [mean, spread],
        }
    }

    /// Where the nodes of a panel come to from `at`.
    ///
    /// Black-box: they stop when neither mean nor spread changes by more than a `share`, 2^-17 for
    /// the likelihood.
    fn settle_panel(
        &self,
        panel: usize,
        (eta, b): (&[f64], &[f64]),
        mut at: [f64; 2],
        share: f64,
    ) -> [f64; 2] {
        let mut before = [f64::NAN; 2];
        for pass in 1..=1000 {
            let next = self.integrate(panel, eta, b, at).next;
            let near =
                |(new, old): (&f64, &f64)| (new - old).abs() <= old.abs() * share + 1e-14 * at[1];
            let settled = next.iter().zip(&at).all(near);
            // They may also jump to and fro between two places.
            let cycle = pass % 2 == 0 && same_bits(&next, &before);
            (before, at) = (at, next);
            if settled || cycle || !next.iter().all(|t| t.is_finite()) {
                break;
            }
        }
        at
    }

    /// Where the nodes of the panels stand, for the standardized effect.
    ///
    /// Black-box: they `follow` mean and spread of the effect given the outcomes, at most 1000 times.
    /// `xtologit` goes on from the last step with all panels at a time until the log likelihood
    /// settles, and keeps the nodes while the optimizer looks for the length of a step. The others
    /// start at 0 and 1, in units of the effect, and every panel stops for itself; once a step has
    /// changed the likelihood by less than `1e-6`, the nodes stay for good.
    fn settle(&self, eta: &[f64], b: &[f64], follow: bool) -> Vec<[f64; 2]> {
        let (restart, unit, density) = (self.cuts == 0, self.sigma_u(b), self.density(b));
        let mut at = {
            let state = self.state();
            for (known, same, at) in state.settled.iter().flatten() {
                if same_bits(known, b) && *same == follow {
                    return at.clone();
                }
            }
            match self.adaptive {
                true if restart && follow => vec![[0.0, unit.recip().min(20.0)]; self.panels.len()],
                true if !state.at.is_empty() => {
                    let unit = if density { unit } else { 1.0 };
                    state.at.iter().map(|at| at.map(|t| t / unit)).collect()
                }
                _ => vec![[0.0, 1.0]; self.panels.len()],
            }
        };
        let (moves, mut before) = (self.adaptive && follow, [f64::NAN; 2]);
        if moves && restart {
            let share = f64::powi(2.0, -17);
            let own = |panel: usize| Some(self.settle_panel(panel, (eta, b), at[panel], share));
            at = self.shares.map(own).unwrap_or_default();
        }
        let passes = if moves && !restart { 1000 } else { 0 };
        for pass in 1..=passes {
            let mut ll = 0.0;
            let own = |panel: usize| {
                let integral = self.integrate(panel, eta, b, at[panel]);
                Some((integral.ll, integral.next))
            };
            let all = self.shares.map(own).unwrap_or_default();
            for (at, (own, next)) in at.iter_mut().zip(all) {
                ll += own;
                *at = next;
            }
            let settled = (ll - before[1]).abs() < 1e-8 * (1.0 + before[1].abs());
            // They may also jump to and fro between two places.
            let cycle = pass % 2 == 0 && (ll - before[0]).abs() <= 1e-14 * ll.abs();
            if settled || cycle || !ll.is_finite() {
                break;
            }
            before = [before[1], ll];
        }
        let settled = &mut self.state().settled;
        settled.swap(0, 1);
        settled[1] = Some((b.to_vec(), follow, at.clone()));
        at
    }

    /// The nodes for `vce(robust)` and `vce(cluster)` of a binary outcome, or `None` if those of a
    /// panel can come to rest at more than one place.
    ///
    /// Black-box: they settle completely. With an effect so large that the last nodes of the fit
    /// lead elsewhere than the usual start, no start has given the variance of Stata.
    fn sandwich_places(&self, b: &[f64]) -> Option<Vec<[f64; 2]>> {
        if !self.adaptive {
            return Some(vec![[0.0, 1.0]; self.panels.len()]);
        }
        let (eta, unit) = (self.indices(b), self.sigma_u(b));
        let last = self.state().at.clone();
        let own = |panel: usize| {
            let settle = |at| self.settle_panel(panel, (&eta, b), at, f64::powi(2.0, -24));
            let at = settle([0.0, unit.recip().min(20.0)]);
            let other = settle(last[panel].map(|t| t / unit));
            let apart = at.iter().zip(&other).map(|(a, b)| (a - b).abs());
            Some((at, apart.fold(0.0, f64::max) > 1e-3 * at[1]))
        };
        let all = self.shares.map(own)?;
        let alone = |(at, apart): ([f64; 2], bool)| (!apart).then_some(at);
        all.into_iter().map(alone).collect()
    }

    /// The log likelihood without weights if the nodes stand at `places`.
    fn loglik_from(&self, b: &[f64], places: &[[f64; 2]]) -> f64 {
        let eta = self.indices(b);
        let own = |panel: usize| Some(self.integrate(panel, &eta, b, places[panel]).ll);
        self.shares.map(own).unwrap_or_default().into_iter().sum()
    }

    /// Whether the likelihood of every panel is a normal number at each of its nodes, which stand at
    /// `places`: not below 2.2e-308. See [`fit_binary`].
    fn all_normal(&self, b: &[f64], places: &[[f64; 2]]) -> bool {
        let eta = self.indices(b);
        let own =
            |panel: usize| Some(self.integrate(panel, &eta, b, places[panel]).least >= -708.0);
        (self.shares.map(own)).is_some_and(|panels| panels.into_iter().all(|normal| normal))
    }

    /// The derivatives, and the scores of each panel.
    fn evaluate(&self, b: &[f64]) -> (MlDerivs, Vec<f64>) {
        self.evaluate_for(b, None)
    }

    /// The same, or what `vce(robust)` and `vce(cluster)` of a binary outcome are made of, from the
    /// nodes of [`Self::sandwich_places`]. These stay where they are for the standardized effect.
    fn evaluate_for(&self, b: &[f64], places: Option<Vec<[f64; 2]>>) -> (MlDerivs, Vec<f64>) {
        let sandwich = places.is_some();
        let (p, px, u, eta) = (b.len(), self.px, self.effect(), self.indices(b));
        let (sigma_u, density) = (self.sigma_u(b), self.density(b) && !sandwich);
        let (mut ll, mut grad, mut neg_h) = (0.0, vec![0.0; p], vec![0.0; p * p]);
        let mut scores = Vec::with_capacity(self.panels.len() * p);
        let places = places.unwrap_or_else(|| self.settle(&eta, b, self.still().is_none()));
        let nq = self.nodes.0.len();
        let own = |panel: usize, parts: &mut PanelParts, by_index: &mut Vec<f64>| {
            let rows = &self.panels[panel];
            let integral = self.integrate(panel, &eta, b, places[panel]);
            let Integral {
                v,
                mut weight,
                mut ll,
                ..
            } = integral;
            let seconds = parts.rows.len();
            // By Louis: the mean second derivatives given the outcomes, plus the variance of the first.
            let (first, first_mean) = (parts.dev.len(), parts.mean.len());
            parts.dev.resize(first + nq * p, 0.0);
            parts.mean.resize(first_mean + p, 0.0);
            let dev = &mut parts.dev[first..];
            by_index.resize(nq * rows.len(), 0.0);
            let known = if self.binary.is_some() {
                nq * rows.len()
            } else {
                0
            };
            let (mut d1, mut d2) = (vec![0.0; known], vec![0.0; known]);
            let effects: Vec<f64> = v.iter().map(|v| sigma_u * v).collect();
            self.binary_rows(panel, &eta, &effects, Some([&mut d1, &mut d2]));
            for (k, &i) in rows.iter().enumerate() {
                let (mut mean, mut at) = ([[0.0; 4]; 4], [None; 2]);
                let nodes = v.iter().zip(&weight).zip(dev.chunks_exact_mut(p));
                for (node, ((v, w), score)) in nodes.enumerate() {
                    let point = match d1.get(node * rows.len() + k) {
                        Some(d1) => Point::alone(*d1, d2[node * rows.len() + k]),
                        None => self.point(i, eta[i] + effects[node], b),
                    };
                    at = point.at;
                    let by_u = if density { 0.0 } else { *v };
                    let [d, others @ ..] = point.first;
                    by_index[node * rows.len() + k] = d;
                    score[u] += d * by_u;
                    for (at, d) in at.into_iter().zip(others) {
                        at.into_iter().for_each(|at| score[at] += d);
                    }
                    for (mean, second) in mean.iter_mut().zip(&point.second) {
                        for (mean, h) in mean.iter_mut().zip(second) {
                            *mean += w * h;
                        }
                        mean[3] += w * second[0] * by_u;
                    }
                    mean[3][3] += w * point.second[0][0] * by_u * by_u;
                }
                (0..3).for_each(|c| mean[3][c] = mean[c][3]);
                parts.rows.push((mean, at));
            }
            add_rows_by_node(dev, p, by_index, (self.x, px), rows);
            if density {
                for (v, score) in v.iter().zip(dev.chunks_exact_mut(p)) {
                    score[u] = (v * v - 1.0) / sigma_u;
                }
            }
            let mean = &mut parts.mean[first_mean..];
            for (score, w) in dev.chunks_exact(p).zip(&weight) {
                mean.iter_mut().zip(score).for_each(|(m, s)| *m += w * s);
            }
            for score in dev.chunks_exact_mut(p) {
                score.iter_mut().zip(&*mean).for_each(|(s, m)| *s -= m);
            }
            if let Some(scale) = self.weight.map(|weight| weight[panel]) {
                let rows = parts.rows[seconds..].iter_mut();
                let cells = rows.flat_map(|(mean, _)| mean.iter_mut().flatten());
                cells
                    .chain(mean)
                    .chain(&mut weight)
                    .for_each(|t| *t *= scale);
                ll *= scale;
            }
            parts.ll.push(ll);
            parts.v.extend(v);
            parts.weight.extend(weight);
        };
        let mut panels = self.panels.iter();
        let _ = self.shares.for_each_group(
            |share| {
                let (mut parts, mut by_index) = (PanelParts::default(), Vec::new());
                share.for_each(|panel| own(panel, &mut parts, &mut by_index));
                Some(parts)
            },
            |group| {
                // The cells of two coefficients are added up at the end, all others here.
                let mut terms = Outers::new(self.shares.threads(), px, p, Cells::All);
                for part in &group {
                    let mut seconds = part.rows.iter();
                    let nodes = part.v.chunks_exact(nq).zip(part.weight.chunks_exact(nq));
                    let panels = nodes.zip(part.dev.chunks_exact(nq * p)).zip(&mut panels);
                    for ((((v, weight), dev), rows), own) in panels.zip(&part.ll) {
                        ll += own;
                        for (&i, (mean, at)) in rows.iter().zip(&mut seconds) {
                            let row = &self.x[i * px..][..px];
                            terms.push(&mut neg_h, -mean[0][0], row);
                            let others = [at[0], at[1], Some(u)];
                            for (a, scale) in row.iter().enumerate() {
                                for (at, h) in others.into_iter().zip(&mean[0][1..]) {
                                    at.into_iter().for_each(|at| neg_h[a * p + at] -= scale * h);
                                }
                            }
                            for (a, mean) in others.into_iter().zip(&mean[1..]) {
                                let Some(a) = a else { continue };
                                let out = &mut neg_h[a * p..][..p];
                                let cells = out.iter_mut().zip(row);
                                cells.for_each(|(out, x)| *out -= mean[0] * x);
                                for (at, h) in others.into_iter().zip(&mean[1..]) {
                                    at.into_iter().for_each(|at| out[at] -= h);
                                }
                            }
                        }
                        if density {
                            for (v, w) in v.iter().zip(weight) {
                                neg_h[u * (p + 1)] -= w * (1.0 - 3.0 * v * v) / (sigma_u * sigma_u);
                            }
                        }
                        for (score, w) in dev.chunks_exact(p).zip(weight) {
                            terms.push(&mut neg_h, -w, score);
                            for (a, row) in neg_h.chunks_exact_mut(p).enumerate() {
                                let from = if a < px { px } else { 0 };
                                let (scale, cells) = (w * score[a], row[from..].iter_mut());
                                cells.zip(&score[from..]).for_each(|(h, s)| *h -= scale * s);
                            }
                        }
                    }
                    for mean in part.mean.chunks_exact(p) {
                        grad.iter_mut().zip(mean).for_each(|(g, m)| *g += m);
                    }
                    scores.extend(&part.mean);
                }
                terms.finish(&mut neg_h);
            },
        );
        let unit = if density { sigma_u } else { 1.0 };
        let places = places.into_iter().map(|at| at.map(|t| t * unit));
        let places = places.collect();
        let (last, still) = self.state().last;
        // Places are kept only where the likelihood is concave: Stata does not look, and then it can
        // end at a likelihood that is not possible.
        let concave = !density || self.binary.is_some() || neg_h[u * (p + 1)] > 0.0;
        let settled = (ll - last).abs() < 1e-6 * ll.abs() && concave;
        let still = still.or((self.cuts == 0 && settled).then_some(density));
        *self.state() = State {
            at: places,
            last: (ll, still),
            ..State::default()
        };
        // From `sigma_u` to the parameter: the log of its square, its square, or itself with a sign.
        let slope = match self.cuts {
            _ if self.binary.is_some() => 0.5 * sigma_u,
            0 => b[u].signum(),
            _ => 0.5 / sigma_u,
        };
        for a in 0..p {
            neg_h[u * p + a] *= slope;
            neg_h[a * p + u] *= slope;
        }
        if self.cuts > 0 {
            neg_h[u * (p + 1)] += 2.0 * slope.powi(3) * grad[u];
        } else if self.binary.is_some() {
            // Black-box: with the opposite sign in the sandwich.
            let sign = if sandwich { -1.0 } else { 1.0 };
            neg_h[u * (p + 1)] -= sign * 0.5 * slope * grad[u];
        }
        grad[u] *= slope;
        scores[u..].iter_mut().step_by(p).for_each(|s| *s *= slope);
        if self.cuts > 0 && b[u] < 1e-24 {
            // All digits of the derivatives are lost here: the likelihood falls from 0 on.
            for a in 0..p {
                (neg_h[u * p + a], neg_h[a * p + u]) = (0.0, 0.0);
            }
            (neg_h[u * (p + 1)], grad[u]) = (1.0 / b[u], 0.0);
            scores[u..].iter_mut().step_by(p).for_each(|s| *s = 0.0);
        }
        (MlDerivs { ll, grad, neg_h }, scores)
    }
}

impl MlProblem for PanelMl<'_> {
    fn dim(&self) -> usize {
        self.px
            + self.cuts
            + if self.cuts == 0 && self.binary.is_none() {
                2
            } else {
                1
            }
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        // `sigma_e`, or the variance of the effect.
        if self.binary.is_none() && b[self.px + self.cuts.max(1)] <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let eta = self.indices(b);
        let follow = self.cuts == 0 && self.still().is_none();
        let places = self.settle(&eta, b, follow);
        let own = |panel: usize| {
            let ll = self.integrate(panel, &eta, b, places[panel]).ll;
            Some(ll * self.weight.map_or(1.0, |weight| weight[panel]))
        };
        let ll: f64 = self.shares.map(own).into_iter().flatten().sum();
        if ll.is_nan() { f64::NEG_INFINITY } else { ll }
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        self.evaluate(b).0
    }
}

/// The rows of `xtlogit, re` or `xtprobit, re`.
pub(crate) struct BinaryPanels<'a> {
    pub(crate) x: &'a [f64],
    pub(crate) px: usize,
    pub(crate) y: &'a [f64],
    pub(crate) off: &'a [f64],
    pub(crate) link: Link,
    /// The rows of each panel, and its weight.
    pub(crate) panels: &'a [Vec<usize>],
    pub(crate) weight: Option<&'a [f64]>,
}

/// Read `word(arg)` into `stop` if it says how the optimizer goes on or when it stops. -1 leaves the
/// default, and `qtolerance()` is only checked.
pub(crate) fn stop_option(
    stop: &mut Stop,
    word: &str,
    arg: Option<&str>,
) -> Result<bool, SessionError> {
    let mut other = 0.0;
    let limits = [
        ("qtolerance", 4, &mut other),
        ("tolerance", 3, &mut stop.tol),
        ("ltolerance", 4, &mut stop.ltol),
        ("nrtolerance", 5, &mut stop.nrtol),
        ("gtolerance", 4, &mut stop.gtol),
    ];
    for (name, least, limit) in limits {
        if abbrev(word, name, least) {
            let invalid = || SessionError::runtime(198, format!("{name}() invalid"));
            if let Some(value) = number(name, arg.ok_or_else(invalid)?.trim())? {
                *limit = value;
            }
            return Ok(true);
        }
    }
    let (difficult, never) = (
        abbrev(word, "difficult", 3),
        abbrev(word, "nonrtolerance", 7),
    );
    if !difficult && !never {
        return Ok(false);
    }
    if arg.is_some() {
        return Err(SessionError::option_not_allowed(word));
    }
    if difficult {
        stop.hybrid = true;
    } else {
        stop.nrtol = f64::INFINITY;
    }
    Ok(true)
}

/// What `vce(robust)` and `vce(cluster)` are made of: the information and the scores of the panels.
type Sandwich = (MlDerivs, Vec<f64>);

/// Fit a binary outcome with a normal effect for every panel, by quadrature with `points` nodes that
/// follow mean and variance of the effect if they are `adaptive`. The parameters are the
/// coefficients, from `pooled` on, and the log of the variance.
pub(crate) fn fit_binary(
    data: &BinaryPanels<'_>,
    pooled: &[f64],
    (points, adaptive): (usize, bool),
    stop: Stop,
    robust: bool,
    threads: usize,
    cancel: &CancelToken,
) -> Result<(MlFit, Option<Sandwich>), SessionError> {
    let sign = |y: &f64| if *y != 0.0 { 1.0 } else { -1.0 };
    let mut problem = PanelMl {
        x: data.x,
        px: data.px,
        y: Vec::new(),
        off: data.off,
        cuts: 0,
        binary: Some((data.link, data.y.iter().map(sign).collect())),
        weight: data.weight,
        panels: data.panels,
        nodes: gauss_hermite_normal_log(points),
        adaptive: false,
        near: false,
        shares: PanelShares::new(threads, data.panels.iter().map(Vec::len), points, |rows| {
            18 * rows + points * (data.px + 4)
        }),
        state: Mutex::default(),
    };
    // Black-box (`iterate(0)`): a share of the variance of .1, .2, and so on to .7, for as long as
    // the likelihood grows, with nodes that do not adapt.
    let at = |tenth: u8| {
        let mut start = pooled.to_vec();
        start.push((f64::from(tenth) / f64::from(10 - tenth)).ln());
        let ll = problem.loglik(&start);
        (start, ll)
    };
    let (mut start, mut best) = at(1);
    for tenth in 2..=7 {
        cancel.check()?;
        let (next, ll) = at(tenth);
        if ll <= best {
            break;
        }
        (start, best) = (next, ll);
    }
    problem.adaptive = adaptive;
    problem.state = Mutex::default();
    let (fit, _) = maximize(&problem, start, stop, cancel)?;
    if !robust {
        return Ok((fit, None));
    }
    // Black-box, measured on 1,900 fits: as long as the likelihood of each panel at each node is a
    // normal number (above `exp(-708)`), Stata's variance is this one to 1e-13. Below, it holds
    // rounding noise: 1e-4 of it or so, or many times the variance in some long panels with large
    // effects. So an effect with a `lnsig2u` above 2 (4 if no panel has more than 8 rows) needs these
    // normal numbers, and is 4 at most: the maximum itself is uncertain beyond. Nodes that do not adapt
    // or 30 of them have no limit. The nodes of each panel must have one place,
    // change the likelihood by no more than .5, and leave a bread that is positive definite. With odd
    // `points`, the likelihood of an effect next to zero holds a constant that the other nodes do not
    // have. There, rounding takes the diagonal of the bread, too, and a coefficient without a maximum
    // is left out of the information of the fit as well.
    let effect = fit.b[fit.b.len() - 1];
    let short = data.panels.iter().all(|rows| rows.len() <= 8);
    let small = !adaptive || points >= 30 || effect <= if short { 4.0 } else { 2.0 };
    problem.near = true;
    let places = problem.sandwich_places(&fit.b);
    // The likelihood itself is smaller than what `near` leaves of it.
    problem.near = false;
    let places =
        places.filter(|places| small || (effect <= 4.0 && problem.all_normal(&fit.b, places)));
    let ll = places.as_ref().map(|at| problem.loglik_from(&fit.b, at));
    problem.near = true;
    let parts = places.map(|places| problem.evaluate_for(&fit.b, Some(places)));
    let sound = |(at, _): &Sandwich| {
        let p = fit.b.len();
        let [bread, own] = [at, &fit.derivs].map(|at| sym_invsym_pivoted(&at.neg_h, p).0);
        let open = |k: usize| bread[k] == 0.0 && own[k] != 0.0 && at.neg_h[k].abs() > 1e-6;
        let moved = effect > 0.0 && ll.is_none_or(|ll| (ll - fit.derivs.ll).abs() > 0.5);
        !moved && !(0..p).any(|k| open(k * (p + 1)))
    };
    let text = "vce(robust) and vce(cluster) are not supported for this fit: the random effects are too large, or their quadrature is not stable enough, for a reliable variance";
    let parts = parts.filter(sound);
    let parts = parts.ok_or_else(|| SessionError::runtime(498, text))?;
    Ok((fit, Some(parts)))
}

/// What the options ask for.
struct Options {
    /// `ll` and `ul`: a limit and how it was typed, or (`None`) the least or largest outcome.
    limits: [Option<Option<(f64, String)>>; 2],
    points: usize,
    adaptive: bool,
    offset: Option<String>,
    constant: bool,
    vce: VceSpec,
    panel: Option<String>,
    stop: Stop,
    /// `iterate()` is given: `e(rc)` is 0 if the fit does not converge.
    limited: bool,
    level: f64,
    display: DisplayOptions,
}

impl Options {
    fn read(session: &StataSession, name: &str, raw: &str) -> Result<Self, SessionError> {
        let tobit = name == "xttobit";
        let mut out = Self {
            limits: [None, None],
            points: 12,
            adaptive: true,
            offset: None,
            constant: true,
            vce: VceSpec::Oim,
            panel: None,
            stop: DEFAULT_STOP,
            limited: false,
            level: DEFAULT_CONFIDENCE_LEVEL,
            display: DisplayOptions::default(),
        };
        for OptionToken {
            name: option, arg, ..
        } in split_option_tokens(raw)
        {
            let lower = option.to_ascii_lowercase();
            let arg = arg.as_deref().map(str::trim);
            if stop_option(&mut out.stop, &lower, arg)? {
                continue;
            }
            let refused = || SessionError::runtime(198, format!("option {option} not allowed"));
            let deferred = || SessionError::not_implemented(format!("{name} with {option}"));
            let number = || {
                let number = arg.and_then(typed_number).filter(|v| *v >= 0.0);
                number.ok_or_else(|| SessionError::runtime(198, format!("{option}() invalid")))
            };
            match (lower.as_str(), arg) {
                ("ll" | "ul", _) if tobit => {
                    let limit = |raw: &str| match raw {
                        // Black-box: that is no limit.
                        "." if lower == "ul" => Ok((f64::INFINITY, raw.to_string())),
                        "." => Err(refused()),
                        _ => match typed_number(raw) {
                            Some(limit) => Ok((limit, raw.to_string())),
                            None => Err(deferred()),
                        },
                    };
                    let given = &mut out.limits[usize::from(lower == "ul")];
                    if given.is_some() {
                        return Err(refused());
                    }
                    *given = Some(arg.map(limit).transpose()?);
                }
                ("re" | "tobit", None) if tobit => {}
                ("or", None) if !tobit => out.display.eform = true,
                // Black-box: these change nothing.
                ("eform", None) | ("i", Some(_)) if !tobit => {}
                (word, Some(_)) if abbrev(word, "intpoints", 4) || tobit && word == "quad" => {
                    let least = if tobit { 4.0 } else { 2.0 };
                    let points = number()?;
                    // Stata's nodes take another way there.
                    if matches!(points, 2.0 | 3.0) && !tobit {
                        return Err(deferred());
                    }
                    if points.fract() != 0.0 || !(least..=195.0).contains(&points) {
                        let text = format!("intpoints() must be between {least} and 195");
                        return Err(SessionError::runtime(198, text));
                    }
                    out.points = points as usize;
                }
                (word, Some(method)) if abbrev(word, "intmethod", 4) => {
                    let method = method.to_ascii_lowercase();
                    out.adaptive = abbrev(&method, "mvaghermite", 2);
                    if tobit && abbrev(&method, "aghermite", 2) {
                        return Err(deferred());
                    }
                    if !out.adaptive && !abbrev(&method, "ghermite", 2) {
                        return Err(refused());
                    }
                }
                (word, Some(var)) if abbrev(word, "offset", 3) => {
                    out.offset = Some(resolve_single_var(session, var));
                }
                (word, None) if tobit && abbrev(word, "noconstant", 5) => out.constant = false,
                ("i", Some(var)) => out.panel = Some(var.to_string()),
                ("vce", Some(raw)) => {
                    out.vce = parse_vce(raw)?;
                    match out.vce {
                        VceSpec::Oim => {}
                        VceSpec::Robust | VceSpec::Cluster(_) if !tobit => {}
                        _ => return Err(refused()),
                    }
                }
                (word, _) if abbrev(word, "iterate", 4) => {
                    (out.stop.iterate, out.limited) = (parse_iterate(arg)?, true);
                }
                (word, Some("nr")) if abbrev(word, "technique", 4) => {}
                (word, Some(_)) if abbrev(word, "technique", 4) => return Err(deferred()),
                (word, _) if is_level_option(word) => out.level = parse_level_option(arg)?,
                ("nolrtest", _) => return Err(refused()),
                (word, _) if abbrev(word, "noheader", 3) => return Err(refused()),
                ("noskip" | "lrmodel" | "collinear" | "startgrid", None)
                | ("from" | "constraints", Some(_)) => return Err(deferred()),
                ("nogroup", None) if !tobit => {}
                ("vsquish" | "nolstretch" | "lstretch" | "shownrtolerance" | "dots", None) => {}
                (word, _) if is_ignorable_ml_option(word) => {}
                _ => return Err(refused()),
            }
        }
        Ok(out)
    }
}

/// Refuse the lists for which Stata estimates other columns.
///
/// Black-box: an `o.` mark also changes other terms with this variable. `xtologit` has a base that
/// is not in a list like `2.f 3.f`, and it leaves out a cell of several bases like `1.f#0.g`.
fn refuse_lists(name: &str, data: &ModelData, dataset: &StataDataset) -> Result<(), SessionError> {
    use FactorAtom::{Continuous, Factor, SingleLevel};
    let (terms, spec) = (&data.parsed_rhs.terms, &data.expanded.spec);
    // Fine in the only term of its only variable (`o.x`, `io(2 3).f`). `1b.f` counts as omitted too.
    let marked = |InteractionTerm { atoms, .. }: &InteractionTerm| {
        let own = |a: &FactorAtom| a.var_name() == atoms[0].var_name();
        let alike = |a: &FactorAtom| a.is_factor() && own(a);
        let users = terms.iter().filter(|term| term.atoms.iter().any(own));
        let shared = users.count() > 1 || !atoms[1..].iter().all(alike);
        let omitted = |a: &FactorAtom| {
            matches!(a, Continuous { omitted, .. } | Factor { omitted, .. }
                | SingleLevel { base: false, omitted, .. } if *omitted)
        };
        shared && atoms.iter().any(omitted)
    };
    let at_base = |atom: &FactorAtom| match (atom, named_base(terms, atom.var_name())) {
        (SingleLevel { level, .. }, Some(BaseSpec::Level(base))) => base == *level,
        (SingleLevel { var, level, .. }, None) => spec.factor_levels[var].first() == Some(level),
        _ => true,
    };
    // A cell of bases, or a level that may be the base since `fvset`.
    let based = |InteractionTerm { atoms, .. }: &InteractionTerm| {
        let mut levels = atoms.iter().filter(|a| matches!(a, SingleLevel { .. }));
        levels.clone().count() > 1 && atoms.iter().all(at_base)
            || levels.any(|a| dataset.characteristic(a.var_name(), "_fv_base").is_some())
    };
    // No factor should be listed as a whole and by single level.
    let mains = main_levels(&data.parsed_rhs);
    let whole = |InteractionTerm { atoms, .. }: &InteractionTerm| {
        let lone = atoms.len() == 1 && matches!(atoms[0], Factor { .. });
        lone && mains.contains_key(atoms[0].var_name())
    };
    let open = |var: &str| named_base(terms, var).is_none();
    let listed = mains.iter().any(|(var, all)| all.len() > 1 && open(var));
    let baseless = listed || terms.iter().any(based);
    if terms.iter().any(|term| marked(term) || whole(term)) || name == "xtologit" && baseless {
        let text = format!("{name} with these levels or marks (write i.x, or 1b.x 2.x)");
        return Err(SessionError::not_implemented(text));
    }
    refuse_other_forms(name, &data.parsed_rhs, dataset, &data.sample, spec)
}

/// Execute `xttobit` or `xtologit depvar [indepvars] [if] [in] [, options]`.
pub(crate) fn exec_xt_re_panel(
    session: &mut StataSession,
    name: &'static str,
    rest: &str,
) -> Result<(), SessionError> {
    let (keys, mut moved) = (session.dataset().sort_keys().to_vec(), None);
    let result = with_ts_columns(session, true, |s| fit(s, name, rest, &mut moved));
    if let Some(moved) = moved {
        let mut back: Vec<usize> = (0..moved.len()).collect();
        back.sort_unstable_by_key(|&row| moved[row]);
        session.dataset_mut().permute_rows(&back)?;
    }
    session.dataset_mut().set_sort_keys(keys);
    result
}

/// Fit the model. `moved` is the order in which the rows are left, if they had to be sorted.
fn fit(
    session: &mut StataSession,
    name: &'static str,
    rest: &str,
    moved: &mut Option<Vec<usize>>,
) -> Result<(), SessionError> {
    let tobit = name == "xttobit";
    let (main, raw) = split_options(rest);
    let options = Options::read(session, name, raw)?;
    if try_replay_cmd(session, name, main, options.level, options.display)? {
        return Ok(());
    }
    use WeightKind::{Frequency, Importance, Probability};
    let deferred = &[Importance, Frequency, Probability][..if tobit { 1 } else { 3 }];
    let build = |session: &mut StataSession, extra_any: &[String]| {
        let spec = ModelDataSpec {
            eq_is_depvar: true,
            // Black-box: the regressors of `xtologit` are screened beside a constant.
            include_constant: options.constant,
            extra_numeric: options.offset.as_slice(),
            extra_any,
            allowed_weights: &[],
            deferred_weights: deferred,
            has_depvar: true,
        };
        build_model_data(session, main, &spec)
    };
    // Black-box: `i()` declares the panels from then on, also if the fit fails, but not if there is
    // an error in the terms.
    let given = options.panel.as_deref().filter(|var| !var.is_empty());
    if given.is_some() || !tobit {
        match with_ts_columns(session, true, |session| build(session, &[])) {
            Err(error) if error.rc() != 2000 => return Err(error),
            _ => {}
        }
    }
    let ds = session.dataset();
    let time = ds.ts_var().or_else(|| ds.tis_var()).map(str::to_string);
    // Without `i()`, `be` only reads the settings.
    let (panel, _) = resolve_panel_time(session, given, XtModel::Be)?;
    // Black-box: `xttobit, i()` and `xtologit` sort the data before they read `in 1/60` and `_n`,
    // by whole times that may repeat. A group of `by` is a range of rows here, so they have to stay.
    let sorts = (given.is_some() || !tobit) && session.row_restriction().is_none();
    let whole = |time: &String| valid_panel_time(session.dataset(), &panel, time, 0.0);
    if let Some(time) = time.filter(|time| sorts && whole(time)) {
        let ds = session.dataset_mut();
        let keys = vec![panel.clone(), time];
        let at: Vec<usize> = keys
            .iter()
            .filter_map(|key| ds.variable_index(key))
            .collect();
        *moved = ds.sort_order_for_keys(&at, 0, ds.n_obs());
        if let Some(order) = moved {
            ds.permute_rows(order)?;
        }
        ds.set_sort_keys(keys);
    }
    let clustvar = match &options.vce {
        VceSpec::Cluster(var) => var,
        _ => &panel,
    };
    let mut data = build(session, &[panel.clone(), clustvar.clone()])?;
    if tobit {
        // Black-box: a time variable that does not fit the panels is cleared, also without `i()`.
        resolve_panel_time(session, Some(&panel), XtModel::Be)?;
    }
    let (n, y) = (data.sample.n_kept(), &data.y);
    let rows: Vec<usize> = (0..n).collect();
    refuse_lists(name, &data, session.dataset())?;
    let mut kept = screen_by_size(&mut data.expanded, &rows, &data.w);
    if !tobit {
        kept.pop();
    }
    let x = gather_x(&data.expanded, &rows, &kept);
    if !tobit {
        // Black-box: `xtologit` leaves out a variable that is listed twice.
        let spec = &mut data.expanded.spec;
        // Black-box: beside an offset there is a constant, which is 0.
        spec.include_constant = options.offset.is_some();
        if !spec.include_constant {
            spec.columns.pop();
        }
        let twice = |c: &usize| spec.columns[*c].is_duplicate;
        let once: Vec<usize> = (0..spec.columns.len()).filter(|c| !twice(c)).collect();
        let place = |c: &usize| once.partition_point(|at| at < c);
        kept = kept.iter().map(place).collect();
        spec.columns.retain(|c| !c.is_duplicate);
    }
    let (panel_ids, n_g) = cluster_groups(session, &panel, &data.sample, &rows)?;
    let mut panels = vec![Vec::new(); n_g];
    rows.iter().for_each(|&i| panels[panel_ids[i]].push(i));
    let off = match &options.offset {
        Some(var) => kept_values(session, var, &data.sample)?,
        None => vec![0.0; n],
    };

    let fail = |code, text: &str| Err(SessionError::runtime(code, text));
    let alone = data.parsed_rhs.terms.is_empty();
    if alone && !options.constant {
        return fail(100, "varlist required");
    }
    // Black-box: a lag of the outcome or a copy with another name is let through.
    let regressors = data.parsed_rhs.referenced_variables();
    if !tobit && regressors.contains(&data.depvar) {
        return fail(198, "the outcome is also a regressor");
    }
    if tobit && n < options.points {
        return fail(198, "fewer observations than integration points");
    }
    let (cats, category) = categorize(y);
    let mut limits = [f64::NEG_INFINITY, f64::INFINITY];
    let mut ends = [None, None];
    if options.limits.contains(&Some(None)) {
        // Black-box: rows without a regressor are not in the fit, but they count here.
        let (_, if_expr, in_range) = extract_if_in(main)?;
        let mut needed = vec![data.depvar.clone()];
        needed.extend(options.offset.clone());
        let spec = SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: needed,
            required_any_type_vars: vec![panel.clone(), clustvar.clone()],
            weight: None,
        };
        ends = outcome_range(session, &data.depvar, &spec)?.map(Some);
    }
    for (limit, (given, own)) in limits.iter_mut().zip(options.limits.iter().zip(&ends)) {
        if let Some(given) = given {
            let own = || own.as_ref().and_then(|text| text.parse().ok());
            *limit = given
                .as_ref()
                .map(|typed| typed.0)
                .or_else(own)
                .unwrap_or(*limit);
        }
    }
    let [lower, upper] = limits;
    let outcome = |i: usize| match y[i] {
        _ if !tobit => Outcome::Ordered(category[i]),
        y if y <= lower => Outcome::Tobit(lower, Side::Lower),
        y if y >= upper => Outcome::Tobit(upper, Side::Upper),
        y => Outcome::Tobit(y, Side::Inside),
    };
    let count = |side: Side| {
        let at = |i: &usize| matches!(outcome(*i), Outcome::Tobit(_, own) if own == side);
        rows.iter().filter(|i| at(i)).count()
    };
    let censored = [count(Side::Lower), count(Side::Inside), count(Side::Upper)];
    if tobit && lower >= upper {
        return fail(504, "matrix has missing values");
    }
    if tobit && censored[1] == 0 {
        let text = "no uncensored observations";
        return Err(match censored.contains(&n) {
            true => SessionError::runtime(2000, text),
            // Stata fits it, though nothing in the data tells the scale.
            false => SessionError::not_implemented(format!("xttobit with {text}")),
        });
    }
    if tobit && n_g < 2 {
        return fail(198, "there must be more than one panel");
    }
    if !tobit && cats.len() == 1 {
        return fail(148, "outcome does not vary");
    }

    let (px, cuts) = (kept.len(), if tobit { 0 } else { cats.len() - 1 });
    let cancel = session.cancel_token().clone();
    let threads = session.processors();
    let model = |points: usize, adaptive: bool, limited: bool| PanelMl {
        x: &x,
        px,
        y: rows
            .iter()
            .map(|&i| match outcome(i) {
                Outcome::Tobit(..) if !limited => Outcome::Tobit(y[i], Side::Inside),
                own => own,
            })
            .collect(),
        off: &off,
        cuts,
        binary: None,
        weight: None,
        panels: &panels,
        nodes: gauss_hermite_normal_log(points),
        adaptive,
        near: false,
        shares: PanelShares::new(
            threads,
            panels.iter().map(Vec::len),
            points,
            // The gradient at a node has the coefficients and the other parameters.
            |rows| 18 * rows + points * (px + cuts + 4),
        ),
        state: Mutex::default(),
    };
    // A single node at 0 is the model without panel effects.
    let pooled = model(1, false, true);
    let u = pooled.effect();
    let (pooled, start) = if tobit {
        let least_squares = |off: &[f64]| {
            let net: Vec<f64> = y.iter().zip(off).map(|(y, off)| y - off).collect();
            let mut b = weighted_ols(&x, &net, &data.w, n, px)
                .ok_or_else(|| SessionError::runtime(1400, "initial values not feasible"))?;
            let residual = |i: &usize| {
                let fit = x[i * px..][..px].iter().zip(&b);
                (net[*i] - fit.map(|(x, b)| x * b).sum::<f64>()).powi(2)
            };
            let sigma = (rows.iter().map(residual).sum::<f64>() / n as f64).sqrt();
            b.extend([0.0, sigma]);
            Ok::<_, SessionError>(b)
        };
        let pooled = maximize(&pooled, least_squares(&off)?, DEFAULT_STOP, &cancel)?.0;
        // Black-box: `xtreg, mle` of the outcome gives the starting values, without the offset. It
        // finds no effect if the likelihood falls from 0 on.
        let nothing = vec![0.0; n];
        let mut linear = model(options.points, true, false);
        linear.off = &nothing;
        let mut b = least_squares(&nothing)?;
        let bend = linear.derivs(&b).neg_h;
        if bend[u * (u + 3)] < -1e-9 * bend[(u + 1) * (u + 3)] {
            b[u] = 0.5 * b[u + 1];
            linear.state().last = (f64::NAN, None);
            b = maximize(&linear, b, DEFAULT_STOP, &cancel)?.0.b;
        }
        (pooled, b)
    } else {
        let mut b = vec![0.0; px];
        let mut below = 0;
        for k in 0..cuts {
            below += category.iter().filter(|own| **own == k).count();
            b.push((below as f64 / (n - below) as f64).ln());
        }
        b.push(1.0);
        let pooled = maximize(&pooled, b, DEFAULT_STOP, &cancel)?.0;
        let start = pooled.b.clone();
        (pooled, start)
    };
    let ll_c = pooled.derivs.ll;
    let problem = model(options.points, options.adaptive, true);
    let (mut fit, log) = maximize(&problem, start, options.stop, &cancel)?;
    let density = problem.density(&fit.b);
    problem.state().last = (fit.derivs.ll, Some(density));
    if tobit && fit.b[u] < 0.0 {
        fit.b[u] = -fit.b[u];
        fit.derivs = problem.evaluate(&fit.b).0;
    }

    let (p, ll) = (fit.b.len(), fit.derivs.ll);
    let scores = problem.evaluate(&fit.b).1;
    let ones = vec![1.0; n_g];
    let (cluster_of, clusters): (Vec<usize>, _) = match &options.vce {
        VceSpec::Cluster(var) => {
            let (ids, g) = cluster_groups(session, var, &data.sample, &rows)?;
            let apart = |rows: &Vec<usize>| rows.iter().any(|&i| ids[i] != ids[rows[0]]);
            if panels.iter().any(apart) {
                let text = format!("panels are not nested within clusters ({var})");
                return Err(SessionError::runtime(498, text));
            }
            (panels.iter().map(|rows| ids[rows[0]]).collect(), g)
        }
        _ => ((0..n_g).collect(), n_g),
    };
    let robust = options.vce != VceSpec::Oim;
    let neg_h = &fit.derivs.neg_h;
    // Black-box: 0 for a parameter along which the likelihood is not concave.
    let v_model = sym_invsym_pivoted(neg_h, p).0;
    let v = match robust {
        false => v_model.clone(),
        true => {
            let (vce, clusters) = (VceSpec::Cluster(String::new()), (&cluster_of[..], clusters));
            let clusters = Some(clusters);
            compute_vce(neg_h, &scores, &ones, None, &vce, clusters, n_g as f64, p)?.0
        }
    };
    // Black-box: a parameter with a variance next to 0 does not count.
    let rank = sym_invsym_pivoted(&v, p).1;

    let mut design = data.expanded.spec;
    let kx = design.columns.len();
    let old = session.version_num() < 15.0;
    let slope = |c: &usize| design.columns[*c].components != [FittedComponent::Constant];
    let tested: Vec<usize> = kept.iter().copied().filter(slope).collect();
    let mut parameters: Vec<(String, &str)> = match tobit {
        true if old => vec![("sigma_u".into(), "_cons"), ("sigma_e".into(), "_cons")],
        true => vec![("/".into(), "sigma_u"), ("/".into(), "sigma_e")],
        false => (1..=cuts).map(|k| (format!("cut{k}"), "_cons")).collect(),
    };
    parameters.extend((!tobit).then(|| ("sigma2_u".to_string(), "_cons")));
    let aux = |(eq, name): &(String, &str)| aux_column_spec(eq, name);
    design.columns.extend(parameters.iter().map(aux));
    let k_total = design.columns.len();
    let columns: Vec<usize> = kept.into_iter().chain(kx..k_total).collect();
    let (b_full, v_full) = embed(&fit.b, &v, &columns, k_total);
    let stripes: Vec<_> = design.columns.iter().map(|c| c.stripe.clone()).collect();
    let mut test = wald_model_test(&b_full, &v_full, k_total, &tested, p, None);
    // Black-box: no test if the clusters are too few for the slopes, whatever the other parameters.
    if robust && test.1 < tested.len() as f64 {
        (test.0, test.2) = (f64::NAN, f64::NAN);
    }
    let (chi2, df_m, p_val) = test;
    let of = |flag: bool| f64::from(u8::from(flag));
    let constant_shown = options.constant && (tobit || options.offset.is_some() || alone);
    // Black-box: that is no error, but `e(rc)` tells it.
    let zero = of(!tobit && options.offset.is_some());
    let failed = !fit.converged && !options.limited;
    let sigma_u = problem.sigma_u(&fit.b);
    let sizes = || panels.iter().map(|rows| rows.len() as f64);
    let equations = usize::from(kx > 0) + parameters.len();
    let mut chi2_c = 2.0 * (ll - ll_c);
    let mut scalars = vec![
        ("rank", rank as f64),
        ("N", n as f64),
        ("ic", fit.iterations as f64),
        ("k", k_total as f64),
        ("k_eq", equations as f64),
        ("k_dv", if tobit { 2.0 } else { 1.0 }),
        ("k_eq_model", of(tobit || kx > 0)),
        ("k_autoCns", (k_total - p) as f64 - zero),
        ("noconstant", of(!constant_shown)),
        ("consonly", of(alone)),
        ("converged", of(fit.converged)),
        ("rc", if failed { 430.0 } else { 0.0 }),
        ("ll", ll),
        ("ll_c", ll_c),
        ("chi2", chi2),
        ("p", p_val),
        ("n_quad", options.points as f64),
        ("sigma_u", sigma_u),
        ("N_g", n_g as f64),
        ("g_min", sizes().fold(f64::INFINITY, f64::min)),
        ("g_avg", n as f64 / n_g as f64),
        ("g_max", sizes().fold(0.0, f64::max)),
    ];
    let mut extra_matrices = BTreeMap::from([("ilog".to_string(), row_matrix(&log))]);
    let (gradient, v_model) = embed(&fit.derivs.grad, &v_model, &columns, k_total);
    let mut gradient = row_matrix(&gradient);
    gradient.col_stripes.clone_from(&stripes);
    let mut macros = BTreeMap::new();
    let cmdline = format!("{name} {}", rest.trim());
    let singular = ["m-marquardt", "hybrid"][usize::from(options.stop.hybrid)];
    let criterion = ["log likelihood", "log pseudolikelihood"][usize::from(robust)];
    let method = ["ghermite", "mvaghermite"][usize::from(options.adaptive)];
    let kind = if tobit { "tobit" } else { "ordered logistic" };
    let title = format!("Random-effects {kind} regression");
    put_macros(
        &mut macros,
        &[
            ("cmdline", &cmdline),
            ("title", &title),
            ("depvar", &data.depvar),
            ("ivar", &panel),
            ("distrib", "Gaussian"),
            ("intmethod", method),
            ("vce", options.vce.stata_name()),
            ("chi2type", "Wald"),
            ("crittype", criterion),
            ("deriv_useminbound", "off"),
            ("singularHmethod", singular),
            ("technique", "nr"),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if let Some(var) = &options.offset {
        let names = [("offset1", var.as_str()), ("offset", var)];
        put_macros(&mut macros, &names[..if tobit { 1 } else { 2 }]);
    }
    if tobit {
        let sigma_e = fit.b[u + 1];
        // Black-box: the comparison is 0 without a panel effect.
        chi2_c = chi2_c.abs() * of(sigma_u >= 1e-5 * sigma_e);
        scalars.extend([
            ("df_m", df_m),
            ("sigma_e", sigma_e),
            ("rho", (sigma_u / sigma_u.hypot(sigma_e)).powi(2)),
            ("N_lc", censored[0] as f64),
            ("N_unc", censored[1] as f64),
            ("N_rc", censored[2] as f64),
        ]);
        let offered = "default XB Pr(passthru) E(passthru) YStar(passthru)";
        for (name, option, given, limit, open) in [
            ("limit_l", "llopt", &options.limits[0], lower, "-inf"),
            ("limit_u", "ulopt", &options.limits[1], upper, "+inf"),
        ] {
            let text = match &given {
                Some(Some((_, typed))) => typed.clone(),
                Some(None) => format_macro_number(limit),
                None => open.to_string(),
            };
            macros.insert(name.to_string(), text.clone());
            macros.extend(given.as_ref().map(|_| (option.to_string(), text)));
        }
        for (eq, _) in &mut gradient.col_stripes[..kx] {
            *eq = "eq1".to_string();
        }
        put_macros(
            &mut macros,
            &[
                ("cmd", name),
                ("predict", "xttobit_p"),
                ("marginsok", offered),
                ("chi2_ct", "LR"),
                ("k_aux", "2"),
                (
                    "diparm",
                    "sigma_u sigma_e, label(rho) func(@1^2/(@1^2+@2^2)) der( \
                     2*@1*(@2/(@1^2+@2^2))^2 -2*@2*(@1/(@1^2+@2^2))^2 ) ci(probit)",
                ),
                ("ml_method", "d2"),
                ("user", "xtintreg_d2"),
            ],
        );
    } else {
        chi2_c = chi2_c.max(0.0);
        // Black-box: there is a p-value only if the variance adds one to the rank.
        let rank_c = p - 1;
        let df_c = rank as f64 - rank_c as f64;
        let p_c = match (df_c, chi2_c) {
            (1.0, 0.0) => 1.0,
            (1.0, _) => 0.5 * chi2_tail(1.0, chi2_c),
            _ => f64::NAN,
        };
        scalars.extend([
            ("df_m", if kx == 0 { f64::NAN } else { df_m }),
            ("rank_c", rank_c as f64),
            ("df_c", df_c),
            ("p_c", p_c),
            ("k_cat", cats.len() as f64),
            ("k_aux", (cuts + 1) as f64),
        ]);
        extra_matrices.insert("cat".to_string(), row_matrix(&cats));
        let each = |cat: &f64| format!("predict(pr outcome({}))", fmt_value(*cat));
        let outcomes = cats.iter().map(each).collect::<Vec<_>>().join(" ");
        put_macros(
            &mut macros,
            &[
                ("cmd", "meglm"),
                ("cmd2", name),
                ("predict", "xtologit_p"),
                ("model", "ologit"),
                ("family", "ordinal"),
                ("link", "logit"),
                ("ivars", &panel),
                ("marginsok", "xb pr pu0"),
                ("marginsdefault", &outcomes),
                ("ml_method", "gf2"),
                ("user", "_gsem_eval_chol()"),
            ],
        );
    }
    extra_matrices.insert("gradient".to_string(), gradient);
    scalars.push(("chi2_c", chi2_c));
    if robust {
        scalars.push(("N_clust", clusters as f64));
        let own = [("vcetype", "Robust"), ("clustvar", clustvar)];
        put_macros(&mut macros, &own);
        let v_model = float_matrix(stripes.clone(), stripes.clone(), &v_model);
        extra_matrices.insert("V_modelbased".to_string(), v_model);
    }
    let mut posted = BTreeMap::new();
    let mut post = |(name, value)| put(&mut posted, name, value);
    scalars.into_iter().for_each(&mut post);
    let result = EstimationResult {
        cmd: name.to_string(),
        depvar: data.depvar.clone(),
        title,
        stripes,
        b: b_full,
        v: v_full,
        scalars: posted,
        macros,
        extra_matrices,
        esample: data.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Unsupported,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_owned_with_display(session, options.level, options.display)?;
    if failed {
        session.write_output_line("Warning: convergence not achieved.");
    }
    Ok(())
}
