//! Pure-Rust count, censored, interval, and truncated regression estimators:
//!
//! - `nbreg`: Negative binomial MLE (`dispersion(mean)` NB2 and `dispersion(constant)` NB1),
//!   `exposure()`, `offset()`, `irr`, `noconstant`, `[fw|pw|iw]`, `vce(oim|robust|cluster|opg)`.
//! - `gnbreg`: Generalized negative binomial MLE (`lnalpha(varlist)`).
//! - `ztp`: Zero-truncated Poisson MLE (`y > 0`).
//! - `tnbreg`: Left-truncated negative binomial MLE (`ll(#|varname)`, default `0`).
//! - `tobit`: Censored normal MLE (`ll[(#|varname)]`, `ul[(#|varname)]`), Stata 19.5
//!   `/var(e.<depvar>)` parameterization.
//! - `intreg`: Interval-censored normal MLE (`intreg depvar1 depvar2 [indepvars]`).
//! - `truncreg`: Truncated normal MLE (`ll(#|varname)`, `ul(#|varname)`).

use std::collections::BTreeMap;
use std::ops::Range;

use rustata_mata::vmath;
use statrs::function::gamma::ln_gamma;

use crate::commands::{extract_if_in, split_options};
use crate::dataset::ts_ops::{
    canonical_term, is_ts_column_name, materialize_ts_columns, with_ts_columns,
};
use crate::estimation::VceOptionBuilder;
use crate::estimation::censor_limits::{
    CensorLimits, LimitOption, TobitCensor, infeasible, outcome_range,
};
use crate::estimation::count_rows::{
    Column, Counts, MeanDispersion, NbDispersion, ln_positive, stirling_error,
};
use crate::estimation::count_tails::{Shape, above_limit, poisson_above_limit};
use crate::estimation::design_rows::{DesignRows, likelihood_threads};
use crate::estimation::factor::{
    expand_design_matrix, expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_vec;
use crate::estimation::heavy_math::{
    aux_column_spec, combine_designs, inv_mills, ln_gamma_diff, ln_norm_cdf,
    ln_norm_cdf_inv_mills_and_deriv, ln_reg_gamma_p, maximize_damped, norm_cdf, resolve_single_var,
    split_leading_tokens, weighted_ols,
};
use crate::estimation::mixed_effects::with_own_bases;
use crate::estimation::ml_common::{
    Bread, InverseInformation, MlDerivs, MlFit, MlProblem, ModelDataSpec, Technique, VceSpec,
    abbrev, build_model_data, chi2_tail, cluster_groups, effective_n, embed, f_tail, gather_x,
    is_ignorable_ml_option, kept_values, mirror_upper, parse_iterate, parse_vce, put, put_macros,
    put_weight_macros, rank_of_pivots, reject_blocks_for_groups, sandwich, screen_collinear,
    sym_invsym_pivoted, wald,
};
use crate::estimation::ml_constraints::{Restricted, is_constraints};
use crate::estimation::normal_rows::{Known, Normals, interval_moments, point};
use crate::estimation::ordered_products::Cells;
use crate::estimation::product_factor::{
    Decisions, Drift, doubt, reject_blocks, settle, settled, small_model,
};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink,
    abbreviated_display_option, is_level_option, parse_level_option,
};
use crate::estimation::row_blocks::{
    Block, FEW_SQUARES, IndexSums, ROWS, add_few_squares, add_index, add_up, in_row_order,
    index_derivs, index_of, index_scores, multiply, multiply_all, needs_scores, no_derivs,
    rows_before, sum_in_order, weigh,
};
use crate::estimation::sample::{
    SampleRoleSpec, WeightKind, build_estimation_sample, extract_weight_clause_with_default,
};
use crate::estimation::selection_multi::{
    MlCall, MlTolerances, maximize_along_ml, not_converged, or_from_elsewhere,
};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::session::{SessionError, StataSession};

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

// ---------------------------------------------------------------------------------------------
// Shared Poisson helper (comparison model for nbreg / starting values for nbreg, gnbreg, ztp)
// ---------------------------------------------------------------------------------------------

struct PoissonMl<'a> {
    x: &'a DesignRows<'a>,
    counts: &'a Counts<'a>,
    w: &'a [f64],
    off: &'a [f64],
    n: usize,
    p: usize,
}

impl PoissonMl<'_> {
    /// The mean in the first column of `out` and the log likelihood in the second, for as many rows
    /// as have one.
    fn rows(&self, b: &[f64], rows: Range<usize>, mu: &mut Column, ll: &mut Column) -> usize {
        let eta = index_of(self.x, b, self.off, &rows);
        self.counts.poisson(rows.clone(), &eta, mu, ll);
        rows_before(rows.len(), |k| eta[k] <= 700.0 && eta[k].is_finite())
    }
}

impl PoissonMl<'_> {
    /// Where Stata's Poisson models start (black-box Stata 19.5, `trace`): least squares of
    /// `y/mean(y) - offset`, then the constant moved so that the fitted total is right, then one
    /// Newton step, each only if it raises the likelihood of `model`. `entries` are those of `x`.
    fn start(&self, model: &dyn MlProblem, entries: &[f64], constant: bool) -> Vec<f64> {
        let y = self.counts.y;
        let total = weighted_sum(y.iter().copied(), self.w);
        let mean = total / self.w.iter().sum::<f64>();
        let shares: Vec<f64> = y.iter().zip(self.off).map(|(y, o)| y / mean - o).collect();
        let better = |next: Vec<f64>, b: Vec<f64>| {
            let gains = model.loglik(&next) > model.loglik(&b);
            if gains { next } else { b }
        };
        let level = |b: &[f64]| {
            let mut next = b.to_vec();
            if constant {
                let eta = self.x.dots_from(b);
                let fitted = (0..self.n).map(|i| eta(i, self.off[i]).exp());
                next[self.p - 1] += (total / weighted_sum(fitted, self.w)).ln();
            }
            next
        };
        let mut b = vec![0.0; self.p];
        if let Some(squares) = weighted_ols(entries, &shares, self.w, self.n, self.p) {
            let shifted = level(&squares);
            b = better(shifted, squares);
        }
        if !model.loglik(&b).is_finite() {
            return level(&vec![0.0; self.p]);
        }
        let here = self.derivs(&b);
        if let Some(inverse) = InverseInformation::of(&here.neg_h, self.p) {
            let step = inverse.times(&here.grad);
            let next = b.iter().zip(step).map(|(b, s)| b + s).collect();
            b = better(next, b);
        }
        b
    }
}

/// The sum of `v` with the weights `w`.
fn weighted_sum(v: impl Iterator<Item = f64>, w: &[f64]) -> f64 {
    v.zip(w).map(|(v, w)| v * w).sum()
}

impl MlProblem for PoissonMl<'_> {
    fn dim(&self) -> usize {
        self.p
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let compute = |rows: Range<usize>, [ll]: &mut Block<1>| {
            let good = self.rows(b, rows.clone(), &mut [0.0; ROWS], ll);
            multiply(ll, &self.w[rows]);
            good
        };
        sum_in_order(self.n, self.x.threads(), compute)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let compute = |rows: Range<usize>, terms: &mut Block<3>| {
            let [ll, slope, curve] = terms;
            let good = self.rows(b, rows.clone(), curve, ll);
            for ((slope, mu), y) in slope
                .iter_mut()
                .zip(&*curve)
                .zip(&self.counts.y[rows.clone()])
            {
                *slope = y - mu;
            }
            terms
                .iter_mut()
                .for_each(|v| multiply(v, &self.w[rows.clone()]));
            good
        };
        let mut sums = IndexSums::new(self.x, self.n, self.p, false);
        let all = in_row_order(
            self.n,
            self.x.threads(),
            compute,
            |rows, [ll, slope, curve]| {
                sums.add(rows, [ll, slope, &[], curve, &[], &[]]);
            },
        );
        if all { sums.finish() } else { sums.refused() }
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_poisson_quick(
    x: &DesignRows<'_>,
    counts: &Counts<'_>,
    w: &[f64],
    off: &[f64],
    n: usize,
    p: usize,
    has_cons: bool,
    cancel: &crate::session::CancelToken,
) -> Result<(Vec<f64>, f64), SessionError> {
    let prob = PoissonMl {
        x,
        counts,
        w,
        off,
        n,
        p,
    };
    if p == 0 {
        return Ok((Vec::new(), prob.loglik(&[])));
    }
    let mut b0 = vec![0.0; p];
    if has_cons {
        let wsum: f64 = w.iter().sum();
        let ysum: f64 = counts.y.iter().zip(w).map(|(yi, wi)| yi * wi).sum();
        let osum: f64 = off.iter().zip(w).map(|(oi, wi)| oi.exp() * wi).sum();
        if ysum > 0.0 && osum > 0.0 && wsum > 0.0 {
            b0[p - 1] = (ysum / osum).ln();
        }
    }
    let fit = maximize_damped(&prob, b0, 100, cancel)?;
    Ok((fit.b, fit.derivs.ll))
}

pub(crate) fn build_offset_vec(
    session: &StataSession,
    sample: &crate::estimation::sample::SampleIndexMap,
    offset: Option<&str>,
    exposure: Option<&str>,
) -> Result<(Vec<f64>, Option<String>), SessionError> {
    if let Some(exp_var) = exposure {
        let raw = kept_values(session, exp_var, sample)?;
        let mut out = Vec::with_capacity(raw.len());
        for &v in &raw {
            if !(v > 0.0 && v.is_finite()) {
                return Err(SessionError::runtime(
                    459,
                    format!("exposure({exp_var}) must be strictly positive"),
                ));
            }
            out.push(v.ln());
        }
        Ok((out, Some(format!("ln({exp_var})"))))
    } else if let Some(off_var) = offset {
        let raw = kept_values(session, off_var, sample)?;
        Ok((raw, Some(off_var.to_string())))
    } else {
        Ok((vec![0.0; sample.n_kept()], None))
    }
}

fn opg_variance_pivoted(
    p: usize,
    scores: &[f64],
    w: &[f64],
    weight_kind: Option<WeightKind>,
) -> (Vec<f64>, usize) {
    let is_fw = matches!(weight_kind, Some(WeightKind::Frequency));
    let mult = w.iter().map(|&w| if is_fw { w } else { w * w });
    let mult: Vec<f64> = mult.collect();
    let info = DesignRows::of(scores, w.len(), p, 1).xtx_by_rows(&mult);
    // Guard `invert_sym` against near-zero rounding-noise diagonals (e.g. zero-score constant
    // responses), matching `sym_invsym_pivoted`'s 1e-19 absolute sweep floor.
    const OPG_DIAG_ABS_TOL: f64 = 1e-19;
    let all_diag_above_tol = (0..p).all(|i| {
        let d = info[i * p + i];
        d.is_finite() && d > OPG_DIAG_ABS_TOL
    });
    if all_diag_above_tol && let Some(v) = Bread::of_information(&info, p) {
        (v.into_cells(), p)
    } else {
        sym_invsym_pivoted(&info, p)
    }
}

pub(crate) fn validate_ml_vce(vce: &VceSpec) -> Result<(), SessionError> {
    match vce {
        VceSpec::Oim | VceSpec::Opg | VceSpec::Robust | VceSpec::Cluster(_) => Ok(()),
        VceSpec::Unadjusted => Err(SessionError::runtime(
            198,
            "vce(unadjusted) not allowed for this estimator",
        )),
        VceSpec::Eim => Err(SessionError::runtime(
            198,
            "vce(eim) not allowed for this estimator",
        )),
        VceSpec::Hac { .. } => Err(SessionError::runtime(
            198,
            "vce(hac) not allowed for this estimator",
        )),
    }
}

/// Resolve an optional user-specified `vce()` against `weight_kind`:
/// - When `[pweight]` is used without explicit `vce()`, defaults to `VceSpec::Robust`.
/// - When `[pweight]` is combined with explicit `vce(oim)`, `vce(opg)`, or `vce(unadjusted)`,
///   rejects with `r(198)` instead of silently overriding.
pub(crate) fn resolve_ml_vce(
    vce_opt: Option<VceSpec>,
    weight_kind: Option<WeightKind>,
) -> Result<VceSpec, SessionError> {
    let explicit = vce_opt.is_some();
    let vce = match vce_opt {
        Some(v) => v,
        None => {
            if matches!(weight_kind, Some(WeightKind::Probability)) {
                VceSpec::Robust
            } else {
                VceSpec::Oim
            }
        }
    };
    validate_ml_vce(&vce)?;
    if explicit
        && matches!(weight_kind, Some(WeightKind::Probability))
        && matches!(vce, VceSpec::Oim | VceSpec::Opg | VceSpec::Unadjusted)
    {
        return Err(SessionError::runtime(
            198,
            format!("vce({}) not allowed with pweights", vce.stata_name()),
        ));
    }
    Ok(vce)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_vce(
    neg_h: &[f64],
    scores: &[f64],
    w: &[f64],
    weight_kind: Option<WeightKind>,
    vce: &VceSpec,
    clusters: Option<(&[usize], usize)>,
    n_eff: f64,
    p: usize,
) -> Result<(Vec<f64>, usize), SessionError> {
    validate_ml_vce(vce)?;
    let (bread, rank_h) = match Bread::of_information(neg_h, p) {
        Some(inv) => (inv, p),
        None => {
            let (inverse, rank) = sym_invsym_pivoted(neg_h, p);
            (inverse.into(), rank)
        }
    };
    match vce {
        VceSpec::Oim => Ok((bread.into_cells(), rank_h)),
        VceSpec::Opg => Ok(opg_variance_pivoted(p, scores, w, weight_kind)),
        VceSpec::Robust => {
            let v = sandwich(&bread, p, scores, w, weight_kind, None, n_eff);
            let rk = rank_of_pivots(&v, p);
            Ok((v, rk))
        }
        VceSpec::Cluster(_) => {
            let v = sandwich(&bread, p, scores, w, weight_kind, clusters, n_eff);
            let rk = rank_of_pivots(&v, p);
            Ok((v, rk))
        }
        VceSpec::Unadjusted | VceSpec::Eim | VceSpec::Hac { .. } => unreachable!(),
    }
}

/// Model Wald test matching Stata's cluster rank-deficiency rule:
/// with `N_clust` clusters and `p_free` free model parameters (`k_other = p_free - tested.len()`),
/// `V` has rank at most `rank_v = min(p_free, N_clust - 1)` and available model df
/// `avail_df = rank_v.saturating_sub(k_other)`. Whenever `avail_df < tested.len()`, Stata reports
/// `df_m = avail_df` and missing `chi2` / `p`.
pub(crate) fn wald_model_test(
    b_full: &[f64],
    v_full: &[f64],
    k_total: usize,
    tested: &[usize],
    p_free: usize,
    clusters: Option<(&[usize], usize)>,
) -> (f64, f64, f64) {
    if tested.is_empty() {
        return (f64::NAN, 0.0, f64::NAN);
    }
    if let Some((_, n_cl)) = clusters {
        let rank_v = p_free.min(n_cl.saturating_sub(1));
        let k_other = p_free.saturating_sub(tested.len());
        let avail_df = rank_v.saturating_sub(k_other);
        if avail_df < tested.len() {
            return (f64::NAN, avail_df as f64, f64::NAN);
        }
    }
    let (w_stat, w_df) = wald(b_full, v_full, k_total, tested);
    if w_df == 0 {
        return (f64::NAN, 0.0, f64::NAN);
    }
    let p_val = chi2_tail(w_df as f64, w_stat);
    (w_stat, w_df as f64, p_val)
}

pub(crate) fn try_replay_cmd(
    session: &mut StataSession,
    cmd: &str,
    main: &str,
    level: f64,
    display: DisplayOptions,
) -> Result<bool, SessionError> {
    if !main.trim().is_empty() {
        return Ok(false);
    }
    let Some(est) = session.active_estimation().cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    if est.cmd != cmd {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    est.publish_owned_with_display(session, level, display)?;
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// 1. nbreg — Negative binomial regression (mean / constant dispersion)
// ---------------------------------------------------------------------------------------------

struct NbregMl<'a> {
    disp: NbDispersion,
    x: &'a DesignRows<'a>,
    counts: &'a Counts<'a>,
    w: &'a [f64],
    off: &'a [f64],
    n: usize,
    px: usize,
}

impl NbregMl<'_> {
    /// The log likelihood of each row at `b`, with the derivatives if a block has six columns, and
    /// how many rows have one.
    fn rows<const K: usize>(
        &self,
        b: &[f64],
    ) -> impl Fn(Range<usize>, &mut Block<K>) -> usize + Sync {
        let theta = b[self.px];
        let mean = matches!(self.disp, NbDispersion::Mean)
            .then(|| self.counts.mean_dispersion(theta, K > 1));
        move |rows, terms| {
            let eta = index_of(self.x, b, self.off, &rows);
            match &mean {
                Some(mean) => mean.rows(rows.clone(), &eta, terms),
                None => {
                    (self.counts).constant_dispersion(rows.clone(), &eta, theta, terms);
                }
            }
            rows_before(rows.len(), |k| {
                (-500.0..=500.0).contains(&eta[k]) & terms[0][k].is_finite()
            })
        }
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        index_scores(self.x, self.n, self.px, self.rows::<6>(b))
    }

    /// Whether the likelihood is known at `theta`.
    fn is_inside(theta: f64) -> bool {
        (-60.0..=40.0).contains(&theta)
    }
}

impl MlProblem for NbregMl<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        if !Self::is_inside(b[self.px]) {
            return f64::NEG_INFINITY;
        }
        let rows = self.rows::<1>(b);
        sum_in_order(self.n, self.x.threads(), |own, terms| {
            let good = rows(own.clone(), terms);
            multiply(&mut terms[0], &self.w[own]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        if !Self::is_inside(b[self.px]) {
            return no_derivs(self.dim());
        }
        let rows = self.rows::<6>(b);
        index_derivs(self.x, self.n, self.px, |own, terms| {
            let good = rows(own.clone(), terms);
            weigh(&self.w[own], 2, terms);
            good
        })
    }
}

/// Fit NB starting dispersion `ln(alpha)` / `ln(delta)` via method-of-moments + 1D grid check.
fn init_nb_theta(prob: &NbregMl<'_>, b_pois: &[f64]) -> f64 {
    let mut best_th = -1.0;
    let mut best_ll = f64::NEG_INFINITY;
    let mut trial = b_pois.to_vec();
    trial.push(0.0);
    for &th in &[-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0] {
        trial[prob.px] = th;
        let ll = prob.loglik(&trial);
        if ll > best_ll {
            best_ll = ll;
            best_th = th;
        }
    }
    best_th
}

/// Fit `nbreg` the way Stata does, after the constant-only model; `None` as in [`maximize_nbreg`].
///
/// Black-box Stata 19.5 (`iterate(0)`, `e(ilog)`): the constant-only model starts from the constant
/// of the Poisson model and `ln(alpha) = 0`. The slopes start where two least-squares steps of a
/// Poisson model from that constant lead, the constant moved in between so that the fitted total is
/// right, and at zero with `[fweight]`s. The rest starts from the constant-only estimates, with
/// `b*mean(x)` taken off the constant.
fn fit_nbreg(
    prob: &NbregMl<'_>,
    fweights: bool,
    max_iter: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Option<(MlFit, MlFit)>, SessionError> {
    let NbregMl {
        x,
        counts,
        w,
        off,
        n,
        px,
        ..
    } = *prob;
    let last = px - 1;
    let total: f64 = counts.y.iter().zip(w).map(|(y, w)| y * w).sum();
    let exposure: f64 = off.iter().zip(w).map(|(off, w)| off.exp() * w).sum();
    let cons = (total / exposure).ln();
    let ones = vec![1.0; n];
    let prob0 = NbregMl {
        x: &DesignRows::all(&ones, n, 1).with_threads(x.threads()),
        px: 1,
        ..*prob
    };
    let Some(null) = maximize_nbreg(&prob0, vec![cons, 0.0], max_iter, cancel)? else {
        return Ok(None);
    };
    let poisson = PoissonMl {
        x,
        counts,
        w,
        off,
        n,
        p: px,
    };
    let mut b = vec![0.0; px];
    b[last] = cons;
    for round in 0..if fweights { 0 } else { 2 } {
        if round == 1 {
            b[last] -= (1.0 - poisson.derivs(&b).grad[last] / total).ln();
        }
        let MlDerivs { grad, neg_h, .. } = poisson.derivs(&b);
        let Some(inverse) = InverseInformation::of(&neg_h, px) else {
            return Ok(None);
        };
        let step = inverse.times(&grad);
        b.iter_mut().zip(&step).for_each(|(b, step)| *b += step);
    }
    let wsum: f64 = w.iter().sum();
    let mut weighted = vec![0.0; px];
    for (i, &w) in w.iter().enumerate() {
        x.add_row(i, w, 1.0, &mut weighted);
    }
    let moved = (0..last).map(|a| b[a] * weighted[a] / wsum);
    b[last] = null.b[0] - moved.sum::<f64>();
    b.push(null.b[1]);
    let full = maximize_nbreg(prob, b, max_iter, cancel)?;
    Ok(full.map(|full| (null, full)))
}

/// Newton's method from `b` the way `ml` runs it for `nbreg`, so that both `e(ic)` and the point
/// where it stops agree; `None` where the likelihood is not concave or `ln(alpha)` runs off to its
/// boundary.
///
/// Black-box Stata 19.5: a full Newton step that improves the likelihood is stretched by 1/8, 1/4,
/// 1/2, ... of itself for as long as that improves it further. The end is a relative change below
/// 1e-6 in the coefficients or 1e-7 in the likelihood, with `g*inv(H)*g'` below 1e-5.
fn maximize_nbreg(
    prob: &NbregMl<'_>,
    mut b: Vec<f64>,
    max_iter: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Option<MlFit>, SessionError> {
    let p = b.len();
    let _cells = small_model(p);
    let newton = |at: &MlDerivs| {
        let step = InverseInformation::of(&at.neg_h, p)?.times(&at.grad);
        let size: f64 = step.iter().zip(&at.grad).map(|(s, g)| s * g).sum();
        (size >= 0.0).then_some((step, size))
    };
    let mut cur = prob.derivs(&b);
    let Some((mut step, _)) = newton(&cur) else {
        return Ok(None);
    };
    let (mut iterations, mut converged) = (0, false);
    let mut decisions = Decisions::default();
    let mut drift = Drift::new(false);
    while iterations < max_iter && !converged {
        cancel.check()?;
        iterations += 1;
        let at = |scale: f64| -> Vec<f64> {
            let moved = b.iter().zip(&step).map(|(b, s)| b + scale * s);
            moved.collect()
        };
        let mut scale = 1.0;
        let mut ll = prob.loglik(&at(scale));
        while !decisions.is_no_loss(ll, cur.ll, 1e-13 * cur.ll.abs()) {
            scale /= 2.0;
            if scale < 1e-4 {
                return Ok(None);
            }
            ll = prob.loglik(&at(scale));
        }
        let mut more = 0.125;
        while scale >= 1.0 {
            let further = prob.loglik(&at(scale + more));
            if !decisions.is_gain(further, ll) {
                break;
            }
            ll = further;
            scale += more;
            more *= 2.0;
        }
        let next = at(scale);
        let changes = b.iter().zip(&next);
        let change = changes.fold(0.0, |most: f64, (b, c)| {
            most.max((c - b).abs() / (b.abs() + 1.0))
        });
        let last = cur.ll;
        let at_next = prob.derivs(&next);
        drift.step((&b, &cur.neg_h), (&next, &at_next.neg_h), scale);
        (b, cur) = (next, at_next);
        if b[p - 1] < -10.9 {
            // Close to no dispersion at all, where the likelihoods differ by rounding.
            doubt();
            settled()?;
        }
        let Some((next_step, size)) = newton(&cur).filter(|_| b[p - 1] > -11.0) else {
            return Ok(None);
        };
        step = next_step;
        let gain = (cur.ll - last).abs() / (last.abs() + 1.0);
        let is_at_most = |value, limit| decisions.is_below(value, limit) || value == limit;
        converged =
            (is_at_most(change, 1e-6) || is_at_most(gain, 1e-7)) && decisions.is_below(size, 1e-5);
        settled()?;
    }
    // Iterations ran out, and not because of a small `iterate()`.
    let gave_up = !converged && max_iter >= 300;
    Ok((!gave_up).then_some(MlFit {
        b,
        derivs: cur,
        converged,
        iterations,
    }))
}

/// Execute `nbreg depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_nbreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    settle(session, |session| {
        with_ts_columns(session, true, |session| exec_nbreg_inner(session, rest))
    })
}

fn exec_nbreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut disp = NbDispersion::Mean;
    let mut include_constant = true;
    let mut exposure: Option<String> = None;
    let mut offset: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();
    let (mut constraints, mut own_start) = (None, false);

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "dispersion", 1) {
            let val = arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            if abbrev(&val, "mean", 1) {
                disp = NbDispersion::Mean;
            } else if abbrev(&val, "constant", 1) {
                disp = NbDispersion::Constant;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("dispersion({val}) invalid"),
                ));
            }
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "exposure", 1) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("exposure() requires a variable"))?;
            exposure = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset = Some(resolve_single_var(session, v));
        } else if lower == "irr" && arg.is_none() {
            display.eform = true;
        } else if lower == "vce" {
            vce_builder.set_vce(parse_vce(arg.as_deref().unwrap_or(""))?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if is_constraints(&lower, arg.as_deref(), &mut constraints)? {
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) || lower == "from" || lower == "collinear" {
            // accepted display / optimization control
            own_start |= matches!(&lower[..], "from" | "collinear");
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_cmd(session, "nbreg", main_raw, level, display)? {
        return Ok(());
    }
    if constraints.is_some() && own_start {
        let form = "nbreg, constraints() with from() or collinear";
        return Err(SessionError::not_implemented(form));
    }
    if exposure.is_some() && offset.is_some() {
        return Err(SessionError::runtime(
            198,
            "options exposure() and offset() may not be combined",
        ));
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let mut extra_num = Vec::new();
    if let Some(ref v) = exposure {
        extra_num.push(v.clone());
    }
    if let Some(ref v) = offset {
        extra_num.push(v.clone());
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(ref c)) = vce_opt {
        extra_any.push(c.clone());
    }

    if !extra_num.is_empty() {
        materialize_ts_columns(session, &extra_num)?;
    }
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[
                WeightKind::Frequency,
                WeightKind::Probability,
                WeightKind::Importance,
            ],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    if !include_constant && data.expanded.spec.n_cols() == 0 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if data.y.iter().any(|&v| v < 0.0) {
        return Err(SessionError::runtime(
            459,
            format!("{} must be greater than or equal to zero", data.depvar),
        ));
    }
    let weight_kind = data.weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;

    let (off_vec, offset_macro) = build_offset_vec(
        session,
        &data.sample,
        offset.as_deref(),
        exposure.as_deref(),
    )?;
    if data.y.iter().all(|&v| v == 0.0) {
        return Err(SessionError::runtime(
            498,
            format!("{} == 0 for all observations", data.depvar),
        ));
    }
    let n = data.sample.n_kept();
    let all_rows: Vec<usize> = (0..n).collect();
    let kept_cols = screen_collinear(&mut data.expanded, &all_rows, &data.w, false);
    let threads = likelihood_threads(n, session);
    let x = DesignRows::gather_with_threads(&data.expanded, &all_rows, &kept_cols, threads);
    let counts = Counts::new(&data.y, threads);
    let px = kept_cols.len();
    let cancel = session.cancel_token().clone();

    if constraints.is_some() {
        // Their notes are printed once.
        reject_blocks();
    }
    reject_blocks_for_groups(session, &vce, &data.sample, px, &x);
    // Comparison Poisson fit (for ll_c and starting values)
    let (b_pois, ll_pois) = fit_poisson_quick(
        &x,
        &counts,
        &data.w,
        &off_vec,
        n,
        px,
        include_constant,
        &cancel,
    )?;

    // Full NB fit
    let prob = NbregMl {
        disp,
        x: &x,
        counts: &counts,
        w: &data.w,
        off: &off_vec,
        n,
        px,
    };
    let aux_name = match disp {
        NbDispersion::Mean => "lnalpha",
        NbDispersion::Constant => "lndelta",
    };
    let mut names = data.expanded.spec.stripes();
    names.push(("/".to_string(), aux_name.to_string()));
    let kept: Vec<usize> = kept_cols.iter().copied().chain([names.len() - 1]).collect();
    let constraints = constraints
        .as_deref()
        .filter(|list| !list.trim().is_empty());
    // Black-box Stata 19.5: before version 11 a constraint that is not defined changes nothing
    let is_new = session.version_num() >= 11.0;
    let mut restricted = Restricted::read(session, "nbreg", constraints, &names, &kept)?
        .filter(|restricted| is_new || restricted.cns.is_some());
    let is_free = restricted.is_none();
    let fits = if is_free && include_constant && matches!(disp, NbDispersion::Mean) {
        let fweights = matches!(&data.weight, Some(w) if w.kind == WeightKind::Frequency);
        fit_nbreg(&prob, fweights, max_iter, &cancel)?
    } else {
        None
    };
    let (null, mut fit) = if let Some((null, full)) = fits {
        (Some(null), full)
    } else {
        let mut b0 = b_pois.clone();
        b0.push(init_nb_theta(&prob, &b_pois));
        let fit = match &restricted {
            Some(r) => r.maximize(&prob, &b0, false, max_iter, &cancel)?,
            None => maximize_damped(&prob, b0, max_iter, &cancel)?,
        };
        (None, fit)
    };

    // Constant-only null NB fit (for ll_0 and rank0) when constant is included
    let (ll_0, rank0) = if is_free && include_constant {
        let ones = vec![1.0; n];
        let ones = DesignRows::all(&ones, n, 1).with_threads(threads);
        let (b0_p, ll_pois0) =
            fit_poisson_quick(&ones, &counts, &data.w, &off_vec, n, 1, true, &cancel)?;
        let prob0 = NbregMl {
            disp,
            x: &ones,
            counts: &counts,
            w: &data.w,
            off: &off_vec,
            n,
            px: 1,
        };
        let fit0 = if let Some(null) = null {
            null
        } else {
            let mut init0 = b0_p.clone();
            init0.push(init_nb_theta(&prob0, &b0_p));
            maximize_damped(&prob0, init0, max_iter, &cancel)?
        };
        let null_at_boundary = fit0.derivs.ll <= ll_pois0 + 1e-10 && fit0.b[1] < -12.0;
        let l0 = if null_at_boundary {
            ll_pois0
        } else {
            fit0.derivs.ll
        };
        let null_zero_scores = matches!(vce, VceSpec::Robust | VceSpec::Cluster(_))
            && data
                .y
                .iter()
                .zip(&off_vec)
                .all(|(&yi, &oi)| (yi - (b0_p[0] + oi).exp()).abs() <= 1e-12);
        let r0 = if null_at_boundary {
            if null_zero_scores { 0.0 } else { 1.0 }
        } else {
            2.0
        };
        (Some(l0), Some(r0))
    } else {
        (None, None)
    };

    // Boundary check: if NB did not improve over Poisson, dispersion is at boundary -> 0.
    // Zero the boundary dispersion row/col of V and drop e(rank) by 1 (matching Stata 19.5
    // across OIM, OPG, robust, and cluster; `outreg.rs::p_value` guards zero SE).
    if fit.b[px] < -11.0 {
        // The two likelihoods differ by rounding.
        doubt();
    }
    let at_boundary = is_free && fit.derivs.ll <= ll_pois + 1e-10 && fit.b[px] < -12.0;
    if at_boundary {
        fit.b[..px].copy_from_slice(&b_pois[..px]);
        fit.derivs = prob.derivs(&fit.b);
    }
    // With constraints it is there if no dispersion at all fits as well.
    if let Some(r) = &mut restricted
        && fit.b[px] < -12.0
    {
        let none = [&fit.b[..px], &[-35.0]].concat();
        let ll = fit.derivs.ll;
        if prob.loglik(&none) >= ll - 1e-10 * ll.abs().max(1.0) {
            r.hold(px);
        }
    }

    let p = px + 1;
    let w_kind = data.weight.as_ref().map(|w| w.kind);
    let n_eff = effective_n(&data.w, &all_rows, w_kind);
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &data.sample, &all_rows)?),
        _ => None,
    };
    let scores = if needs_scores(&vce) {
        prob.scores(&fit.b)
    } else {
        Vec::new()
    };
    let groups = clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g));
    let (v_act, rank_act) = if let Some(r) = &restricted {
        let v = match &vce {
            VceSpec::Opg => r.opg_variance(&DesignRows::all(&scores, n, p), &data.w, w_kind)?,
            _ => r.inverse(&fit.derivs.neg_h)?,
        };
        let v = match &vce {
            VceSpec::Oim | VceSpec::Opg => v,
            _ => sandwich(&v, p, &scores, &data.w, w_kind, groups, n_eff),
        };
        (v, p)
    } else if at_boundary {
        // Evaluate the boundary px x px Hessian & scores at the exact Poisson limit
        // (alpha = delta = 0, triggered by theta = -35.0 < ln(1e-12)), avoiding O(delta)
        // NB1 score bias (e.g. constant y under dispersion(constant) vce(opg)).
        let mut b_lim = fit.b.clone();
        b_lim[px] = -35.0;
        let derivs_lim = prob.derivs(&b_lim);
        let mut neg_h_x = vec![0.0; px * px];
        for a in 0..px {
            neg_h_x[a * px..(a + 1) * px].copy_from_slice(&derivs_lim.neg_h[a * p..a * p + px]);
        }
        let mut scores_x = Vec::new();
        if needs_scores(&vce) {
            for row in prob.scores(&b_lim).chunks_exact(p) {
                scores_x.extend_from_slice(&row[..px]);
            }
        }
        let (v_x, rank_x) = compute_vce(
            &neg_h_x,
            &scores_x,
            &data.w,
            w_kind,
            &vce,
            clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
            n_eff,
            px,
        )?;
        let mut v_full_act = vec![0.0; p * p];
        for a in 0..px {
            v_full_act[a * p..a * p + px].copy_from_slice(&v_x[a * px..(a + 1) * px]);
        }
        (v_full_act, rank_x)
    } else {
        compute_vce(
            &fit.derivs.neg_h,
            &scores,
            &data.w,
            w_kind,
            &vce,
            clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
            n_eff,
            p,
        )?
    };

    // Assemble full stripes: depvar regressors + /lnalpha (or /lndelta)
    let k_x = data.expanded.spec.n_cols();
    let is_consonly = include_constant && k_x == 1;
    let k_auto_cns = k_x.saturating_sub(px);
    let k_total = k_x + 1;
    let mut act_cols = kept_cols.clone();
    act_cols.push(k_x);
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let mut design = data.expanded.spec.clone();
    design.columns.push(aux_column_spec("/", aux_name));
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    // Model test (LR under OIM/OPG with constant, else Wald)
    let non_cons_idx: Vec<usize> = kept_cols
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [crate::estimation::factor::FittedComponent::Constant]
            )
        })
        .collect();
    let is_lr = matches!(vce, VceSpec::Oim | VceSpec::Opg) && include_constant && ll_0.is_some();
    let (chi2, df_m, p_val, chi2type) = if is_lr {
        let l0 = ll_0.unwrap();
        let lr = (2.0 * (fit.derivs.ll - l0)).max(0.0);
        let df = rank0.map_or(non_cons_idx.len() as f64, |r0| rank_act as f64 - r0);
        (lr, df, chi2_tail(df, lr), "LR")
    } else if rank_act == 0 {
        (f64::NAN, 0.0, f64::NAN, "Wald")
    } else {
        let (w_stat, w_df, p_w) = wald_model_test(
            &b_full,
            &v_full,
            k_total,
            &non_cons_idx,
            if at_boundary { px } else { p },
            clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        );
        (w_stat, w_df, p_w, "Wald")
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    if let Some(l0) = ll_0 {
        put(&mut scalars, "ll_0", l0);
        if let Some(r0) = rank0 {
            put(&mut scalars, "rank0", r0);
        }
        if l0.is_finite() && l0 != 0.0 {
            put(&mut scalars, "r2_p", 1.0 - fit.derivs.ll / l0);
        }
    } else {
        put(&mut scalars, "r2_p", f64::NAN);
    }
    put(&mut scalars, "df_m", df_m);
    if !is_consonly || is_lr {
        put(&mut scalars, "chi2", chi2);
        put(&mut scalars, "p", p_val);
    }
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 2.0);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 1.0);
    put(&mut scalars, "k_aux", 1.0);
    put(&mut scalars, "k_autoCns", k_auto_cns as f64);
    put(
        &mut scalars,
        "noconstant",
        if include_constant { 0.0 } else { 1.0 },
    );
    put(
        &mut scalars,
        "consonly",
        if is_consonly { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", 0.0);

    let disp_val = fit.b[px].exp();
    match disp {
        NbDispersion::Mean => put(&mut scalars, "alpha", disp_val),
        NbDispersion::Constant => put(&mut scalars, "delta", disp_val),
    }

    let crittype = if matches!(vce, VceSpec::Robust | VceSpec::Cluster(_)) {
        "log pseudolikelihood"
    } else {
        "log likelihood"
    };
    let diparm1 = match disp {
        NbDispersion::Mean => r#"lnalpha, exp label("alpha")"#,
        NbDispersion::Constant => r#"lndelta, exp label("delta")"#,
    };

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "nbreg"),
            ("cmdline", &format!("nbreg {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "nbreg_p"),
            ("title", "Negative binomial regression"),
            (
                "dispers",
                match disp {
                    NbDispersion::Mean => "mean",
                    NbDispersion::Constant => "constant",
                },
            ),
            ("vce", vce.stata_name()),
            ("chi2type", chi2type),
            ("crittype", crittype),
            ("diparm1", diparm1),
            ("diparm_opt2", "noprob"),
            ("marginsderiv", "default N IR"),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    // Black-box Stata 19.5: `constraints()` takes this test out, also where no constraint applies
    if matches!(vce, VceSpec::Oim | VceSpec::Opg) && constraints.is_none() {
        let chi2_c = if at_boundary {
            0.0
        } else {
            (2.0 * (fit.derivs.ll - ll_pois)).max(0.0)
        };
        put(&mut scalars, "ll_c", ll_pois);
        put(&mut scalars, "chi2_c", chi2_c);
        macros.insert("chi2_ct".to_string(), "LR".to_string());
    }
    if let Some(off_m) = offset_macro {
        macros.insert("offset".to_string(), off_m);
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        _ => {}
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let mut res = EstimationResult {
        cmd: "nbreg".to_string(),
        depvar: data.depvar,
        title: "Negative binomial regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: data.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::PoissonExp,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    if let Some(restricted) = restricted {
        let is_constant = |j: &usize| include_constant && *j == px - 1;
        let slopes: Vec<usize> = (0..px).filter(|j| !is_constant(j)).collect();
        restricted.post(session, &mut res, (&fit.b, &v_act), &slopes);
    }
    res.publish_owned_with_display(session, level, display)
}

// ---------------------------------------------------------------------------------------------
// 2. gnbreg — Generalized negative binomial regression
// ---------------------------------------------------------------------------------------------

struct GnbregMl<'a> {
    x: &'a DesignRows<'a>,
    z: &'a DesignRows<'a>,
    counts: &'a Counts<'a>,
    w: &'a [f64],
    off: &'a [f64],
    n: usize,
    px: usize,
    pz: usize,
}

impl GnbregMl<'_> {
    /// The log likelihood of the `rows` at `b`, with the derivatives if a block has six columns, and
    /// how many of them have one.
    fn rows<const K: usize>(&self, b: &[f64], rows: Range<usize>, terms: &mut Block<K>) -> usize {
        let (b, a) = b.split_at(self.px);
        let eta = index_of(self.x, b, self.off, &rows);
        let mut theta = [0.0; ROWS];
        self.z.add_dots(rows.clone(), a, &mut theta[..rows.len()]);
        (self.counts).own_dispersions(rows.clone(), &eta, &theta, terms);
        rows_before(rows.len(), |k| {
            (eta[k].abs() <= 500.0) & (-60.0..=40.0).contains(&theta[k]) & terms[0][k].is_finite()
        })
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let mut s = Vec::with_capacity(self.n * self.dim());
        // The rows without a likelihood have scores all the same.
        let compute = |rows: Range<usize>, terms: &mut Block<6>| {
            self.rows(b, rows.clone(), terms);
            rows.len()
        };
        in_row_order(self.n, self.x.threads(), compute, |rows, terms| {
            for (k, i) in rows.enumerate() {
                let (d_eta, d_theta) = (terms[1][k], terms[2][k]);
                s.extend(self.x.row(i).iter().map(|x| d_eta * x));
                s.extend(self.z.row(i).iter().map(|z| d_theta * z));
            }
        });
        s
    }
}

impl MlProblem for GnbregMl<'_> {
    fn dim(&self) -> usize {
        self.px + self.pz
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        sum_in_order(self.n, self.x.threads(), |rows, terms| {
            let good = self.rows(b, rows.clone(), terms);
            multiply(&mut terms[0], &self.w[rows]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let (x, z) = (self.x, self.z);
        let (px, p) = (self.px, self.px + self.pz);
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let mut xx = x.block_products(x, Cells::Upper);
        let mut xz = x.block_products(z, Cells::All);
        let mut zz = z.block_products(z, Cells::Upper);
        let compute = |rows: Range<usize>, terms: &mut Block<6>| {
            let good = self.rows(b, rows.clone(), terms);
            weigh(&self.w[rows], 2, terms);
            good
        };
        let all = in_row_order(self.n, x.threads(), compute, |rows, terms| {
            let [li, d_eta, d_theta, d2_eta, d2_both, d2_theta] =
                terms.each_ref().map(|v| &v[..rows.len()]);
            add_up(&mut ll, li);
            add_index(x, px, &rows, d_eta, &mut grad);
            add_index(z, self.pz, &rows, d_theta, &mut grad[px..]);
            xx.add(rows.start, d2_eta, &mut neg_h, p);
            if self.pz > 0 {
                xz.add(rows.start, d2_both, &mut neg_h[px..], p);
                zz.add(rows.start, d2_theta, &mut neg_h[px * p + px..], p);
            }
        });
        if !all {
            ll = f64::NEG_INFINITY;
            return MlDerivs { ll, grad, neg_h };
        }
        xx.finish(&mut neg_h, p);
        if self.pz > 0 {
            xz.finish(&mut neg_h[px..], p);
            zz.finish(&mut neg_h[px * p + px..], p);
        }
        for a in 0..p {
            for c in (a + 1)..p {
                neg_h[c * p + a] = neg_h[a * p + c];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Execute `gnbreg depvar [indepvars] [if] [in] [weight] [, lnalpha(varlist) options]`.
pub fn exec_gnbreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_gnbreg_inner(session, rest))
}

fn exec_gnbreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut lnalpha_raw = String::new();
    let mut include_constant = true;
    let mut exposure: Option<String> = None;
    let mut offset: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "lnalpha", 3) {
            lnalpha_raw = arg.unwrap_or_default().trim().to_string();
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "exposure", 1) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("exposure() requires a variable"))?;
            exposure = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset = Some(resolve_single_var(session, v));
        } else if lower == "irr" && arg.is_none() {
            display.eform = true;
        } else if lower == "vce" {
            vce_builder.set_vce(parse_vce(arg.as_deref().unwrap_or(""))?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) || lower == "collinear" || lower == "from" {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_cmd(session, "gnbreg", main_raw, level, display)? {
        return Ok(());
    }
    if exposure.is_some() && offset.is_some() {
        return Err(SessionError::runtime(
            198,
            "options exposure() and offset() may not be combined",
        ));
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let z_expanded_str = expand_plain_wildcards(session.dataset(), &lnalpha_raw)?;
    let parsed_z = parse_factor_varlist(&z_expanded_str)?;
    materialize_ts_columns(session, &parsed_z.referenced_variables())?;

    let mut extra_num = parsed_z.referenced_variables();
    if let Some(ref v) = exposure {
        extra_num.push(v.clone());
    }
    if let Some(ref v) = offset {
        extra_num.push(v.clone());
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(ref c)) = vce_opt {
        extra_any.push(c.clone());
    }

    if !extra_num.is_empty() {
        materialize_ts_columns(session, &extra_num)?;
    }
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[
                WeightKind::Frequency,
                WeightKind::Probability,
                WeightKind::Importance,
            ],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    if data.y.iter().any(|&v| v < 0.0) {
        return Err(SessionError::runtime(
            459,
            format!("{} must be greater than or equal to zero", data.depvar),
        ));
    }
    let weight_kind = data.weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;

    let mut z_exp =
        expand_design_matrix(session.dataset(), &data.sample, &parsed_z, "lnalpha", true)?;
    let (off_vec, offset_macro) = build_offset_vec(
        session,
        &data.sample,
        offset.as_deref(),
        exposure.as_deref(),
    )?;
    let n = data.sample.n_kept();
    let all_rows: Vec<usize> = (0..n).collect();
    let kept_x = screen_collinear(&mut data.expanded, &all_rows, &data.w, false);
    let kept_z = screen_collinear(&mut z_exp, &all_rows, &data.w, false);
    let x = gather_x(&data.expanded, &all_rows, &kept_x);
    let z = gather_x(&z_exp, &all_rows, &kept_z);
    let px = kept_x.len();
    let pz = kept_z.len();
    let threads = likelihood_threads(n, session);
    let x = DesignRows::of(x, n, px, threads);
    let z = DesignRows::of(z, n, pz, threads);
    let counts = Counts::new(&data.y, threads);
    let cancel = session.cancel_token().clone();

    let (b_pois, _) = fit_poisson_quick(
        &x,
        &counts,
        &data.w,
        &off_vec,
        n,
        px,
        include_constant,
        &cancel,
    )?;
    let nb_init_prob = NbregMl {
        disp: NbDispersion::Mean,
        x: &x,
        counts: &counts,
        w: &data.w,
        off: &off_vec,
        n,
        px,
    };
    let th0 = init_nb_theta(&nb_init_prob, &b_pois);
    let mut b0 = b_pois;
    b0.resize(px + pz, 0.0);
    if pz > 0 {
        b0[px + pz - 1] = th0;
    }

    let prob = GnbregMl {
        x: &x,
        z: &z,
        counts: &counts,
        w: &data.w,
        off: &off_vec,
        n,
        px,
        pz,
    };
    let fit = maximize_damped(&prob, b0, max_iter, &cancel)?;

    // Null model: constant-only mean equation, full lnalpha equation (matches Stata gnbreg ll_0)
    let ll_0 = if include_constant {
        let ones = vec![1.0; n];
        let one = DesignRows::all(&ones, n, 1).with_threads(threads);
        let (b0_p, _) = fit_poisson_quick(&one, &counts, &data.w, &off_vec, n, 1, true, &cancel)?;
        let mut init0 = b0_p;
        init0.resize(1 + pz, 0.0);
        if pz > 0 {
            init0[pz] = th0;
        }
        let prob0 = GnbregMl {
            x: &one,
            z: &z,
            counts: &counts,
            w: &data.w,
            off: &off_vec,
            n,
            px: 1,
            pz,
        };
        let fit0 = maximize_damped(&prob0, init0, max_iter, &cancel)?;
        Some(fit0.derivs.ll)
    } else {
        None
    };

    let p = px + pz;
    let w_kind = data.weight.as_ref().map(|w| w.kind);
    let n_eff = effective_n(&data.w, &all_rows, w_kind);
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &data.sample, &all_rows)?),
        _ => None,
    };
    let scores = if needs_scores(&vce) {
        prob.scores(&fit.b)
    } else {
        Vec::new()
    };
    let (v_act, rank_act) = compute_vce(
        &fit.derivs.neg_h,
        &scores,
        &data.w,
        w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    let kx = data.expanded.spec.n_cols();
    let kz = z_exp.spec.n_cols();
    let k_total = kx + kz;
    let mut act_cols = kept_x.clone();
    act_cols.extend(kept_z.iter().map(|&c| kx + c));
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let design = combine_designs(
        &data.depvar,
        &[&data.expanded.spec, &z_exp.spec],
        Vec::new(),
    );
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons_x: Vec<usize> = kept_x
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [crate::estimation::factor::FittedComponent::Constant]
            )
        })
        .collect();
    let is_lr = matches!(vce, VceSpec::Oim | VceSpec::Opg) && include_constant && ll_0.is_some();
    let (chi2, df_m, p_val, chi2type) = if is_lr {
        let lr = (2.0 * (fit.derivs.ll - ll_0.unwrap())).max(0.0);
        let df = non_cons_x.len() as f64;
        (lr, df, chi2_tail(df, lr), "LR")
    } else {
        let (ws, wd, pw) = wald_model_test(
            &b_full,
            &v_full,
            k_total,
            &non_cons_x,
            p,
            clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        );
        (ws, wd, pw, "Wald")
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    if let Some(l0) = ll_0 {
        put(&mut scalars, "ll_0", l0);
        if l0.is_finite() && l0 != 0.0 {
            put(&mut scalars, "r2_p", 1.0 - fit.derivs.ll / l0);
        }
    } else {
        put(&mut scalars, "r2_p", f64::NAN);
    }
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 2.0);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 1.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", 0.0);

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "gnbreg"),
            ("cmdline", &format!("gnbreg {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "gnbreg_p"),
            ("title", "Generalized negative binomial regression"),
            ("vce", vce.stata_name()),
            ("chi2type", chi2type),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if let Some(off_m) = offset_macro {
        macros.insert("offset".to_string(), off_m);
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        _ => {}
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let res = EstimationResult {
        cmd: "gnbreg".to_string(),
        depvar: data.depvar,
        title: "Generalized negative binomial regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: data.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::PoissonExp,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)
}

// ---------------------------------------------------------------------------------------------
// 3. ztp — Zero-truncated Poisson regression
// ---------------------------------------------------------------------------------------------

struct ZtpMl<'a> {
    x: &'a DesignRows<'a>,
    counts: &'a Counts<'a>,
    /// The limits that the outcomes are above, if they are not all 0.
    limits: Option<&'a [usize]>,
    w: &'a [f64],
    off: &'a [f64],
    n: usize,
    p: usize,
}

impl ZtpMl<'_> {
    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let mut s = Vec::with_capacity(self.n * self.p);
        let eta = self.x.dots_from(b);
        for i in 0..self.n {
            let mu = eta(i, self.off[i]).exp();
            let q = if mu > 500.0 { 0.0 } else { 1.0 / mu.exp_m1() };
            let d1 = self.counts.y[i] - mu * (1.0 + q);
            s.extend(self.x.row(i).iter().map(|x| d1 * x));
        }
        s
    }

    /// The weighted log likelihood of the `rows` in the first of the `terms`, then its derivatives
    /// by the index, the second one times -1, if there is space for them; and how many rows have
    /// them.
    fn rows<const K: usize>(&self, b: &[f64], rows: Range<usize>, terms: &mut Block<K>) -> usize {
        let (n, w) = (rows.len(), &self.w[rows.clone()]);
        let eta = index_of(self.x, b, self.off, &rows);
        let mut mu = [0.0; ROWS];
        self.counts
            .poisson(rows.clone(), &eta, &mut mu, &mut terms[0]);
        // Without a truncation where a zero outcome is nearly impossible.
        let certain = |k: usize| mu[k] > 50.0;
        let mut ln_positive = mu.map(|mu| -mu);
        vmath::exp_m1(&mut ln_positive[..n]);
        ln_positive[..n].iter_mut().for_each(|v| *v = -*v);
        vmath::ln(&mut ln_positive[..n]);
        let mut above = [[0.0; ROWS]; 3];
        for (k, &limit) in self
            .limits
            .map_or(&[][..], |l| &l[rows.clone()])
            .iter()
            .enumerate()
        {
            let row = poisson_above_limit(limit, eta[k]);
            above.iter_mut().zip(row).for_each(|(v, own)| v[k] = own);
        }
        let limited = self.limits.is_some();
        for k in 0..n {
            let ln_positive = match limited {
                true => above[0][k],
                false if certain(k) => 0.0,
                false => ln_positive[k],
            };
            terms[0][k] = w[k] * (terms[0][k] - ln_positive);
        }
        if let [_, slope, curve] = &mut terms[..] {
            let mut q = mu;
            vmath::exp_m1(&mut q[..n]);
            for (k, y) in self.counts.y[rows].iter().enumerate() {
                let (mu, q) = (mu[k], if certain(k) { 0.0 } else { 1.0 / q[k] });
                if limited {
                    slope[k] = w[k] * (y - mu - above[1][k]);
                    curve[k] = w[k] * (mu + above[2][k]);
                    continue;
                }
                slope[k] = w[k] * (y - mu * (1.0 + q));
                // d^2 ll / d eta^2 = -mu*(1+q) + mu^2*q*(1+q) = -mu*(1+q)*(1 - mu*q)
                curve[k] = w[k] * mu * (1.0 + q) * (1.0 - mu * q);
            }
        }
        rows_before(n, |k| (-500.0..=500.0).contains(&eta[k]))
    }
}

impl MlProblem for ZtpMl<'_> {
    fn dim(&self) -> usize {
        self.p
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let compute = |rows: Range<usize>, terms: &mut Block<1>| self.rows(b, rows, terms);
        sum_in_order(self.n, self.x.threads(), compute)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let compute = |rows: Range<usize>, terms: &mut Block<3>| self.rows(b, rows, terms);
        let mut sums = IndexSums::new(self.x, self.n, self.p, false);
        let all = in_row_order(
            self.n,
            self.x.threads(),
            compute,
            |rows, [ll, slope, curve]| {
                sums.add(rows, [ll, slope, &[], curve, &[], &[]]);
            },
        );
        if all { sums.finish() } else { sums.refused() }
    }
}

/// Execute `ztp depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_ztp(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_ztp_inner(session, rest))
}

fn exec_ztp_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut include_constant = true;
    let mut exposure: Option<String> = None;
    let mut offset: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "noconstant", 6) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "exposure", 1) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("exposure() requires a variable"))?;
            exposure = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset = Some(resolve_single_var(session, v));
        } else if lower == "irr" && arg.is_none() {
            display.eform = true;
        } else if lower == "vce" {
            vce_builder.set_vce(parse_vce(arg.as_deref().unwrap_or(""))?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) || lower == "collinear" || lower == "from" {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_cmd(session, "ztp", main_raw, level, display)? {
        return Ok(());
    }
    if exposure.is_some() && offset.is_some() {
        return Err(SessionError::runtime(
            198,
            "options exposure() and offset() may not be combined",
        ));
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let mut extra_num = Vec::new();
    if let Some(ref v) = exposure {
        extra_num.push(v.clone());
    }
    if let Some(ref v) = offset {
        extra_num.push(v.clone());
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(ref c)) = vce_opt {
        extra_any.push(c.clone());
    }

    if !extra_num.is_empty() {
        materialize_ts_columns(session, &extra_num)?;
    }
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[
                WeightKind::Frequency,
                WeightKind::Probability,
                WeightKind::Importance,
            ],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    if data.y.iter().any(|&v| v <= 0.0) {
        return Err(SessionError::runtime(
            459,
            format!("{} must be greater than zero", data.depvar),
        ));
    }
    let weight_kind = data.weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;

    let (off_vec, offset_macro) = build_offset_vec(
        session,
        &data.sample,
        offset.as_deref(),
        exposure.as_deref(),
    )?;
    let n = data.sample.n_kept();
    let all_rows: Vec<usize> = (0..n).collect();
    let kept_cols = screen_collinear(&mut data.expanded, &all_rows, &data.w, false);
    let entries = gather_x(&data.expanded, &all_rows, &kept_cols);
    let px = kept_cols.len();
    let threads = likelihood_threads(n, session);
    let x = DesignRows::all(&entries, n, px).with_threads(threads);
    let cancel = session.cancel_token().clone();

    let counts = Counts::new(&data.y, threads);
    let (b_pois, _) = fit_poisson_quick(
        &x,
        &counts,
        &data.w,
        &off_vec,
        n,
        px,
        include_constant,
        &cancel,
    )?;
    let prob = ZtpMl {
        x: &x,
        counts: &counts,
        limits: None,
        w: &data.w,
        off: &off_vec,
        n,
        p: px,
    };
    let fit = maximize_damped(&prob, b_pois, max_iter, &cancel)?;

    // Black-box Stata 19.5: `ztp` / `tpoisson` evaluates `e(ll_0)` at the Poisson constant-only
    // intercept `ln(sum(w*y) / sum(w*exp(off)))`.
    let ll_0 = if include_constant {
        let ones = vec![1.0; n];
        let one = DesignRows::all(&ones, n, 1).with_threads(threads);
        let (b0_p, _) = fit_poisson_quick(&one, &counts, &data.w, &off_vec, n, 1, true, &cancel)?;
        let prob0 = ZtpMl {
            x: &one,
            counts: &counts,
            limits: None,
            w: &data.w,
            off: &off_vec,
            n,
            p: 1,
        };
        Some(prob0.loglik(&b0_p))
    } else {
        None
    };

    let w_kind = data.weight.as_ref().map(|w| w.kind);
    let n_eff = effective_n(&data.w, &all_rows, w_kind);
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &data.sample, &all_rows)?),
        _ => None,
    };
    let scores = if needs_scores(&vce) {
        prob.scores(&fit.b)
    } else {
        Vec::new()
    };
    let (v_act, rank_act) = compute_vce(
        &fit.derivs.neg_h,
        &scores,
        &data.w,
        w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        px,
    )?;

    let k_total = data.expanded.spec.n_cols();
    let (b_full, v_full) = embed(&fit.b, &v_act, &kept_cols, k_total);
    let design = data.expanded.spec.clone();
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons: Vec<usize> = kept_cols
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [crate::estimation::factor::FittedComponent::Constant]
            )
        })
        .collect();
    let is_lr = matches!(vce, VceSpec::Oim | VceSpec::Opg) && include_constant && ll_0.is_some();
    let (chi2, df_m, p_val, chi2type) = if is_lr {
        let lr = (2.0 * (fit.derivs.ll - ll_0.unwrap())).max(0.0);
        let df = non_cons.len() as f64;
        (lr, df, chi2_tail(df, lr), "LR")
    } else {
        let (ws, wd, pw) = wald_model_test(
            &b_full,
            &v_full,
            k_total,
            &non_cons,
            px,
            clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        );
        (ws, wd, pw, "Wald")
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    if let Some(l0) = ll_0 {
        put(&mut scalars, "ll_0", l0);
        if l0.is_finite() && l0 != 0.0 {
            put(&mut scalars, "r2_p", 1.0 - fit.derivs.ll / l0);
        }
    } else {
        put(&mut scalars, "r2_p", f64::NAN);
    }
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 1.0);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 1.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", 0.0);

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "ztp"),
            ("cmdline", &format!("ztp {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "ztp_p"),
            ("title", "Zero-truncated Poisson regression"),
            ("vce", vce.stata_name()),
            ("chi2type", chi2type),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if let Some(off_m) = offset_macro {
        macros.insert("offset".to_string(), off_m);
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        _ => {}
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let res = EstimationResult {
        cmd: "ztp".to_string(),
        depvar: data.depvar,
        title: "Zero-truncated Poisson regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: data.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::PoissonExp,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)
}

// ---------------------------------------------------------------------------------------------
// 4. tnbreg — Truncated negative binomial regression
// ---------------------------------------------------------------------------------------------

struct TnbregMl<'a> {
    disp: NbDispersion,
    x: &'a DesignRows<'a>,
    counts: &'a Counts<'a>,
    trunc: &'a [usize],
    w: &'a [f64],
    off: &'a [f64],
    n: usize,
    px: usize,
}

impl TnbregMl<'_> {
    /// Whether the likelihood is known at `theta`.
    fn is_inside(theta: f64) -> bool {
        (-50.0..=40.0).contains(&theta)
    }

    /// The numbers of [`above_limit`] for the `rows`, as many as there is space for.
    fn truncation(&self, rows: &Range<usize>, eta: &Column, theta: f64, out: &mut [Column]) {
        let limits = &self.trunc[rows.clone()];
        let mut mu = *eta;
        let mu = &mut mu[..rows.len()];
        vmath::exp(mu);
        let firsts = out.len().min(3);
        let needs_one = ln_positive(self.disp, theta, mu, &mut out[..firsts]);
        for (k, &limit) in limits.iter().enumerate() {
            let known = if limit > 0 || needs_one[k] { 0 } else { firsts };
            if known < out.len() {
                let row = above_limit(limit, eta[k], theta, self.disp);
                let own = out.iter_mut().zip(row).skip(known);
                own.for_each(|(out, v)| out[k] = v);
            }
        }
    }

    /// The log likelihood of the `rows`, then its first derivatives by the index and `theta` and
    /// the second ones, times -1, if there is space for them; and how many rows have a likelihood.
    /// `untruncated` has the model without the truncation if its dispersion depends on the mean.
    fn rows<const K: usize>(
        &self,
        b: &[f64],
        untruncated: Option<&MeanDispersion<'_>>,
        rows: Range<usize>,
        terms: &mut Block<K>,
    ) -> usize {
        let (n, theta) = (rows.len(), b[self.px]);
        let eta = index_of(self.x, b, self.off, &rows);
        let mut base = [[0.0; ROWS]; 6];
        let base = &mut base[..if K > 1 { 6 } else { 1 }];
        match untruncated {
            Some(model) => model.rows(rows.clone(), &eta, base),
            None => (self.counts).constant_dispersion(rows.clone(), &eta, theta, base),
        }
        let mut surv = [[0.0; ROWS]; 6];
        self.truncation(&rows, &eta, theta, &mut surv[..K]);
        for (at, ((term, base), surv)) in terms.iter_mut().zip(&*base).zip(&surv).enumerate() {
            for k in 0..n {
                let own = base[k] - surv[k];
                term[k] = if at > 2 { -own } else { own };
            }
        }
        rows_before(n, |k| {
            (-500.0..=500.0).contains(&eta[k]) & terms[0][k].is_finite()
        })
    }

    fn untruncated(&self, b: &[f64], derivs: bool) -> Option<MeanDispersion<'_>> {
        matches!(self.disp, NbDispersion::Mean)
            .then(|| self.counts.mean_dispersion(b[self.px], derivs))
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let model = self.untruncated(b, true);
        index_scores::<3>(self.x, self.n, self.px, |rows, terms| {
            self.rows(b, model.as_ref(), rows, terms)
        })
    }
}

impl MlProblem for TnbregMl<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        if !Self::is_inside(b[self.px]) {
            return f64::NEG_INFINITY;
        }
        let model = self.untruncated(b, false);
        sum_in_order(self.n, self.x.threads(), |rows, terms| {
            let good = self.rows(b, model.as_ref(), rows.clone(), terms);
            multiply(&mut terms[0], &self.w[rows]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        if !Self::is_inside(b[self.px]) {
            return no_derivs(self.dim());
        }
        let model = self.untruncated(b, true);
        index_derivs(self.x, self.n, self.px, |rows, terms| {
            let good = self.rows(b, model.as_ref(), rows.clone(), terms);
            multiply_all(terms, &self.w[rows]);
            good
        })
    }
}

/// Execute `tnbreg depvar [indepvars] [if] [in] [weight] [, ll(#|varname) dispersion(...) options]`.
pub fn exec_tnbreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_tnbreg_inner(session, rest))
}

fn exec_tnbreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut disp = NbDispersion::Mean;
    let mut include_constant = true;
    let mut ll_spec: Option<String> = None;
    let mut exposure: Option<String> = None;
    let mut offset: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "ll" {
            ll_spec = Some(arg.unwrap_or_else(|| "0".to_string()).trim().to_string());
        } else if abbrev(&lower, "dispersion", 1) {
            let val = arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            if abbrev(&val, "mean", 1) {
                disp = NbDispersion::Mean;
            } else if abbrev(&val, "constant", 1) {
                disp = NbDispersion::Constant;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("dispersion({val}) invalid"),
                ));
            }
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "exposure", 1) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("exposure() requires a variable"))?;
            exposure = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset = Some(resolve_single_var(session, v));
        } else if lower == "irr" && arg.is_none() {
            display.eform = true;
        } else if lower == "vce" {
            vce_builder.set_vce(parse_vce(arg.as_deref().unwrap_or(""))?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            explicit_iterate = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) || lower == "collinear" || lower == "from" {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    let tolerances = MlTolerances::from_options(opts_raw)?;
    if try_replay_cmd(session, "tnbreg", main_raw, level, display)? {
        return Ok(());
    }
    if exposure.is_some() && offset.is_some() {
        return Err(SessionError::runtime(
            198,
            "options exposure() and offset() may not be combined",
        ));
    }

    let ll_str = ll_spec.unwrap_or_else(|| "0".to_string());
    let (ll_const, ll_var): (Option<usize>, Option<String>) = match ll_str.parse::<f64>() {
        Ok(v) if v >= 0.0 && v.fract() == 0.0 => (Some(v as usize), None),
        Ok(_) => return Err(SessionError::runtime(198, format!("ll({ll_str}) invalid"))),
        Err(_) => (None, Some(resolve_single_var(session, &ll_str))),
    };

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }
    let mut extra_num = Vec::new();
    if let Some(ref v) = ll_var {
        extra_num.push(v.clone());
    }
    if let Some(ref v) = exposure {
        extra_num.push(v.clone());
    }
    if let Some(ref v) = offset {
        extra_num.push(v.clone());
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(ref c)) = vce_opt {
        extra_any.push(c.clone());
    }

    if !extra_num.is_empty() {
        materialize_ts_columns(session, &extra_num)?;
    }
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[
                WeightKind::Frequency,
                WeightKind::Probability,
                WeightKind::Importance,
            ],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    let n = data.sample.n_kept();
    let trunc_vec: Vec<usize> = if let Some(c) = ll_const {
        vec![c; n]
    } else {
        let vals = kept_values(session, ll_var.as_deref().unwrap(), &data.sample)?;
        vals.into_iter()
            .map(|v| {
                if v < 0.0 || v.fract() != 0.0 {
                    Err(SessionError::runtime(
                        459,
                        "truncation point must be nonnegative integer",
                    ))
                } else {
                    Ok(v as usize)
                }
            })
            .collect::<Result<Vec<_>, _>>()?
    };

    for (&yi, &ti) in data.y.iter().zip(&trunc_vec) {
        if yi <= ti as f64 {
            return Err(SessionError::runtime(
                459,
                format!("{} must be greater than truncation point", data.depvar),
            ));
        }
    }
    let weight_kind = data.weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;

    let (off_vec, offset_macro) = build_offset_vec(
        session,
        &data.sample,
        offset.as_deref(),
        exposure.as_deref(),
    )?;
    let all_rows: Vec<usize> = (0..n).collect();
    let kept_cols = screen_collinear(&mut data.expanded, &all_rows, &data.w, false);
    let entries = gather_x(&data.expanded, &all_rows, &kept_cols);
    let px = kept_cols.len();
    let threads = likelihood_threads(n, session);
    let x = DesignRows::all(&entries, n, px).with_threads(threads);
    let cancel = session.cancel_token().clone();

    // Black-box Stata 19.5 (`trace`): the truncated Poisson model gives `e(ll_c)` and the slopes to
    // start from, the model without regressors the constant and the dispersion.
    let counts = Counts::new(&data.y, threads);
    let fit_from = |prob: &dyn MlProblem, b0| {
        maximize_along_ml(prob, b0, max_iter, &tolerances, false, &cancel)
    };
    let untruncated = PoissonMl {
        x: &x,
        counts: &counts,
        w: &data.w,
        off: &off_vec,
        n,
        p: px,
    };
    let truncated = ZtpMl {
        x: &x,
        counts: &counts,
        limits: trunc_vec.iter().any(|&t| t > 0).then_some(&trunc_vec[..]),
        w: &data.w,
        off: &off_vec,
        n,
        p: px,
    };
    let start = untruncated.start(&truncated, &entries, include_constant);
    let poisson = fit_from(&truncated, start)?;
    let ll_tpois = poisson.derivs.ll;
    // A `fit` that `or_from_elsewhere` checked, with the best of a few dispersions next to `b`.
    let checked = |prob: &TnbregMl, fit: MlFit, simpler: f64, runaway: bool, b: &[f64]| {
        let far = runaway || !(-6.0..=5.0).contains(&fit.b[prob.px]);
        let moderate = || {
            let starts = [-10.0, -5.0, -2.0, -1.0, 0.0, 1.0].map(|theta| {
                let start = [b, &[theta]].concat();
                (prob.loglik(&start).max(f64::NEG_INFINITY), start)
            });
            let best = starts.into_iter().max_by(|a, b| a.0.total_cmp(&b.0));
            best.map_or_else(Vec::new, |(_, start)| start)
        };
        let reach = |step: &[f64]| {
            let index = prob.x.dots_from(&step[..prob.px]);
            (0..n).fold(step[prob.px].abs(), |far, i| far.max(index(i, 0.0).abs()))
        };
        let call = MlCall {
            max_iter,
            tolerances: &tolerances,
            cancel: &cancel,
            reach: Some(&reach),
        };
        or_from_elsewhere(prob, fit, simpler, far, moderate, &call)
    };

    let prob = TnbregMl {
        disp,
        x: &x,
        counts: &counts,
        trunc: &trunc_vec,
        w: &data.w,
        off: &off_vec,
        n,
        px,
    };
    let mut start = poisson.b.clone();
    let (mut ll_0, mut runaway) = (None, false);
    if include_constant {
        let ones = vec![1.0; n];
        let prob0 = TnbregMl {
            x: &DesignRows::all(&ones, n, 1).with_threads(threads),
            px: 1,
            ..prob
        };
        let total = weighted_sum(data.y.iter().copied(), &data.w);
        let exposed = weighted_sum(off_vec.iter().map(|off| off.exp()), &data.w);
        let usual = (total / exposed).ln();
        let constant = fit_from(&prob0, vec![usual, 0.0])?;
        // The start of the full model is far out with it.
        runaway = constant.b[0] < usual - 3.0;
        // The mean of the linear predictor without the offset is that of the model without regressors.
        start[px - 1] = 0.0;
        let index = x.dots_from(&start);
        let slopes = weighted_sum((0..n).map(|i| index(i, 0.0)), &data.w);
        drop(index);
        let cons = constant.b[0] - slopes / data.w.iter().sum::<f64>();
        let with_slopes = [&start[..px - 1], &[cons, constant.b[1]]].concat();
        // Black-box: the better of the two, but Stata looks at the slopes without `ll()`, and never
        // takes them with constant dispersion or with frequency weights other than 1.
        let without_limit = TnbregMl {
            trunc: &vec![0; n],
            ..prob
        };
        let weighted =
            weight_kind == Some(WeightKind::Frequency) && data.w.iter().any(|&w| w != 1.0);
        let takes_slopes = matches!(disp, NbDispersion::Mean)
            && !weighted
            && without_limit.loglik(&with_slopes) > constant.derivs.ll;
        start = match takes_slopes {
            true => with_slopes,
            false => [&vec![0.0; px - 1][..], &constant.b].concat(),
        };
        let constant = checked(&prob0, constant, f64::NEG_INFINITY, runaway, &[usual])?;
        ll_0 = Some(constant.derivs.ll);
    } else {
        start.push(0.0);
    }
    let simpler = ll_0.map_or(ll_tpois, |ll_0| ll_0.max(ll_tpois));
    let fit = checked(&prob, fit_from(&prob, start)?, simpler, runaway, &poisson.b)?;
    let failed = !fit.converged && !explicit_iterate;

    let p = px + 1;
    let w_kind = data.weight.as_ref().map(|w| w.kind);
    let n_eff = effective_n(&data.w, &all_rows, w_kind);
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &data.sample, &all_rows)?),
        _ => None,
    };
    let scores = if needs_scores(&vce) {
        prob.scores(&fit.b)
    } else {
        Vec::new()
    };
    let (v_act, rank_act) = compute_vce(
        &fit.derivs.neg_h,
        &scores,
        &data.w,
        w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    let aux_name = match disp {
        NbDispersion::Mean => "lnalpha",
        NbDispersion::Constant => "lndelta",
    };
    let kx = data.expanded.spec.n_cols();
    let k_total = kx + 1;
    let mut act_cols = kept_cols.clone();
    act_cols.push(kx);
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let mut design = data.expanded.spec.clone();
    design.columns.push(aux_column_spec("/", aux_name));
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons: Vec<usize> = kept_cols
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [crate::estimation::factor::FittedComponent::Constant]
            )
        })
        .collect();
    let is_lr = matches!(vce, VceSpec::Oim | VceSpec::Opg) && include_constant && ll_0.is_some();
    let (chi2, df_m, p_val, chi2type) = if is_lr {
        let lr = (2.0 * (fit.derivs.ll - ll_0.unwrap())).max(0.0);
        let df = non_cons.len() as f64;
        (lr, df, chi2_tail(df, lr), "LR")
    } else {
        let (ws, wd, pw) = wald_model_test(
            &b_full,
            &v_full,
            k_total,
            &non_cons,
            p,
            clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        );
        (ws, wd, pw, "Wald")
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    if let Some(l0) = ll_0 {
        put(&mut scalars, "ll_0", l0);
        if l0.is_finite() && l0 != 0.0 {
            put(&mut scalars, "r2_p", 1.0 - fit.derivs.ll / l0);
        }
    } else {
        put(&mut scalars, "r2_p", f64::NAN);
    }
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 2.0);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 1.0);
    put(&mut scalars, "k_aux", 1.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", if failed { 430.0 } else { 0.0 });
    match disp {
        NbDispersion::Mean => put(&mut scalars, "alpha", fit.b[px].exp()),
        NbDispersion::Constant => put(&mut scalars, "delta", fit.b[px].exp()),
    }

    let llopt_canon = ll_var.as_deref().unwrap_or(&ll_str);
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "tnbreg"),
            ("cmdline", &format!("tnbreg {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "tnbreg_p"),
            ("title", "Truncated negative binomial regression"),
            ("llopt", llopt_canon),
            (
                "dispers",
                match disp {
                    NbDispersion::Mean => "mean",
                    NbDispersion::Constant => "constant",
                },
            ),
            ("vce", vce.stata_name()),
            ("chi2type", chi2type),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if matches!(vce, VceSpec::Oim | VceSpec::Opg) {
        let chi2_c = (2.0 * (fit.derivs.ll - ll_tpois)).max(0.0);
        put(&mut scalars, "ll_c", ll_tpois);
        put(&mut scalars, "chi2_c", chi2_c);
        macros.insert("chi2_ct".to_string(), "LR".to_string());
    }
    if let Some(off_m) = offset_macro {
        macros.insert("offset".to_string(), off_m);
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        _ => {}
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let res = EstimationResult {
        cmd: "tnbreg".to_string(),
        depvar: data.depvar,
        title: "Truncated negative binomial regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: data.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::PoissonExp,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)?;
    not_converged(failed)
}

// ---------------------------------------------------------------------------------------------
// 5. tobit — Censored normal regression (Stata 19.5 `/var(e.<depvar>)` parameterization)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CensorKind {
    Uncensored,
    Left,
    Right,
}

/// Rows that [`accumulate_weighted_xtx`] sums up before it adds them to the cells.
pub(crate) const XTX_BLOCK: usize = 256;

/// Add `X' diag(w) X` of at most [`XTX_BLOCK`] rows to the upper triangle of `h`. `wx_buf` has room
/// for the rows.
pub(crate) fn add_xtx_block(h: &mut faer::Mat<f64>, x: &[f64], w: &[f64], wx_buf: &mut [f64]) {
    let (px, len) = (h.nrows(), w.len());
    let wx = &mut wx_buf[..len * px];
    for (r, &w) in w.iter().enumerate() {
        let dst = &mut wx[r * px..(r + 1) * px];
        if w == 0.0 {
            dst.fill(0.0);
        } else {
            for (d, &s) in dst.iter_mut().zip(&x[r * px..(r + 1) * px]) {
                *d = w * s;
            }
        }
    }
    // `len x px` row-major is memory-identical to `px x len` column-major (`X^T`).
    let xt_ref = faer::MatRef::from_column_major_slice(x, px, len);
    let bt_ref = faer::MatRef::from_column_major_slice(wx, px, len);
    faer::linalg::matmul::triangular::matmul(
        h.as_mut(),
        faer::linalg::matmul::triangular::BlockStructure::TriangularUpper,
        faer::Accum::Add,
        xt_ref,
        faer::linalg::matmul::triangular::BlockStructure::Rectangular,
        bt_ref.transpose(),
        faer::linalg::matmul::triangular::BlockStructure::Rectangular,
        1.0,
        faer::Par::Seq,
    );
}

/// Accumulate `sum_{i=0..n} row_weights[i] * x_i * x_i^T` into the zero-initialized leading
/// `px x px` block of `neg_h` (row stride `p_stride >= px`), mirroring upper to lower triangle.
/// Uses chunked `faer` triangular GEMM (`Par::Seq`) for `px >= 8` and [`add_few_squares`] for
/// fewer columns.
pub(crate) fn accumulate_weighted_xtx(
    x: &[f64],
    n: usize,
    px: usize,
    row_weights: &[f64],
    neg_h: &mut [f64],
    p_stride: usize,
) {
    debug_assert_eq!(x.len(), n * px);
    debug_assert_eq!(row_weights.len(), n);
    debug_assert!(p_stride >= px);
    debug_assert!(neg_h.len() >= px * p_stride);
    if n == 0 || px == 0 {
        return;
    }
    if px < FEW_SQUARES {
        return add_few_squares(x, px, row_weights, neg_h, p_stride);
    }
    let mut h_mat = faer::Mat::<f64>::zeros(px, px);
    let mut wx_buf = vec![0.0f64; XTX_BLOCK.min(n) * px];
    for (x, w) in x.chunks(XTX_BLOCK * px).zip(row_weights.chunks(XTX_BLOCK)) {
        add_xtx_block(&mut h_mat, x, w, &mut wx_buf);
    }
    for a in 0..px {
        neg_h[a * p_stride + a] += h_mat[(a, a)];
        for c in (a + 1)..px {
            let v = neg_h[a * p_stride + c] + h_mat[(a, c)];
            neg_h[a * p_stride + c] = v;
            neg_h[c * p_stride + a] = v;
        }
    }
}

/// Olsen (1978) globally strictly concave parameterization for Tobit:
/// `gamma = beta / sigma`, `h = 1 / sigma > 0` (`ln_h = ln(1 / sigma)`).
/// For `[aweight]`, `aw_sqrt[i] = sqrt(w_norm[i])` scales observation precision `h_i = h * aw_sqrt[i]`
/// while `w[i] = 1.0`.
struct TobitOlsenMl<'a> {
    x: DesignRows<'a>,
    y: &'a [f64],
    kind: &'a [CensorKind],
    bound: &'a [f64],
    w: &'a [f64],
    aw_sqrt: &'a [f64],
    off: &'a [f64],
    n: usize,
    px: usize,
}

impl MlProblem for TobitOlsenMl<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }

    fn loglik(&self, theta: &[f64]) -> f64 {
        let ln_h = theta[self.px];
        if !(-30.0..=30.0).contains(&ln_h) {
            return f64::NEG_INFINITY;
        }
        let mut ll = 0.0;
        let h = ln_h.exp();
        let index = self.x.index(&theta[..self.px]);
        for i in 0..self.n {
            let a = self.aw_sqrt[i];
            let xg = index.at(i, h * self.off[i]);
            let li = match self.kind[i] {
                CensorKind::Uncensored => {
                    let z = a * (h * self.y[i] - xg);
                    -LN_SQRT_2PI + ln_h + a.ln() - 0.5 * z * z
                }
                CensorKind::Left => ln_norm_cdf(a * (h * self.bound[i] - xg)),
                CensorKind::Right => ln_norm_cdf(a * (xg - h * self.bound[i])),
            };
            if !li.is_finite() {
                return f64::NEG_INFINITY;
            }
            ll += self.w[i] * li;
        }
        ll
    }

    fn derivs(&self, theta: &[f64]) -> MlDerivs {
        let p = self.px + 1;
        let ln_h = theta[self.px];
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        if !(-30.0..=30.0).contains(&ln_h) {
            return MlDerivs {
                ll: f64::NEG_INFINITY,
                grad,
                neg_h: vec![0.0; p * p],
            };
        }
        let mut h_row_w = vec![0.0; self.n];
        // The cells of `ln_h`.
        let mut last = vec![0.0; p];
        let h = ln_h.exp();
        let index = self.x.index(&theta[..self.px]);
        for (i, hw) in h_row_w.iter_mut().enumerate() {
            let a = self.aw_sqrt[i];
            let a2 = a * a;
            let xg = index.at(i, h * self.off[i]);
            let (li, d_xg, d_lnh, nh_gg, nh_gh, nh_hh) = match self.kind[i] {
                CensorKind::Uncensored => {
                    let hy_m_ho = a * h * (self.y[i] - self.off[i]);
                    let z = a * (h * self.y[i] - xg);
                    let li = -LN_SQRT_2PI + ln_h + a.ln() - 0.5 * z * z;
                    let d_xg = a * z;
                    let d_lnh = 1.0 - z * hy_m_ho;
                    (
                        li,
                        d_xg,
                        d_lnh,
                        a2,
                        -a * hy_m_ho,
                        hy_m_ho * hy_m_ho + z * hy_m_ho,
                    )
                }
                CensorKind::Left => {
                    let hb_m_ho = a * h * (self.bound[i] - self.off[i]);
                    let z = a * (h * self.bound[i] - xg);
                    let (li, lam, dlam) = ln_norm_cdf_inv_mills_and_deriv(z);
                    let d = -dlam;
                    let d_xg = -a * lam;
                    let d_lnh = lam * hb_m_ho;
                    let nh_gg = a2 * d;
                    let nh_gh = -a * d * hb_m_ho;
                    let nh_hh = d * hb_m_ho * hb_m_ho - lam * hb_m_ho;
                    (li, d_xg, d_lnh, nh_gg, nh_gh, nh_hh)
                }
                CensorKind::Right => {
                    let hb_m_ho = a * h * (self.bound[i] - self.off[i]);
                    let z = a * (xg - h * self.bound[i]);
                    let (li, lam, dlam) = ln_norm_cdf_inv_mills_and_deriv(z);
                    let d = -dlam;
                    let d_xg = a * lam;
                    let d_lnh = -lam * hb_m_ho;
                    let nh_gg = a2 * d;
                    let nh_gh = -a * d * hb_m_ho;
                    let nh_hh = d * hb_m_ho * hb_m_ho + lam * hb_m_ho;
                    (li, d_xg, d_lnh, nh_gg, nh_gh, nh_hh)
                }
            };
            let wi = self.w[i];
            ll += wi * li;
            grad[self.px] += wi * d_lnh;
            last[self.px] += wi * nh_hh;
            *hw = wi * nh_gg;
            self.x.add_row(i, wi * d_xg, 1.0, &mut grad[..self.px]);
            self.x.add_row(i, wi * nh_gh, 1.0, &mut last[..self.px]);
        }
        let neg_h = bordered(&self.x.weighted_xtx(&h_row_w), &last);
        MlDerivs { ll, grad, neg_h }
    }
}

/// [`TobitOlsenMl`] in the coordinates of the results, `(beta, var(e.depvar))`.
///
/// Black-box Stata 19.5 (`iterate(#)`): `tobit` takes its steps here. Where a level is always
/// censored, its coefficient depends on the steps.
struct TobitVarMl<'a> {
    olsen: &'a TobitOlsenMl<'a>,
    /// The squares of `olsen.aw_sqrt`.
    aw: &'a [f64],
}

impl MlProblem for TobitVarMl<'_> {
    fn dim(&self) -> usize {
        self.olsen.dim()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let (beta, var) = b.split_at(self.olsen.px);
        if var[0].is_nan() || var[0] <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let h = 1.0 / var[0].sqrt();
        let mut theta: Vec<f64> = beta.iter().map(|b| b * h).collect();
        theta.push(h.ln());
        self.olsen.loglik(&theta)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let TobitOlsenMl {
            ref x,
            y,
            kind,
            bound,
            w,
            off,
            n,
            px,
            ..
        } = *self.olsen;
        let (neg_h, scores) = tobit_var_hessian_and_scores(
            x,
            y,
            kind,
            bound,
            w,
            self.aw,
            off,
            n,
            px,
            &b[..px],
            b[px],
        );
        let mut grad = vec![0.0; px + 1];
        for (row, w) in scores.chunks_exact(px + 1).zip(w) {
            grad.iter_mut().zip(row).for_each(|(g, s)| *g += w * s);
        }
        let ll = self.loglik(b);
        MlDerivs { ll, grad, neg_h }
    }
}

/// `xtx` with the row and the column `last` behind it.
fn bordered(xtx: &[f64], last: &[f64]) -> Vec<f64> {
    let p = last.len();
    let px = p - 1;
    let mut out = vec![0.0; p * p];
    for (a, &cell) in last.iter().enumerate() {
        if a < px {
            out[a * p..][..px].copy_from_slice(&xtx[a * px..][..px]);
        }
        (out[a * p + px], out[px * p + a]) = (cell, cell);
    }
    out
}

/// Compute exact negative Hessian and per-obs scores of Tobit in Stata 19.5 `(beta, var = sigma^2)` space.
/// `aw[i]` is the variance-precision multiplier (`w_norm[i]` for `[aweight]`, `1.0` otherwise),
/// while `w[i]` is the likelihood multiplier (`1.0` for `[aweight]`, `data.w[i]` otherwise).
#[allow(clippy::too_many_arguments)]
fn tobit_var_hessian_and_scores(
    x: &DesignRows<'_>,
    y: &[f64],
    kind: &[CensorKind],
    bound: &[f64],
    w: &[f64],
    aw: &[f64],
    off: &[f64],
    n: usize,
    px: usize,
    beta: &[f64],
    var: f64,
) -> (Vec<f64>, Vec<f64>) {
    let p = px + 1;
    let sigma = var.sqrt();
    let index = x.index(beta);
    let mut scores = Vec::with_capacity(n * p);
    let mut h_row_w = vec![0.0; n];
    // The cells of the variance.
    let mut last = vec![0.0; p];
    for i in 0..n {
        let mu = index.at(i, off[i]);
        let awi = aw[i];
        let var_i = var / awi;
        let sigma_i = sigma / awi.sqrt();
        let (d_mu, d_v, nh_mm, nh_mv, nh_vv) = match kind[i] {
            CensorKind::Uncensored => {
                let r = y[i] - mu;
                let r2 = r * r;
                let d_mu = r / var_i;
                let d_v = (awi * r2 - var) / (2.0 * var * var);
                let nh_mm = 1.0 / var_i;
                let nh_mv = awi * r / (var * var);
                let nh_vv = (2.0 * awi * r2 - var) / (2.0 * var * var * var);
                (d_mu, d_v, nh_mm, nh_mv, nh_vv)
            }
            CensorKind::Left => {
                let z = (bound[i] - mu) / sigma_i;
                let (_, lam, dlam) = ln_norm_cdf_inv_mills_and_deriv(z);
                let d = -dlam;
                let d_mu = -lam / sigma_i;
                let d_v = -lam * z / (2.0 * var);
                let nh_mm = d / var_i;
                let nh_mv = -(lam - d * z) / (2.0 * var * sigma_i);
                let nh_vv = -(3.0 * lam * z - d * z * z) / (4.0 * var * var);
                (d_mu, d_v, nh_mm, nh_mv, nh_vv)
            }
            CensorKind::Right => {
                let z = (mu - bound[i]) / sigma_i;
                let (_, lam, dlam) = ln_norm_cdf_inv_mills_and_deriv(z);
                let d = -dlam;
                let d_mu = lam / sigma_i;
                let d_v = -lam * z / (2.0 * var);
                let nh_mm = d / var_i;
                let nh_mv = (lam - d * z) / (2.0 * var * sigma_i);
                let nh_vv = -(3.0 * lam * z - d * z * z) / (4.0 * var * var);
                (d_mu, d_v, nh_mm, nh_mv, nh_vv)
            }
        };
        let wi = w[i];
        h_row_w[i] = wi * nh_mm;
        scores.extend(x.row(i).iter().map(|x| d_mu * x));
        scores.push(d_v);
        x.add_row(i, wi * nh_mv, 1.0, &mut last[..px]);
        last[px] += wi * nh_vv;
    }
    (bordered(&x.weighted_xtx(&h_row_w), &last), scores)
}

#[derive(Debug, Clone)]
enum BoundOpt {
    None,
    Const(f64),
    Var(String),
}

/// A limit of `truncreg`.
fn parse_bound_opt(session: &StataSession, t: &str) -> BoundOpt {
    if let Ok(v) = t.parse::<f64>()
        && v.is_finite()
    {
        return BoundOpt::Const(v);
    }
    BoundOpt::Var(resolve_single_var(session, t))
}

/// Execute `tobit depvar [indepvars] [if] [in] [weight] [, ll[(#)] ul[(#)] options]`.
pub fn exec_tobit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    settle(session, |session| {
        with_ts_columns(session, true, |session| exec_tobit_inner(session, rest))
    })
}

fn exec_tobit_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut ll_opt = LimitOption::None;
    let mut ul_opt = LimitOption::None;
    let mut include_constant = true;
    let mut offset: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "ll" {
            ll_opt.read(session, "ll", arg.as_deref())?;
        } else if lower == "ul" {
            ul_opt.read(session, "ul", arg.as_deref())?;
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset = Some(resolve_single_var(session, v));
        } else if lower == "vce" {
            vce_builder.set_vce(parse_vce(arg.as_deref().unwrap_or(""))?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            explicit_iterate = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) || lower == "collinear" || lower == "from" {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_cmd(session, "tobit", main_raw, level, display)? {
        return Ok(());
    }

    let tolerances = MlTolerances::from_options(opts_raw)?;
    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let mut extra_num = Vec::new();
    if let Some(ref v) = offset {
        extra_num.push(v.clone());
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(ref c)) = vce_opt {
        extra_any.push(c.clone());
    }

    if !extra_num.is_empty() {
        materialize_ts_columns(session, &extra_num)?;
    }
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[
                WeightKind::Analytic,
                WeightKind::Frequency,
                WeightKind::Probability,
                WeightKind::Importance,
            ],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;
    // Black-box Stata 19.5: a list like `2.f 3.f` has the base level that it has in `melogit`, but
    // not with `vce(bootstrap)`, nor under `version 14` and before, where an older `tobit` runs.
    if !session.in_vce_bootstrap
        && session.version_num() >= 15.0
        && let Some(terms) =
            with_own_bases(session.dataset(), &data.parsed_rhs, &data.expanded.spec)
    {
        data.expanded = expand_design_matrix(
            session.dataset(),
            &data.sample,
            &terms,
            &data.depvar,
            include_constant,
        )?;
    }

    let weight_kind = data.weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;

    let n = data.sample.n_kept();
    // Normalize analytic weights to sum to N (Stata aweight convention for ML).
    if data
        .weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Analytic)
    {
        let wsum: f64 = data.w.iter().sum();
        if wsum > 0.0 {
            let scale = (n as f64) / wsum;
            for wi in &mut data.w {
                *wi *= scale;
            }
        }
    }

    let (off_vec, offset_macro) = build_offset_vec(session, &data.sample, offset.as_deref(), None)?;

    let limits = CensorLimits::new(session, [&ll_opt, &ul_opt], &data.sample, || {
        // Black-box: rows without a cluster or an offset are not in the fit, but they count here.
        let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Analytic)?;
        let (_, if_expr, in_range) = extract_if_in(&body)?;
        let mut needed = data.parsed_rhs.referenced_variables();
        needed.push(data.depvar.clone());
        let spec = SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: needed,
            required_any_type_vars: Vec::new(),
            weight,
        };
        outcome_range(session, &data.depvar, &spec)
    })?;

    let mut kind = vec![CensorKind::Uncensored; n];
    let mut bound = vec![0.0; n];
    let mut n_lc = 0.0;
    let mut n_rc = 0.0;
    let mut n_unc = 0.0;
    let w_kind = data.weight.as_ref().map(|w| w.kind);
    let is_fw = w_kind == Some(WeightKind::Frequency);
    for i in 0..n {
        let wi = if is_fw { data.w[i] } else { 1.0 };
        match limits.side(i, data.y[i]).ok_or_else(infeasible)? {
            TobitCensor::Uncensored => n_unc += wi,
            TobitCensor::Left(limit) => {
                (kind[i], bound[i]) = (CensorKind::Left, limit);
                n_lc += wi;
            }
            TobitCensor::Right(limit) => {
                (kind[i], bound[i]) = (CensorKind::Right, limit);
                n_rc += wi;
            }
        }
    }
    // Black-box: `metobit` can start where the two limits are the same number, `tobit` cannot.
    if n_unc == 0.0 && (n_lc == 0.0 || n_rc == 0.0 || limits.meet()) {
        return Err(infeasible());
    }

    let all_rows: Vec<usize> = (0..n).collect();
    let kept_cols = screen_collinear(&mut data.expanded, &all_rows, &data.w, false);
    let x = gather_x(&data.expanded, &all_rows, &kept_cols);
    let px = kept_cols.len();
    let cancel = session.cancel_token().clone();

    // Black-box Stata 19.5 (`iterate(0)`): least squares, where an outcome beyond a limit counts as
    // that limit, and the variance of the residuals around their mean.
    let within = |i: usize| match kind[i] {
        CensorKind::Uncensored => data.y[i],
        CensorKind::Left | CensorKind::Right => bound[i],
    };
    let y_adj: Vec<f64> = (0..n).map(|i| within(i) - off_vec[i]).collect();
    let wsum: f64 = data.w.iter().sum();
    let mean_of = |values: &mut dyn Iterator<Item = f64>| {
        values.zip(&data.w).map(|(v, w)| v * w).sum::<f64>() / wsum
    };
    let start = |x: &[f64], px: usize| {
        let mut b = weighted_ols(x, &y_adj, &data.w, n, px).unwrap_or_else(|| vec![0.0; px]);
        let residuals: Vec<f64> = (0..n)
            .map(|i| {
                let row = &x[i * px..(i + 1) * px];
                y_adj[i] - row.iter().zip(&b).map(|(x, b)| x * b).sum::<f64>()
            })
            .collect();
        let center = mean_of(&mut residuals.iter().copied());
        b.push(mean_of(&mut residuals.iter().map(|r| (r - center).powi(2))));
        b
    };

    let is_aw = w_kind == Some(WeightKind::Analytic);
    let w_like: Vec<f64> = if is_aw { vec![1.0; n] } else { data.w.clone() };
    let aw_vec: Vec<f64> = if is_aw { data.w.clone() } else { vec![1.0; n] };
    let aw_sqrt: Vec<f64> = aw_vec.iter().map(|&v| v.sqrt()).collect();
    let vce_w_kind = if is_aw { None } else { w_kind };

    let prob = TobitOlsenMl {
        x: DesignRows::of(&x, n, px, likelihood_threads(n, session)),
        y: &data.y,
        kind: &kind,
        bound: &bound,
        w: &w_like,
        aw_sqrt: &aw_sqrt,
        off: &off_vec,
        n,
        px,
    };
    let in_results = TobitVarMl {
        olsen: &prob,
        aw: &aw_vec,
    };
    let fit = maximize_along_ml(
        &in_results,
        start(&x, px),
        max_iter,
        &tolerances,
        false,
        &cancel,
    )?;
    let failed = !fit.converged && !explicit_iterate;
    let var_hat = fit.b[px];
    let beta_hat = fit.b[..px].to_vec();

    // Black-box Stata 19.5: the model without regressors takes the same path, also under `iterate()`.
    let ll_0 = {
        let ones = vec![1.0; n];
        let px0 = usize::from(include_constant);
        let prob0 = TobitOlsenMl {
            x: DesignRows::all(&ones, n, px0),
            y: &data.y,
            kind: &kind,
            bound: &bound,
            w: &w_like,
            aw_sqrt: &aw_sqrt,
            off: &off_vec,
            n,
            px: px0,
        };
        let in_results = TobitVarMl {
            olsen: &prob0,
            aw: &aw_vec,
        };
        let b0 = start(&ones[..n * px0], px0);
        maximize_along_ml(&in_results, b0, max_iter, &tolerances, false, &cancel)?
            .derivs
            .ll
    };

    // Exact VCE in Stata 19.5 `(beta, var(e.depvar))` coordinates
    let p = px + 1;
    let (neg_h_var, scores_var) = tobit_var_hessian_and_scores(
        &prob.x, &data.y, &kind, &bound, &w_like, &aw_vec, &off_vec, n, px, &beta_hat, var_hat,
    );
    let n_eff = effective_n(&data.w, &all_rows, w_kind);
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &data.sample, &all_rows)?),
        _ => None,
    };
    let (v_act, rank_act) = compute_vce(
        &neg_h_var,
        &scores_var,
        &w_like,
        vce_w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    let mut b_act = beta_hat;
    b_act.push(var_hat);

    // Stata 19.5 `tobit, noconstant` keeps a zero-constrained `(depvar:_cons)` column right
    // before `/:var(e.<depvar>)` so positional reads of `e(b)`/`e(V)` match Stata's exact shape.
    let mut design = data.expanded.spec.clone();
    if !include_constant {
        let mut cons_col = aux_column_spec(&data.depvar, "_cons");
        cons_col.is_omitted = true;
        design.columns.push(cons_col);
    }
    let kx = design.n_cols();
    let k_total = kx + 1;
    let mut act_cols = kept_cols.clone();
    act_cols.push(kx);
    let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);

    let var_term = format!("var(e.{})", data.depvar);
    design.columns.push(aux_column_spec("/", &var_term));
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons: Vec<usize> = kept_cols
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [crate::estimation::factor::FittedComponent::Constant]
            )
        })
        .collect();
    let is_lr = matches!(vce, VceSpec::Oim | VceSpec::Opg) && include_constant;
    let (df_m, f_or_lr, p_val) = if is_lr {
        let lr = (2.0 * (fit.derivs.ll - ll_0)).max(0.0);
        let df = non_cons.len() as f64;
        (df, lr, chi2_tail(df, lr))
    } else if let Some((_, n_cl)) = clusters
        && n_cl <= non_cons.len()
    {
        let df = n_cl.saturating_sub(1) as f64;
        (df, f64::NAN, f64::NAN)
    } else {
        let (w_stat, w_df) = wald(&b_full, &v_full, k_total, &non_cons);
        let f_stat = if w_df > 0 {
            w_stat / (w_df as f64)
        } else {
            f64::NAN
        };
        (w_df as f64, f_stat, f64::NAN)
    };
    let n_non_slope = usize::from(include_constant) + 1;
    let df_r = if clusters.is_some() {
        (n_eff - (rank_act as f64 - n_non_slope as f64)).max(1.0)
    } else {
        (n_eff - df_m).max(1.0)
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_unc", n_unc);
    put(&mut scalars, "N_lc", n_lc);
    put(&mut scalars, "N_rc", n_rc);
    put(&mut scalars, "ll", fit.derivs.ll);
    put(&mut scalars, "ll_0", ll_0);
    if ll_0.is_finite() && ll_0 != 0.0 {
        put(&mut scalars, "r2_p", 1.0 - fit.derivs.ll / ll_0);
    }
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "df_r", df_r);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 2.0);
    put(&mut scalars, "k_dv", 1.0);
    put(&mut scalars, "k_aux", 1.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", if failed { 430.0 } else { 0.0 });

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "tobit"),
            ("cmdline", &format!("tobit {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "tobit_p"),
            ("title", "Tobit regression"),
            ("method", "ml"),
            ("vce", vce.stata_name()),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );

    if is_lr {
        put(&mut scalars, "chi2", f_or_lr);
        put(&mut scalars, "p", p_val);
        macros.insert("chi2type".to_string(), "LR".to_string());
    } else {
        put(&mut scalars, "F", f_or_lr);
        put(
            &mut scalars,
            "p",
            if f_or_lr.is_finite() {
                f_tail(df_m, df_r, f_or_lr)
            } else {
                f64::NAN
            },
        );
    }

    limits.put_macros(&mut macros);
    if let Some(off_m) = offset_macro {
        macros.insert("offset".to_string(), off_m);
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        _ => {}
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let res = EstimationResult {
        cmd: "tobit".to_string(),
        depvar: data.depvar,
        title: "Tobit regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: data.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)?;
    not_converged(failed)
}

// ---------------------------------------------------------------------------------------------
// 6. intreg — Interval regression
// ---------------------------------------------------------------------------------------------

struct IntregMl<'a> {
    x: &'a DesignRows<'a>,
    /// With `het()` the regressors of the logarithm of sigma, otherwise that is one parameter.
    het: Option<&'a DesignRows<'a>>,
    /// The parameters of the logarithm of sigma.
    pz: usize,
    known: &'a [Known],
    w: &'a [f64],
    /// The square root of the analytic weight of each row, and its logarithm.
    aw_sqrt: &'a [f64],
    ln_aw_sqrt: &'a [f64],
    off: &'a [f64],
    n: usize,
    px: usize,
}

impl IntregMl<'_> {
    /// The log likelihood of the `rows`, and in a block of six columns the derivatives of
    /// [`Normals::rows`]; and how many rows have one.
    fn rows<const K: usize>(&self, b: &[f64], rows: Range<usize>, terms: &mut Block<K>) -> usize {
        let mut normals = Normals {
            mu: index_of(self.x, b, self.off, &rows),
            ln_s: [0.0; ROWS],
            inv_s: [0.0; ROWS],
        };
        let Normals { ln_s, inv_s, .. } = &mut normals;
        let mut good = [true; ROWS];
        if let Some(het) = self.het {
            het.add_dots(rows.clone(), &b[self.px..], &mut ln_s[..rows.len()]);
            for (k, i) in rows.clone().enumerate() {
                good[k] = Self::is_inside(ln_s[k]);
                inv_s[k] = 1.0 / (ln_s[k].exp() / self.aw_sqrt[i]);
                ln_s[k] -= self.ln_aw_sqrt[i];
            }
        } else {
            let own = b[self.px];
            let s = own.exp();
            for (k, i) in rows.clone().enumerate() {
                ln_s[k] = own - self.ln_aw_sqrt[i];
                inv_s[k] = 1.0 / (s / self.aw_sqrt[i]);
            }
        }
        normals.rows(&self.known[rows.clone()], terms);
        rows_before(rows.len(), |k| good[k] & terms[0][k].is_finite())
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let Some(het) = self.het else {
            return index_scores::<6>(self.x, self.n, self.px, |rows, terms| {
                self.rows(b, rows, terms)
            });
        };
        let mut scores = Vec::with_capacity(self.n * self.dim());
        let compute = |rows: Range<usize>, terms: &mut Block<6>| {
            self.rows(b, rows.clone(), terms);
            rows.len()
        };
        in_row_order(self.n, self.x.threads(), compute, |rows, terms| {
            for (k, i) in rows.enumerate() {
                let (d_mu, d_ls) = (terms[1][k], terms[2][k]);
                scores.extend(self.x.row(i).iter().map(|x| d_mu * x));
                scores.extend(het.row(i).iter().map(|z| d_ls * z));
            }
        });
        scores
    }

    /// [`MlProblem::derivs`] with the regressors `het`.
    fn het_derivs(&self, b: &[f64], het: &DesignRows<'_>) -> MlDerivs {
        let (px, p) = (self.px, self.dim());
        let mut sums = MlDerivs {
            ll: 0.0,
            ..no_derivs(p)
        };
        let compute = |rows: Range<usize>, terms: &mut Block<6>| {
            let good = self.rows(b, rows.clone(), terms);
            multiply_all(terms, &self.w[rows]);
            good
        };
        let add = |cells: &mut [f64], f: f64, row: &[f64]| {
            cells
                .iter_mut()
                .zip(row)
                .for_each(|(cell, v)| *cell += f * v);
        };
        let all = in_row_order(self.n, self.x.threads(), compute, |rows, terms| {
            for (k, i) in rows.enumerate() {
                let [ll, d_mu, d_ls, h_mm, h_ms, h_ss] = terms.each_ref().map(|v| v[k]);
                let (x, z) = (self.x.row(i), het.row(i));
                sums.ll += ll;
                add(&mut sums.grad[..px], d_mu, &x);
                add(&mut sums.grad[px..], d_ls, &z);
                for (a, xa) in x.iter().enumerate() {
                    let cells = &mut sums.neg_h[a * p..(a + 1) * p];
                    add(&mut cells[a..px], h_mm * xa, &x[a..]);
                    add(&mut cells[px..], h_ms * xa, &z);
                }
                for (a, za) in z.iter().enumerate() {
                    let cells = &mut sums.neg_h[(px + a) * p..(px + a + 1) * p];
                    add(&mut cells[px + a..], h_ss * za, &z[a..]);
                }
            }
        });
        if !all {
            return no_derivs(p);
        }
        mirror_upper(&mut sums.neg_h, p);
        sums
    }

    /// Whether the likelihood is known at the logarithm `ln_s` of the standard deviation.
    fn is_inside(ln_s: f64) -> bool {
        ln_s.is_finite() && ln_s.abs() <= 30.0
    }
}

impl MlProblem for IntregMl<'_> {
    fn dim(&self) -> usize {
        self.px + self.pz
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        if self.het.is_none() && !Self::is_inside(b[self.px]) {
            return f64::NEG_INFINITY;
        }
        sum_in_order(self.n, self.x.threads(), |rows, terms| {
            let good = self.rows(b, rows.clone(), terms);
            multiply(&mut terms[0], &self.w[rows]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        if let Some(het) = self.het {
            return self.het_derivs(b, het);
        }
        if !Self::is_inside(b[self.px]) {
            return no_derivs(self.dim());
        }
        index_derivs(self.x, self.n, self.px, |rows, terms| {
            let good = self.rows(b, rows.clone(), terms);
            multiply_all(terms, &self.w[rows]);
            good
        })
    }
}

/// Execute `intreg depvar1 depvar2 [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_intreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_intreg_inner(session, rest))
}

fn exec_intreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut include_constant = true;
    let mut offset: Option<String> = None;
    let mut het_raw: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "noconstant", 6) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "het", 1) && het_raw.is_none() && arg.is_some() {
            het_raw = arg;
        } else if lower == "vce" {
            vce_builder.set_vce(parse_vce(arg.as_deref().unwrap_or(""))?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) || lower == "collinear" || lower == "from" {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_cmd(session, "intreg", main_raw, level, display)? {
        return Ok(());
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Analytic)?;
    let weight_kind = weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let (lead, rhs_raw) = split_leading_tokens(varlist_raw.trim(), 2);
    let dep1_raw = *lead
        .first()
        .ok_or_else(|| SessionError::runtime(100, "varlist required"))?;
    let dep2_raw = *lead
        .get(1)
        .ok_or_else(|| SessionError::runtime(102, "too few variables specified"))?;

    let dep1 = resolve_single_var(session, dep1_raw);
    let dep2 = resolve_single_var(session, dep2_raw);
    let rhs_expanded = expand_plain_wildcards(session.dataset(), rhs_raw)?;
    let parsed_rhs = parse_factor_varlist(&rhs_expanded)?;
    // `het(varlist [, noconstant])`: the log of sigma is linear in the list. Black-box Stata 19.5:
    // without a variable there is nothing to model.
    let (het_list, het_options) = split_options(het_raw.as_deref().unwrap_or(""));
    let mut het_constant = true;
    for OptionToken { name, arg, .. } in split_option_tokens(het_options) {
        if !abbrev(&name, "noconstant", 6) || arg.is_some() {
            return Err(SessionError::option_not_allowed(&name));
        }
        het_constant = false;
    }
    let parsed_het = match het_list.trim() {
        "" if !het_constant => return Err(SessionError::runtime(100, "varlist required")),
        "" => None,
        list => {
            let list = expand_plain_wildcards(session.dataset(), list)?;
            Some(parse_factor_varlist(&list)?)
        }
    };
    let mut ts_terms = vec![dep1.clone(), dep2.clone()];
    ts_terms.extend(parsed_rhs.referenced_variables());
    ts_terms.extend(parsed_het.iter().flat_map(|het| het.referenced_variables()));
    materialize_ts_columns(session, &ts_terms)?;

    // Validate dep1 & dep2 exist and are numeric, but DO NOT listwise-delete when only one is missing!
    for dv in [&dep1, &dep2] {
        let var = session
            .dataset()
            .variable(dv)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {dv} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {dv} is string; numeric variable required"
            )));
        }
    }

    let mut req_num = parsed_rhs.referenced_variables();
    req_num.extend(parsed_het.iter().flat_map(|het| het.referenced_variables()));
    if let Some(ref v) = offset {
        req_num.push(v.clone());
    }
    let mut req_any = Vec::new();
    if let VceSpec::Cluster(ref c) = vce {
        req_any.push(c.clone());
    }

    let base_sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: req_num,
            required_any_type_vars: req_any,
            weight: weight.clone(),
        },
    )?;

    // Exclude rows where BOTH dep1 and dep2 are missing; classify remaining rows.
    let col1 = session.dataset().variable(&dep1).unwrap().data();
    let col2 = session.dataset().variable(&dep2).unwrap().data();
    let mut dropped = Vec::new();
    let mut known = Vec::new();
    let mut y_mid = Vec::new();
    let mut n_unc = 0.0;
    let mut n_lc = 0.0;
    let mut n_rc = 0.0;
    let mut n_int = 0.0;
    let w_kind = weight.as_ref().map(|w| w.kind);
    let is_fw = w_kind == Some(WeightKind::Frequency);

    for (ki, &orig_row) in base_sample.kept_rows().iter().enumerate() {
        let v1 = match col1.get_num(orig_row) {
            Some(crate::dataset::StataNum::Finite(v)) => Some(v),
            _ => None,
        };
        let v2 = match col2.get_num(orig_row) {
            Some(crate::dataset::StataNum::Finite(v)) => Some(v),
            _ => None,
        };
        let wi = if is_fw {
            base_sample.weights().map_or(1.0, |ws| ws[ki])
        } else {
            1.0
        };
        match (v1, v2) {
            (None, None) => dropped.push(ki),
            (None, Some(u)) => {
                known.push(Known::Left(u));
                y_mid.push(u);
                n_lc += wi;
            }
            (Some(l), None) => {
                known.push(Known::Right(l));
                y_mid.push(l);
                n_rc += wi;
            }
            (Some(l), Some(u)) => {
                if l > u {
                    return Err(SessionError::runtime(
                        498,
                        format!("observations with {dep1} > {dep2} not allowed"),
                    ));
                }
                if (u - l).abs() == 0.0 {
                    known.push(Known::Point(l));
                    y_mid.push(l);
                    n_unc += wi;
                } else {
                    known.push(Known::Interval(l, u));
                    y_mid.push(0.5 * (l + u));
                    n_int += wi;
                }
            }
        }
    }

    let solver_map = base_sample.project_solver_drops(&dropped)?;
    let n = solver_map.n_solver();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let sample = crate::estimation::sample::SampleIndexMap::from_kept_rows(
        base_sample.original_n_obs(),
        solver_map.solver_to_original().to_vec(),
    );
    let mut w = solver_map
        .solver_weights()
        .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    if w_kind == Some(WeightKind::Analytic) {
        let wsum: f64 = w.iter().sum();
        if wsum > 0.0 {
            let s = (n as f64) / wsum;
            for wi in &mut w {
                *wi *= s;
            }
        }
    }

    let mut expanded = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_rhs,
        "model",
        include_constant,
    )?;
    let (off_vec, offset_macro) = build_offset_vec(session, &sample, offset.as_deref(), None)?;
    let all_rows: Vec<usize> = (0..n).collect();
    let kept_cols = screen_collinear(&mut expanded, &all_rows, &w, false);
    let entries = gather_x(&expanded, &all_rows, &kept_cols);
    let px = kept_cols.len();
    let threads = likelihood_threads(n, session);
    let x = DesignRows::all(&entries, n, px).with_threads(threads);
    let het = match &parsed_het {
        Some(terms) => {
            let data = session.dataset();
            let mut own = expand_design_matrix(data, &sample, terms, "lnsigma", het_constant)?;
            let kept = screen_collinear(&mut own, &all_rows, &w, false);
            Some((gather_x(&own, &all_rows, &kept), kept, own.spec))
        }
        None => None,
    };
    let pz = het.as_ref().map_or(1, |(_, kept, _)| kept.len());
    let het_rows = het.as_ref().map(|(z, ..)| DesignRows::all(z, n, pz));
    let cancel = session.cancel_token().clone();

    let y_adj: Vec<f64> = y_mid.iter().zip(&off_vec).map(|(yi, oi)| yi - oi).collect();
    let b_ols = weighted_ols(&entries, &y_adj, &w, n, px).unwrap_or_else(|| vec![0.0; px]);
    let wsum: f64 = w.iter().sum();
    let rss: f64 = (0..n)
        .map(|i| {
            let mut pr = off_vec[i];
            for j in 0..px {
                pr += entries[i * px + j] * b_ols[j];
            }
            w[i] * (y_mid[i] - pr).powi(2)
        })
        .sum();
    let s0 = (rss / wsum.max(1.0)).sqrt().max(1e-2);
    let mut b0 = b_ols;
    match &het {
        // The slopes of the log of sigma start at zero, or without a constant from its projection.
        Some((_, kept, own)) if own.include_constant => {
            b0.extend(kept.iter().map(|&c| match c + 1 == own.columns.len() {
                true => s0.ln(),
                false => 0.0,
            }));
        }
        Some((z, ..)) => {
            let target = vec![s0.ln(); n];
            b0.extend(weighted_ols(z, &target, &w, n, pz).unwrap_or_else(|| vec![0.0; pz]));
        }
        None => b0.push(s0.ln()),
    }

    let is_aw = w_kind == Some(WeightKind::Analytic);
    let w_like: Vec<f64> = if is_aw { vec![1.0; n] } else { w.clone() };
    let aw_sqrt: Vec<f64> = if is_aw {
        w.iter().map(|&v| v.sqrt()).collect()
    } else {
        vec![1.0; n]
    };
    let ln_aw_sqrt: Vec<f64> = aw_sqrt.iter().map(|a| a.ln()).collect();
    let vce_w_kind = if is_aw { None } else { w_kind };

    let prob = IntregMl {
        x: &x,
        het: het_rows.as_ref(),
        pz,
        known: &known,
        w: &w_like,
        aw_sqrt: &aw_sqrt,
        ln_aw_sqrt: &ln_aw_sqrt,
        off: &off_vec,
        n,
        px,
    };
    let fit = maximize_damped(&prob, b0, max_iter, &cancel)?;

    let ll_0 = if include_constant && het.is_none() {
        let mean_y = y_mid.iter().zip(&w).map(|(yi, wi)| yi * wi).sum::<f64>() / wsum.max(1.0);
        let ones = vec![1.0; n];
        let prob0 = IntregMl {
            x: &DesignRows::all(&ones, n, 1).with_threads(threads),
            px: 1,
            ..prob
        };
        let fit0 = maximize_damped(&prob0, vec![mean_y, s0.ln()], max_iter, &cancel)?;
        Some(fit0.derivs.ll)
    } else {
        None
    };

    let p = px + pz;
    let n_eff = effective_n(&w, &all_rows, w_kind);
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &sample, &all_rows)?),
        _ => None,
    };
    let scores = if needs_scores(&vce) {
        prob.scores(&fit.b)
    } else {
        Vec::new()
    };
    let (v_act, rank_act) = compute_vce(
        &fit.derivs.neg_h,
        &scores,
        &w_like,
        vce_w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    let kx = expanded.spec.n_cols();
    let k_total = kx + het.as_ref().map_or(1, |(_, _, own)| own.n_cols());
    let mut act_cols = kept_cols.clone();
    match &het {
        Some((_, kept, _)) => act_cols.extend(kept.iter().map(|c| kx + c)),
        None => act_cols.push(kx),
    }
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let mut design = expanded.spec.clone();
    match het {
        Some((_, _, own)) => {
            design.columns.extend(own.columns);
            design.factor_levels.extend(own.factor_levels);
        }
        None => design.columns.push(aux_column_spec("lnsigma", "_cons")),
    }
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons: Vec<usize> = kept_cols
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [crate::estimation::factor::FittedComponent::Constant]
            )
        })
        .collect();
    let is_lr = matches!(vce, VceSpec::Oim | VceSpec::Opg) && include_constant && ll_0.is_some();
    let (chi2, df_m, p_val, chi2type) = if is_lr {
        let lr = (2.0 * (fit.derivs.ll - ll_0.unwrap())).max(0.0);
        let df = non_cons.len() as f64;
        (lr, df, chi2_tail(df, lr), "LR")
    } else {
        let (ws, wd, pw) = wald_model_test(
            &b_full,
            &v_full,
            k_total,
            &non_cons,
            p,
            clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        );
        (ws, wd, pw, "Wald")
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_unc", n_unc);
    put(&mut scalars, "N_lc", n_lc);
    put(&mut scalars, "N_rc", n_rc);
    put(&mut scalars, "N_int", n_int);
    put(&mut scalars, "ll", fit.derivs.ll);
    if let Some(l0) = ll_0 {
        put(&mut scalars, "ll_0", l0);
    }
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    if parsed_het.is_none() {
        let sigma_hat = fit.b[px].exp();
        let se_lns = v_act[px * p + px].max(0.0).sqrt();
        put(&mut scalars, "sigma", sigma_hat);
        put(&mut scalars, "se_sigma", sigma_hat * se_lns);
    }
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 2.0);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 2.0);
    if parsed_het.is_none() {
        put(&mut scalars, "k_aux", 1.0);
    }
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", 0.0);

    let dep_str = format!("{dep1} {dep2}");
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "intreg"),
            ("cmdline", &format!("intreg {}", rest.trim())),
            ("depvar", &dep_str),
            ("predict", "intreg_p"),
            ("title", "Interval regression"),
            ("vce", vce.stata_name()),
            ("chi2type", chi2type),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if parsed_het.is_some() {
        put_macros(&mut macros, &[("het", "heteroskedasticity")]);
    }
    if let Some(off_m) = offset_macro {
        macros.insert("offset".to_string(), off_m);
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        _ => {}
    }
    put_weight_macros(&mut macros, weight.as_ref());

    let res = EstimationResult {
        cmd: "intreg".to_string(),
        depvar: dep_str,
        title: "Interval regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)
}

// ---------------------------------------------------------------------------------------------
// 7. truncreg — Truncated normal regression
// ---------------------------------------------------------------------------------------------

struct TruncregMl<'a> {
    x: DesignRows<'a>,
    y: &'a [f64],
    /// Where the outcomes that would not be in the data are not.
    limits: &'a [Known],
    w: &'a [f64],
    off: &'a [f64],
    n: usize,
    px: usize,
}

impl TruncregMl<'_> {
    /// The log likelihood of the `rows`, and in a block of six columns the derivatives of
    /// [`Normals::rows`]; and how many rows have one.
    fn rows<const K: usize>(
        &self,
        beta: &[f64],
        ln_s: f64,
        rows: Range<usize>,
        terms: &mut Block<K>,
    ) -> usize {
        let inv_s = 1.0 / ln_s.exp();
        let normals = Normals {
            mu: index_of(&self.x, beta, self.off, &rows),
            ln_s: [ln_s; ROWS],
            inv_s: [inv_s; ROWS],
        };
        // The logarithm of the density less that of the probability to be within the limits.
        let mut within = [[0.0; ROWS]; K];
        normals.rows(&self.limits[rows.clone()], &mut within);
        for (k, y) in self.y[rows.clone()].iter().enumerate() {
            let density = point(*y, normals.mu[k], ln_s, inv_s);
            for ((term, density), within) in terms.iter_mut().zip(density).zip(&within) {
                term[k] = density - within[k];
            }
        }
        rows_before(rows.len(), |k| terms[0][k].is_finite())
    }

    /// The derivatives at `b`, which is `(beta, sigma)`, and the scores of the rows if `scores` is
    /// there.
    fn pass(&self, b: &[f64], mut scores: Option<&mut Vec<f64>>) -> MlDerivs {
        let (px, p) = (self.px, self.px + 1);
        let sigma = b[px];
        let (ln_s, inv_s) = (sigma.ln(), 1.0 / sigma);
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let mut products = self.x.products(&self.x, Cells::Upper);
        // The cells of `sigma`.
        let mut last = vec![0.0; p];
        // All rows, also those without a likelihood.
        let compute = |own: Range<usize>, terms: &mut Block<6>| {
            self.rows(&b[..px], ln_s, own.clone(), terms);
            own.len()
        };
        in_row_order(self.n, self.x.threads(), compute, |own, terms| {
            for (k, i) in own.enumerate() {
                let [li, d_mu, d_ls, nh_mm, nh_ms, nh_ss] = terms.each_ref().map(|v| v[k]);
                let wi = self.w[i];
                ll += wi * li;
                self.x.add_row(i, wi * d_mu, 1.0, &mut grad[..px]);
                grad[px] += wi * d_ls * inv_s;
                if let Some(scores) = scores.as_deref_mut() {
                    scores.extend(self.x.row(i).iter().map(|x| d_mu * x));
                    scores.push(d_ls * inv_s);
                }
                self.x.add_row(i, wi * nh_ms * inv_s, 1.0, &mut last[..px]);
                last[px] += wi * (nh_ss + d_ls) * inv_s * inv_s;
                products.add(i, wi * nh_mm);
            }
        });
        products.finish(&mut neg_h, p);
        complete(&mut neg_h, &last);
        MlDerivs { ll, grad, neg_h }
    }
}

/// Copies the upper triangle of `neg_h` into the lower one and writes `last` into the last row and
/// the last column.
fn complete(neg_h: &mut [f64], last: &[f64]) {
    let p = last.len();
    let px = p - 1;
    for a in 0..px {
        for c in (a + 1)..px {
            neg_h[c * p + a] = neg_h[a * p + c];
        }
    }
    for (a, &cell) in last.iter().enumerate() {
        (neg_h[a * p + px], neg_h[px * p + a]) = (cell, cell);
    }
}

impl MlProblem for TruncregMl<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let ln_s = b[self.px].ln();
        if !ln_s.is_finite() {
            return f64::NEG_INFINITY;
        }
        sum_in_order(self.n, self.x.threads(), |rows, terms| {
            let good = self.rows(b, ln_s, rows.clone(), terms);
            multiply(&mut terms[0], &self.w[rows]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        self.pass(b, None)
    }
}

/// Execute `truncreg depvar [indepvars] [if] [in] [weight] [, ll(#|var) ul(#|var) options]`.
pub fn exec_truncreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_truncreg_inner(session, rest))
}

fn exec_truncreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut ll_opt = BoundOpt::None;
    let mut ul_opt = BoundOpt::None;
    let mut include_constant = true;
    let mut offset: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "ll" {
            let a = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "option ll() requires an argument"))?;
            ll_opt = parse_bound_opt(session, a);
        } else if lower == "ul" {
            let a = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "option ul() requires an argument"))?;
            ul_opt = parse_bound_opt(session, a);
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset = Some(resolve_single_var(session, v));
        } else if lower == "vce" {
            vce_builder.set_vce(parse_vce(arg.as_deref().unwrap_or(""))?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            explicit_iterate = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) || lower == "collinear" || lower == "from" {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    let tolerances = MlTolerances::from_options(opts_raw)?;
    if try_replay_cmd(session, "truncreg", main_raw, level, display)? {
        return Ok(());
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Analytic)?;
    let weight_kind = weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, rhs_raw) = match varlist.split_once(char::is_whitespace) {
        Some((d, r)) => (d, r.trim()),
        None => (varlist, ""),
    };
    let depvar = if is_ts_column_name(&canonical_term(dep_raw)) {
        canonical_term(dep_raw)
    } else {
        resolve_single_var(session, dep_raw)
    };
    let rhs_expanded = expand_plain_wildcards(session.dataset(), rhs_raw)?;
    let parsed_rhs = parse_factor_varlist(&rhs_expanded)?;
    let mut ts_terms = vec![depvar.clone()];
    ts_terms.extend(parsed_rhs.referenced_variables());
    materialize_ts_columns(session, &ts_terms)?;

    let mut req_num = vec![depvar.clone()];
    req_num.extend(parsed_rhs.referenced_variables());
    if let BoundOpt::Var(ref v) = ll_opt {
        req_num.push(v.clone());
    }
    if let BoundOpt::Var(ref v) = ul_opt {
        req_num.push(v.clone());
    }
    if let Some(ref v) = offset {
        req_num.push(v.clone());
    }
    let mut req_any = Vec::new();
    if let VceSpec::Cluster(ref c) = vce {
        req_any.push(c.clone());
    }

    let base_sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: req_num,
            required_any_type_vars: req_any,
            weight: weight.clone(),
        },
    )?;
    if base_sample.n_kept() == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let y_all = extract_numeric_vec(session.dataset(), &depvar, base_sample.kept_rows())?;
    let n_bf = base_sample.n_kept();
    let (lo_all, llopt_str) = match &ll_opt {
        BoundOpt::None => (vec![f64::NEG_INFINITY; n_bf], None),
        BoundOpt::Const(c) => (vec![*c; n_bf], Some(format!("{c}"))),
        BoundOpt::Var(v) => (kept_values(session, v, &base_sample)?, Some(v.clone())),
    };
    let (hi_all, ulopt_str) = match &ul_opt {
        BoundOpt::None => (vec![f64::INFINITY; n_bf], None),
        BoundOpt::Const(c) => (vec![*c; n_bf], Some(format!("{c}"))),
        BoundOpt::Var(v) => (kept_values(session, v, &base_sample)?, Some(v.clone())),
    };

    // Exclude observations outside the truncation interval (y <= ll or y >= ul)
    let mut dropped = Vec::new();
    let mut y = Vec::new();
    let mut lo = Vec::new();
    let mut hi = Vec::new();
    for i in 0..n_bf {
        if (lo_all[i].is_finite() && y_all[i] <= lo_all[i])
            || (hi_all[i].is_finite() && y_all[i] >= hi_all[i])
        {
            dropped.push(i);
        } else {
            y.push(y_all[i]);
            lo.push(lo_all[i]);
            hi.push(hi_all[i]);
        }
    }

    let solver_map = base_sample.project_solver_drops(&dropped)?;
    let n = solver_map.n_solver();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let sample = crate::estimation::sample::SampleIndexMap::from_kept_rows(
        base_sample.original_n_obs(),
        solver_map.solver_to_original().to_vec(),
    );
    let w_kind = weight.as_ref().map(|w| w.kind);
    let mut w = solver_map
        .solver_weights()
        .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    if w_kind == Some(WeightKind::Analytic) {
        let wsum: f64 = w.iter().sum();
        if wsum > 0.0 {
            let s = (n as f64) / wsum;
            for wi in &mut w {
                *wi *= s;
            }
        }
    }

    let mut expanded = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_rhs,
        "eq1",
        include_constant,
    )?;
    let (off_vec, offset_macro) = build_offset_vec(session, &sample, offset.as_deref(), None)?;
    let all_rows: Vec<usize> = (0..n).collect();
    let kept_cols = screen_collinear(&mut expanded, &all_rows, &w, false);
    let x = gather_x(&expanded, &all_rows, &kept_cols);
    let px = kept_cols.len();
    let cancel = session.cancel_token().clone();

    // Black-box Stata 19.5 (`trace`): the results of `regress`, without the offset.
    let mut b0 = weighted_ols(&x, &y, &w, n, px).unwrap_or_else(|| vec![0.0; px]);
    let squares = (0..n).map(|i| {
        let fitted: f64 = x[i * px..].iter().zip(&b0).map(|(x, b)| x * b).sum();
        w[i] * (y[i] - fitted).powi(2)
    });
    let rss: f64 = squares.sum();
    let wsum: f64 = w.iter().sum();
    let count = match w_kind {
        Some(WeightKind::Probability) => n as f64,
        _ => wsum,
    };
    b0.push((rss * count / wsum / (count - px as f64)).sqrt());

    let limits: Vec<Known> = (lo.iter().zip(&hi))
        .map(|(&lo, &hi)| match (lo.is_finite(), hi.is_finite()) {
            (false, false) => Known::Nothing,
            (true, false) => Known::Right(lo),
            (false, true) => Known::Left(hi),
            (true, true) => Known::Interval(lo, hi),
        })
        .collect();
    let prob = TruncregMl {
        x: DesignRows::of(&x, n, px, likelihood_threads(n, session)),
        y: &y,
        limits: &limits,
        w: &w,
        off: &off_vec,
        n,
        px,
    };
    let fit = maximize_along_ml(&prob, b0, max_iter, &tolerances, false, &cancel)?;
    let failed = !fit.converged && !explicit_iterate;
    let sigma_hat = fit.b[px];

    let p = px + 1;
    let mut scores = Vec::new();
    if needs_scores(&vce) {
        prob.pass(&fit.b, Some(&mut scores));
    }
    let n_eff = effective_n(&w, &all_rows, w_kind);
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &sample, &all_rows)?),
        _ => None,
    };
    let (v_act, rank_act) = compute_vce(
        &fit.derivs.neg_h,
        &scores,
        &w,
        w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    let kx = expanded.spec.n_cols();
    let k_total = kx + 1;
    let mut act_cols = kept_cols.clone();
    act_cols.push(kx);
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let mut design = expanded.spec.clone();
    design.columns.push(aux_column_spec("/", "sigma"));
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons: Vec<usize> = kept_cols
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [crate::estimation::factor::FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_w, p_val) = wald_model_test(
        &b_full,
        &v_full,
        k_total,
        &non_cons,
        p,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
    );

    let n_bf_eff = if w_kind == Some(WeightKind::Frequency) {
        base_sample
            .weights()
            .map_or(n_bf as f64, |ws| ws.iter().sum())
    } else {
        n_bf as f64
    };
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_bf", n_bf_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    put(&mut scalars, "df_m", df_w);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "sigma", sigma_hat);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k_eq", 2.0);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_aux", 1.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", if failed { 430.0 } else { 0.0 });

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "truncreg"),
            ("cmdline", &format!("truncreg {}", rest.trim())),
            ("depvar", &depvar),
            ("predict", "truncr_p"),
            ("title", "Truncated regression"),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if let Some(s) = llopt_str {
        macros.insert("llopt".to_string(), s);
    }
    if let Some(s) = ulopt_str {
        macros.insert("ulopt".to_string(), s);
    }
    if let Some(off_m) = offset_macro {
        macros.insert("offset".to_string(), off_m);
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        _ => {}
    }
    put_weight_macros(&mut macros, weight.as_ref());

    let res = EstimationResult {
        cmd: "truncreg".to_string(),
        depvar,
        title: "Truncated regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)?;
    not_converged(failed)
}

// ---------------------------------------------------------------------------------------------
// Prediction helpers reused by `heavy_predict.rs`
// ---------------------------------------------------------------------------------------------

/// Log NB2/NB1/Poisson probability `ln P(Y = k | mu, disp_val)`.
#[must_use]
pub(crate) fn nb_ln_pmf(k: u64, mu: f64, disp_val: f64, is_constant_disp: bool) -> f64 {
    if !(mu > 0.0 && mu.is_finite() && disp_val >= 0.0) {
        return f64::NAN;
    }
    let kf = k as f64;
    if disp_val < 1e-12 {
        return kf * mu.ln() - mu - ln_gamma(kf + 1.0);
    }
    let (m, q) = if is_constant_disp {
        (mu / disp_val, disp_val / (1.0 + disp_val))
    } else {
        (1.0 / disp_val, (disp_val * mu) / (1.0 + disp_val * mu))
    };
    ln_gamma_diff(kf, m) - ln_gamma(kf + 1.0) + m * (-q).ln_1p() + kf * q.ln()
}

/// NB2 or NB1 probability `P(Y = k | mu, disp_val)`.
#[must_use]
pub(crate) fn nb_pmf(k: u64, mu: f64, disp_val: f64, is_constant_disp: bool) -> f64 {
    if !(mu >= 0.0 && mu.is_finite() && disp_val >= 0.0) {
        return f64::NAN;
    }
    if mu == 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    nb_ln_pmf(k, mu, disp_val, is_constant_disp).exp()
}

/// Tail-safe `ln P(Y > trunc | mu, disp_val)` for NB2, NB1, or Poisson (`disp_val < 1e-12`).
#[must_use]
pub(crate) fn nb_ln_surv(trunc: u64, mu: f64, disp_val: f64, is_constant_disp: bool) -> f64 {
    if !(mu > 0.0 && mu.is_finite() && disp_val >= 0.0) {
        return f64::NAN;
    }
    let eta = mu.ln();
    let theta = if disp_val < 1e-12 {
        -35.0
    } else {
        disp_val.ln()
    };
    let disp = if is_constant_disp {
        NbDispersion::Constant
    } else {
        NbDispersion::Mean
    };
    above_limit(trunc as usize, eta, theta, disp)[0]
}

/// `1 / alpha` and the probability of a success.
///
/// Black-box: Stata's probabilities start from the rounded `1 / (1 + alpha * mu)`, which loses the
/// digits of `mu` for a small `alpha`, and are missing where a step overflows.
fn nb_rounded(mu: f64, alpha: f64) -> Option<(f64, f64)> {
    let (r, spread) = (1.0 / alpha, alpha * mu);
    (r.is_finite() && spread < 8.988e307).then(|| (r, 1.0 / (1.0 + spread)))
}

/// `P(Y = k)` of the mean-dispersion model. Black-box: missing for a `k > 0` where `1 / alpha` is
/// not between 1e-10 and 1e6.
#[must_use]
pub(crate) fn nb_exactly(k: u64, mu: f64, alpha: f64) -> Option<f64> {
    let (r, p) = nb_rounded(mu, alpha)?;
    let y = k as f64;
    if k == 0 {
        return Some(p.powf(r));
    }
    let known = (1e-10..=1e6).contains(&r);
    known.then(|| ln_beta_front(r, y, p, 1.0 - p).exp() / y)
}

/// `ln(x^a y^b / B(a, b))` for `y = 1 - x`, in Loader's form, which keeps its digits for large `a`
/// and `b`.
fn ln_beta_front(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let (n, away) = (a + b, b * x - a * y);
    let deviance = |z: f64, share: f64, away: f64| {
        let ln_ratio = if away.abs() < 0.5 * z {
            (away / z).ln_1p()
        } else {
            (n * share / z).ln()
        };
        away - z * ln_ratio
    };
    0.5 * (a * (b / n)).ln() - LN_SQRT_2PI + stirling_error(n)
        - stirling_error(a)
        - stirling_error(b)
        - deviance(a, x, away)
        - deviance(b, y, -away)
}

/// The incomplete beta function `I_x(a, b)`, regularized, for `y = 1 - x` and an `x` below the mode,
/// from where the integrand only falls towards 0. The time does not grow with `a` and `b`.
fn beta_tail(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let ln_front = ln_beta_front(a, b, x, y);
    // The integral over `t = x e^-v`, and `v = e^(u - e^-u)` in units of its smallest scale: the
    // trapezoidal rule is exact there but for rounding.
    let scale = (a * y - (b - 1.0) * x).abs() + ((b - 1.0).abs() * x).sqrt();
    let (mut u, mut sum) = (-4.0_f64, 0.0);
    loop {
        let shrink = (-u).exp();
        let length = (u - shrink).exp();
        let v = length * y / scale;
        let rise = (b - 1.0) * (-x * (-v).exp_m1() / y).ln_1p();
        let term = (1.0 + shrink) * length * (rise - a * v).exp();
        sum += term;
        if u > 0.0 && (term <= 1e-17 * sum || sum.is_nan()) {
            break;
        }
        u += 0.1;
    }
    (ln_front + (0.1 * sum / scale).ln()).exp().min(1.0)
}

/// `P(Y <= k)` and `P(Y > k)` for the success probability `p` and `r = 1 / alpha`, where the
/// smaller one keeps its digits.
fn nb_tails(k: u64, r: f64, p: f64) -> (f64, f64) {
    let (k, q) = (k as f64, 1.0 - p);
    if k < r * q / p {
        let up_to = beta_tail(r, k + 1.0, p, q);
        if up_to <= 0.5 {
            return (up_to, 1.0 - up_to);
        }
    }
    let above = beta_tail(k + 1.0, r, q, p);
    (1.0 - above, above)
}

/// `P(lo <= Y <= hi)` of the mean-dispersion model, without an upper limit if `hi` is `None`.
///
/// Black-box: the difference of two cumulative probabilities, which is 0 far above the mean, and
/// missing where `1 / alpha` is not between 1e-10 and 1e17.
#[must_use]
pub(crate) fn nb_between(lo: u64, hi: Option<u64>, mu: f64, alpha: f64) -> Option<f64> {
    let (r, p) = nb_rounded(mu, alpha)?;
    let up_to = |k| nb_tails(k, r, p).0;
    let known = (1e-10..=1e17).contains(&r);
    known.then(|| match (lo.checked_sub(1), hi) {
        (None, None) => 1.0,
        (Some(below), None) => nb_tails(below, r, p).1,
        (None, Some(hi)) => up_to(hi),
        (Some(below), Some(hi)) => up_to(hi) - up_to(below),
    })
}

/// Tail-safe conditional mean `E[Y | Y > trunc, mu, disp_val]` for `ztp` / `tnbreg` `predict, cm`,
/// computed in closed form via regularized incomplete gamma/beta functions with no series caps.
#[must_use]
pub(crate) fn nb_cond_mean(trunc: u64, mu: f64, disp_val: f64, is_constant_disp: bool) -> f64 {
    if !(mu > 0.0 && mu.is_finite() && disp_val >= 0.0) {
        return f64::NAN;
    }
    if disp_val < 1e-12 {
        // Truncated Poisson: E[Y | Y > c] = mu * P(c, mu) / P(c + 1, mu)
        if trunc == 0 {
            if mu > 50.0 {
                return mu;
            }
            if mu < 1e-12 {
                return 1.0 + 0.5 * mu;
            }
            return mu / (-(-mu).exp_m1());
        }
        let ln_num = ln_reg_gamma_p(trunc as f64, mu);
        let ln_den = ln_reg_gamma_p((trunc + 1) as f64, mu);
        return mu * (ln_num - ln_den).exp();
    }
    let disp = if is_constant_disp {
        NbDispersion::Constant
    } else {
        NbDispersion::Mean
    };
    let shape = Shape::new(mu, disp_val, disp);
    let ln_below = match trunc.checked_sub(1) {
        // `y P(Y = y)` is `mu` times the probability of `y - 1` with one more success.
        Some(below) => shape.one_more().above(below as usize)[0],
        None => 0.0,
    };
    mu * (ln_below - shape.above(trunc as usize)[0]).exp()
}

/// Normal censored/truncated expectation helpers for `tobit` / `intreg` / `truncreg` `predict`.
#[must_use]
pub(crate) fn normal_pr(mu: f64, sigma: f64, a: Option<f64>, b: Option<f64>) -> f64 {
    let pa = a.map_or(0.0, |av| norm_cdf((av - mu) / sigma));
    let pb = b.map_or(1.0, |bv| norm_cdf((bv - mu) / sigma));
    (pb - pa).clamp(0.0, 1.0)
}

#[must_use]
pub(crate) fn normal_cond_e(mu: f64, sigma: f64, a: Option<f64>, b: Option<f64>) -> f64 {
    match (a, b) {
        (None, None) => mu,
        (Some(av), None) => {
            let za = (av - mu) / sigma;
            // E[Y | Y > a] = mu + sigma * phi(za)/(1 - Phi(za)) = mu + sigma * inv_mills(-za)
            mu + sigma * inv_mills(-za)
        }
        (None, Some(bv)) => {
            let zb = (bv - mu) / sigma;
            // E[Y | Y < b] = mu - sigma * phi(zb)/Phi(zb) = mu - sigma * inv_mills(zb)
            mu - sigma * inv_mills(zb)
        }
        (Some(av), Some(bv)) => {
            let za = (av - mu) / sigma;
            let zb = (bv - mu) / sigma;
            let (_, r1, _, _, _) = interval_moments(za, zb);
            // r1 = (phi(zb) - phi(za)) / (Phi(zb) - Phi(za)), so E = mu - sigma * r1
            mu - sigma * r1
        }
    }
}

#[must_use]
pub(crate) fn normal_ystar(mu: f64, sigma: f64, a: Option<f64>, b: Option<f64>) -> f64 {
    let pa = a.map_or(0.0, |av| norm_cdf((av - mu) / sigma));
    let pb_tail = b.map_or(0.0, |bv| norm_cdf((mu - bv) / sigma));
    let p_mid = normal_pr(mu, sigma, a, b);
    let mut acc = 0.0;
    if let Some(av) = a {
        acc += pa * av;
    }
    if p_mid > 0.0 {
        acc += p_mid * normal_cond_e(mu, sigma, a, b);
    }
    if let Some(bv) = b {
        acc += pb_tail * bv;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::count_rows::{nb1_obs_derivs, nb2_obs_derivs};

    /// The log likelihood of one row above `trunc` and its derivatives by `eta` and `theta`.
    fn tnb_obs_ll_and_grad(
        y: f64,
        trunc: usize,
        eta: f64,
        theta: f64,
        disp: NbDispersion,
    ) -> (f64, f64, f64) {
        let (base_ll, d_eta, d_th, _, _, _) = match disp {
            NbDispersion::Mean => nb2_obs_derivs(y, eta, theta),
            NbDispersion::Constant => nb1_obs_derivs(y, eta, theta),
        };
        let [ln_surv, ds_eta, ds_th, ..] = above_limit(trunc, eta, theta, disp);
        (base_ll - ln_surv, d_eta - ds_eta, d_th - ds_th)
    }

    fn tnb_obs_ll(y: f64, trunc: usize, eta: f64, theta: f64, disp: NbDispersion) -> f64 {
        tnb_obs_ll_and_grad(y, trunc, eta, theta, disp).0
    }

    #[test]
    fn truncated_blocks_have_the_bits_of_single_rows() {
        let n = 3 * ROWS + 7;
        let trunc: Vec<usize> = (0..n).map(|i| [0, 0, 3, 0, 1][i % 5]).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| (trunc[i] + 1 + (i * 7) % 11) as f64)
            .collect();
        let x: Vec<f64> = (0..n).map(|i| (i % 29) as f64 / 7.0 - 2.0).collect();
        let off: Vec<f64> = (0..n)
            .map(|i| [0.0, -1.5, 6.0, -30.0, 9.0, 0.25][i % 6])
            .collect();
        let w: Vec<f64> = (0..n).map(|i| 1.0 + (i % 3) as f64 / 3.0).collect();
        let counts = Counts::new(&y, 1);
        let x = DesignRows::all(&x, n, 1);
        for disp in [NbDispersion::Mean, NbDispersion::Constant] {
            let model = TnbregMl {
                disp,
                x: &x,
                counts: &counts,
                trunc: &trunc,
                w: &w,
                off: &off,
                n,
                px: 1,
            };
            for theta in [-40.0, -28.0, -12.0, -0.7, 0.0, 1.9, 8.0, 36.0] {
                let b = [0.8, theta];
                let untruncated = model.untruncated(&b, true);
                for start in (0..n).step_by(ROWS) {
                    let rows = start..n.min(start + ROWS);
                    let mut terms = [[0.0; ROWS]; 6];
                    model.rows(&b, untruncated.as_ref(), rows.clone(), &mut terms);
                    let mut firsts = [[0.0; ROWS]; 3];
                    model.rows(&b, untruncated.as_ref(), rows.clone(), &mut firsts);
                    let mut alone = [[0.0; ROWS]; 1];
                    model.rows(&b, untruncated.as_ref(), rows.clone(), &mut alone);
                    for (k, i) in rows.enumerate() {
                        let eta = off[i] + x.row(i)[0] * b[0];
                        let case = format!("{disp:?} y {} above {} {eta} {theta}", y[i], trunc[i]);
                        let expected = tnb_row(y[i], trunc[i], eta, theta, disp);
                        for (term, expected) in expected.iter().enumerate() {
                            let same = |got: f64| {
                                got.to_bits() == expected.to_bits()
                                    || got.is_nan() && expected.is_nan()
                            };
                            let got = terms[term][k];
                            assert!(same(got), "{case}: term {term} {got} not {expected}");
                            assert!(term > 2 || same(firsts[term][k]), "{case}: first {term}");
                            assert!(term > 0 || same(alone[term][k]), "{case}: alone");
                        }
                    }
                }
            }
        }
    }

    /// The log likelihood of one row, its first derivatives, and the second ones times -1.
    fn tnb_row(y: f64, trunc: usize, eta: f64, theta: f64, disp: NbDispersion) -> [f64; 6] {
        let (ll, d_eta, d_theta, ee, et, tt) = match disp {
            NbDispersion::Mean => nb2_obs_derivs(y, eta, theta),
            NbDispersion::Constant => nb1_obs_derivs(y, eta, theta),
        };
        let own = [ll, d_eta, d_theta, ee, et, tt];
        let mut above = above_limit(trunc, eta, theta, disp);
        let mut mu = [0.0; ROWS];
        mu[0] = eta.exp();
        let mut firsts = [[0.0; ROWS]; 3];
        if trunc == 0 && !ln_positive(disp, theta, &mu[..1], &mut firsts)[0] {
            (0..3).for_each(|at| above[at] = firsts[at][0]);
        }
        std::array::from_fn(|at| {
            let difference = own[at] - above[at];
            if at > 2 { -difference } else { difference }
        })
    }

    #[test]
    fn tnb_upper_tail_survival_and_grad_exact() {
        // NB2 with mu=1, alpha=1 (m=1, q=0.5, geometric(0.5)): P(Y=56 | Y>55) = 0.5 => ln = -ln(2)
        let eta = 0.0;
        let theta = 0.0;
        let (ll, d_eta, d_th) = tnb_obs_ll_and_grad(56.0, 55, eta, theta, NbDispersion::Mean);
        let expected = -std::f64::consts::LN_2;
        assert!(
            (ll - expected).abs() < 1e-12,
            "expected {expected}, got {ll}"
        );
        // Verify analytic gradients against central finite differences
        let h = 1e-6;
        let fd_eta = (tnb_obs_ll(56.0, 55, eta + h, theta, NbDispersion::Mean)
            - tnb_obs_ll(56.0, 55, eta - h, theta, NbDispersion::Mean))
            / (2.0 * h);
        let fd_th = (tnb_obs_ll(56.0, 55, eta, theta + h, NbDispersion::Mean)
            - tnb_obs_ll(56.0, 55, eta, theta - h, NbDispersion::Mean))
            / (2.0 * h);
        assert!(
            (d_eta - fd_eta).abs() < 1e-7,
            "d_eta analytic={d_eta} fd={fd_eta}"
        );
        assert!(
            (d_th - fd_th).abs() < 1e-7,
            "d_th analytic={d_th} fd={fd_th}"
        );
        // Conditional mean E[Y | Y > 55] for Geometric(0.5) is 56 + 1 = 57.0
        let cm = nb_cond_mean(55, 1.0, 1.0, false);
        assert!((cm - 57.0).abs() < 1e-10, "expected 57.0, got {cm}");
        // Huge geometric NB2: mu=100000, alpha=1, ll=100001 => E[Y | Y > 100001] = 200002.0
        let cm_huge = nb_cond_mean(100_001, 100_000.0, 1.0, false);
        assert!(
            (cm_huge - 200_002.0).abs() < 1e-5,
            "expected 200002.0, got {cm_huge}"
        );
        // Large Poisson truncation: mu=1000, ll=999 => no exp(-mu) underflow
        let [ln_s_p, ds_p, ..] = above_limit(999, 1000.0_f64.ln(), -35.0, NbDispersion::Mean);
        assert!(ln_s_p.is_finite() && ln_s_p < -0.6 && ln_s_p > -0.75);
        let fd_p = (above_limit(999, 1000.0_f64.ln() + h, -35.0, NbDispersion::Mean)[0]
            - above_limit(999, 1000.0_f64.ln() - h, -35.0, NbDispersion::Mean)[0])
            / (2.0 * h);
        assert!((ds_p - fd_p).abs() < 1e-5, "ds_p={ds_p} fd_p={fd_p}");
        // Large NB2 truncation gradient check: mu=1010, alpha=0.5, ll=999
        let eta_l = 1010.0_f64.ln();
        let th_l = 0.5_f64.ln();
        let (_, de_l, dt_l) = tnb_obs_ll_and_grad(1050.0, 999, eta_l, th_l, NbDispersion::Mean);
        let fde_l = (tnb_obs_ll(1050.0, 999, eta_l + h, th_l, NbDispersion::Mean)
            - tnb_obs_ll(1050.0, 999, eta_l - h, th_l, NbDispersion::Mean))
            / (2.0 * h);
        let fdt_l = (tnb_obs_ll(1050.0, 999, eta_l, th_l + h, NbDispersion::Mean)
            - tnb_obs_ll(1050.0, 999, eta_l, th_l - h, NbDispersion::Mean))
            / (2.0 * h);
        assert!((de_l - fde_l).abs() < 1e-5, "de_l={de_l} fde_l={fde_l}");
        assert!((dt_l - fdt_l).abs() < 1e-5, "dt_l={dt_l} fdt_l={fdt_l}");
    }
}
