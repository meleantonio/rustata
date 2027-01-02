//! `suest` — seemingly unrelated estimation (extended).
//!
//! Combines stored estimation results into one parameter vector with a simultaneous robust
//! (sandwich) covariance. Black-box Stata 19.5 semantics:
//!
//! - Supported estimators: `regress`, `logit`/`logistic`, `probit`, `intreg`, `tobit`, `poisson`,
//!   `nbreg`, `ologit`, `oprobit`, and `mlogit`;
//! - every model contributes its equations, renamed `<name>_<eq>` (or `/<name>` for free-parameter
//!   `/` equations) when more than one model is combined; `regress` contributes `mean` (all
//!   coefficients) and `lnvar` (`_cons = ln(e(rmse)^2)`);
//! - per-observation scores are recomputed from each model's stored fitted design on the data in
//!   memory (aligned by `_est_<name>`, zero outside a model's sample), honoring `offset()`/`exposure()`;
//! - weighted models are supported for `fweight`, `iweight`, and `aweight` whenever all combined
//!   models share the exact same `(wtype, wexp)` (`r(322)` otherwise, and `r(322)` for `pweight`
//!   or `vce(robust)`/`vce(cluster)`):
//!   - unweighted: `V = D (sum_c S_c S_c') D * G / (G - 1)`
//!   - `iweight`: `S_c = sum_{i in c} w_i s_i`, multiplier `G / (G - 1)`
//!   - `aweight`: `wn_i = w_i * N_union / sum_{j in union} w_j`, `S_c = sum_{i in c} wn_i s_i`,
//!     multiplier `G / (G - 1)` (while `intreg` observation scores also apply per-model
//!     `sigma_i = sigma / sqrt(wn_model_i)` and divide by `sqrt(wn_model_i)`)
//!   - `fweight`: unclustered `meat = sum_i fw_i (s_i s_i')`, multiplier `W_union / (W_union - 1)`;
//!     clustered `S_c = sum_{i in c} fw_i s_i`, multiplier `G / (G - 1)`; `e(N)` posts the raw
//!     union observation count;
//! - models fit with `vce(robust)`/`vce(cluster)`, `areg`, `reghdfe`, and `stcox` are refused (`r(322)`).

use std::collections::BTreeMap;

use crate::commands::{parse_options, split_options};
use crate::dataset::{ColumnData, StataNum};
use crate::estimation::bootstrap::post_table_r;
use crate::estimation::factor::{DesignRows, FittedDesignSpec};
use crate::estimation::group_numbers::number_rows;
use crate::estimation::heavy_math::{digamma_diff, inv_mills, ln_norm_interval};
use crate::estimation::ordered_products::matrix_product;
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink, is_level_option,
    parse_level_option,
};
use crate::runtime::expr::{eval_expr, parse_expr};
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataScalar, StataSession,
};

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SuestWeightKind {
    None,
    Frequency,
    Importance,
    Analytic,
    Probability,
}

#[derive(Debug, Clone)]
struct SuestSvyDesign {
    su1: Option<String>,
    strata1: Option<String>,
    fpc1: Option<String>,
    wtype: Option<String>,
    wexp_raw: String,
    singleunit: String,
    dof: Option<f64>,
}

/// Model-specific extra metadata needed to recompute exact per-observation scores.
#[derive(Debug, Clone)]
enum ScoreMeta {
    Regress,
    SvyRegress,
    Logit,
    Probit,
    Intreg {
        dep1: String,
        dep2: String,
        kx: usize,
        aw_model: Option<Vec<f64>>,
    },
    Tobit {
        kx: usize,
        ll: Option<TobitBound>,
        ul: Option<TobitBound>,
    },
    Poisson,
    Nbreg {
        kx: usize,
        constant_disp: bool,
    },
    Ordered {
        kx: usize,
        probit: bool,
        cats: Vec<f64>,
    },
    Mlogit {
        kx: usize,
        /// Outcome value for each equation block in `est.b` (length `n_eq`).
        eq_outcomes: Vec<f64>,
        /// Position of the base equation in `0..n_eq`, or `None` for legacy v10 without base eq.
        base_eq_pos: Option<usize>,
        /// Base outcome value.
        base_outcome: f64,
    },
}

#[derive(Debug, Clone)]
enum TobitBound {
    Const(f64),
    Var(String),
}

/// One model's contribution to `suest`.
struct ModelBlock {
    name: String,
    meta: ScoreMeta,
    est: EstimationResult,
    sample: Vec<bool>,
    /// Rows where this model's score is active (`sample` restricted by `e(subpop)` for `svy:`).
    active_sample: Vec<bool>,
    is_svy_est: bool,
    wtype: SuestWeightKind,
    wexp_raw: String,
    wexp_norm: String,
    /// Equation names for `e(eqnames#)` (free `/` parameters formatted as `/<term>`).
    eqs: Vec<String>,
    /// `(equation, term)` stripes and coefficients in posting order.
    stripes: Vec<(String, String)>,
    b: Vec<f64>,
    /// Parameter class (`e(b_pclass)`) per column of `b`.
    pclass: Vec<f64>,
    /// Block of `D` (row-major, `stripes.len()` square).
    d: Vec<f64>,
}

fn scalar_of(e: &crate::session::ReturnStore, name: &str) -> Option<f64> {
    match e.get_scalar(name) {
        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
        _ => None,
    }
}

fn normalize_wexp(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches('=').trim();
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_tobit_bound(raw: Option<&str>) -> Option<TobitBound> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = s.parse::<f64>()
        && v.is_finite()
    {
        Some(TobitBound::Const(v))
    } else {
        Some(TobitBound::Var(s.to_string()))
    }
}

/// Compute per-model analytic-weight normalization `wn_i = w_i * N_m / sum_{j in sample} w_j`
/// for `intreg` / `tobit` observation likelihoods (`sigma_i = sigma / sqrt(wn_i)`).
fn compute_model_aw_norm(
    session: &StataSession,
    sample: &[bool],
    wexp_raw: &str,
) -> Result<Vec<f64>, SessionError> {
    let expr = wexp_raw.trim().trim_start_matches('=').trim();
    let ast = parse_expr(expr)?;
    let n_rows = sample.len();
    let mut raw = vec![1.0; n_rows];
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for (r, &in_s) in sample.iter().enumerate() {
        if !in_s {
            continue;
        }
        let v = match eval_expr(&ast, session, Some(r))?.as_num()? {
            StataNum::Finite(x) if x.is_finite() && x > 0.0 => x,
            StataNum::Finite(x) if x.is_finite() && x < 0.0 => {
                return Err(SessionError::runtime(402, "negative weights encountered"));
            }
            _ => {
                return Err(SessionError::runtime(
                    322,
                    "missing or zero analytic weight inside intreg estimation sample",
                ));
            }
        };
        raw[r] = v;
        sum += v;
        cnt += 1;
    }
    if cnt > 0 && sum > 0.0 {
        let scale = (cnt as f64) / sum;
        for (r, &in_s) in sample.iter().enumerate() {
            if in_s {
                raw[r] *= scale;
            }
        }
    }
    Ok(raw)
}

/// Collect distinct `e(eqnames#)` entries in posting order, formatting free `/` parameters as
/// `/<term>` (matching Stata 19.5 `ologit`/`oprobit`/`tobit`/`nbreg`).
fn collect_eqnames(stripes: &[(String, String)]) -> Vec<String> {
    let mut eqs = Vec::new();
    for (eq, term) in stripes {
        let label = if eq == "/" {
            format!("/{term}")
        } else {
            eq.clone()
        };
        if !eqs.contains(&label) {
            eqs.push(label);
        }
    }
    eqs
}

/// Evaluate `e(subpop)` (`"<var>"`, `"if <expr>"`, or `"<var> if <expr>"`) on top of `sample`.
fn eval_svy_subpop_mask(
    session: &StataSession,
    sample: &[bool],
    subpop_raw: Option<&str>,
) -> Result<Vec<bool>, SessionError> {
    let raw = subpop_raw.map(str::trim).unwrap_or("");
    if raw.is_empty() {
        return Ok(sample.to_vec());
    }
    let (var_part, if_part): (Option<&str>, Option<&str>) =
        if let Some(rest) = raw.strip_prefix("if ").or_else(|| raw.strip_prefix("if\t")) {
            (None, Some(rest.trim()))
        } else if let Some(idx) = raw.find(" if ") {
            let v = raw[..idx].trim();
            let c = raw[idx + 4..].trim();
            ((!v.is_empty()).then_some(v), (!c.is_empty()).then_some(c))
        } else {
            (Some(raw), None)
        };
    let if_ast = if let Some(cond) = if_part {
        let cond = crate::estimation::postest::rewrite_row_expression(session, cond)?;
        Some(parse_expr(&cond)?)
    } else {
        None
    };
    let mut out = vec![false; sample.len()];
    for (r, &in_s) in sample.iter().enumerate() {
        if !in_s {
            continue;
        }
        if let Some(vname) = var_part {
            let Some(v) = numeric_at(session, vname, r) else {
                continue;
            };
            if v == 0.0 {
                continue;
            }
        }
        if let Some(ref ast) = if_ast {
            let keep = match eval_expr(ast, session, Some(r))?.as_num()? {
                StataNum::Finite(x) => x != 0.0,
                StataNum::Missing(_) => true,
            };
            if !keep {
                continue;
            }
        }
        out[r] = true;
    }
    Ok(out)
}

/// Evaluate per-observation weights over `mask` (returning `1.0` when `wexp_raw` is empty).
/// Zero weights remain `0.0` (matching Stata 19.5 `svy:` where zero-weight rows stay in
/// `e(sample)`), missing weights contribute `0.0`, and negative non-`iweight` weights fail with
/// `r(402)`.
fn eval_sample_weights(
    session: &StataSession,
    mask: &[bool],
    wtype: SuestWeightKind,
    wexp_raw: &str,
) -> Result<Vec<f64>, SessionError> {
    let n_rows = mask.len();
    let trimmed = wexp_raw.trim().trim_start_matches('=').trim();
    if trimmed.is_empty() {
        return Ok(vec![1.0; n_rows]);
    }
    let ast = parse_expr(trimmed)?;
    let mut ws = vec![0.0; n_rows];
    for (r, &in_m) in mask.iter().enumerate() {
        if !in_m {
            continue;
        }
        let v = match eval_expr(&ast, session, Some(r))?.as_num()? {
            StataNum::Finite(x) if x.is_finite() => {
                if x < 0.0 && wtype != SuestWeightKind::Importance {
                    return Err(SessionError::runtime(402, "negative weights encountered"));
                }
                x
            }
            _ => 0.0,
        };
        ws[r] = v;
    }
    Ok(ws)
}

/// Recompute the exact model-based bread `D = H^{-1}` for a `svy:`-estimated model (where
/// `e(V)` stores the Taylor-linearized VCE rather than the model-based inverse Hessian).
fn compute_svy_bread(
    session: &StataSession,
    est: &EstimationResult,
    meta: &ScoreMeta,
    active_sample: &[bool],
    wtype: SuestWeightKind,
    wexp_raw: &str,
) -> Result<Vec<f64>, SessionError> {
    let k = est.b.len();
    if k == 0 {
        return Ok(Vec::new());
    }
    let ws = eval_sample_weights(session, active_sample, wtype, wexp_raw)?;
    let active_cols: Vec<usize> = (0..k)
        .filter(|&j| {
            if j < est.design.columns.len() {
                !est.design.columns[j].is_omitted
            } else {
                true
            }
        })
        .collect();
    let p = active_cols.len();
    if p == 0 {
        return Ok(vec![0.0; k * k]);
    }
    let mut h_act = vec![0.0; p * p];
    let n_rows = active_sample.len();
    let mut design_rows = est.design.rows(session.dataset());
    let offset = Offset::of(session, est);
    match meta {
        ScoreMeta::SvyRegress | ScoreMeta::Logit | ScoreMeta::Probit | ScoreMeta::Poisson => {
            for (row, &in_sub) in active_sample.iter().enumerate().take(n_rows) {
                if !in_sub || ws[row] == 0.0 {
                    continue;
                }
                let Some(x_all) = design_rows.get(row)? else {
                    continue;
                };
                let mut x_all = x_all.to_vec();
                for (c, xj) in est.design.columns.iter().zip(x_all.iter_mut()) {
                    if c.is_omitted {
                        *xj = 0.0;
                    }
                }
                let Some(off) = offset.at(row) else {
                    continue;
                };
                let eta: f64 = x_all.iter().zip(&est.b).map(|(a, b)| a * b).sum::<f64>() + off;
                let info = match meta {
                    ScoreMeta::SvyRegress => 1.0,
                    ScoreMeta::Logit => {
                        let pr = 1.0 / (1.0 + (-eta).exp());
                        pr * (1.0 - pr)
                    }
                    ScoreMeta::Probit => {
                        let Some(y) = numeric_at(session, &est.depvar, row) else {
                            continue;
                        };
                        let sgn = if y != 0.0 { 1.0 } else { -1.0 };
                        let z = sgn * eta;
                        let lam = inv_mills(z);
                        lam * (lam + z)
                    }
                    ScoreMeta::Poisson => eta.exp(),
                    _ => unreachable!(),
                };
                let wt = ws[row] * info;
                if wt == 0.0 || !wt.is_finite() {
                    continue;
                }
                for (ra, &rf) in active_cols.iter().enumerate() {
                    let wr = wt * x_all[rf];
                    for (ca, &cf) in active_cols.iter().enumerate().skip(ra) {
                        h_act[ra * p + ca] += wr * x_all[cf];
                    }
                }
            }
            for r in 0..p {
                for c in 0..r {
                    h_act[r * p + c] = h_act[c * p + r];
                }
            }
        }
        ScoreMeta::Ordered { kx, probit, cats } => {
            let ncut = cats.len().saturating_sub(1);
            let cuts = &est.b[*kx..*kx + ncut];
            let mut h_full = vec![0.0; k * k];
            let logistic = |z: f64| 1.0 / (1.0 + (-z).exp());
            for (row, &in_sub) in active_sample.iter().enumerate().take(n_rows) {
                if !in_sub || ws[row] == 0.0 {
                    continue;
                }
                let Some(y) = numeric_at(session, &est.depvar, row) else {
                    continue;
                };
                let Some(cat_idx) = cats.iter().position(|&c| (c - y).abs() <= 1e-12) else {
                    continue;
                };
                let Some(x_all) = design_rows.get(row)? else {
                    continue;
                };
                let mut x_all = x_all.to_vec();
                for (c, xj) in est.design.columns.iter().zip(x_all.iter_mut()) {
                    if c.is_omitted {
                        *xj = 0.0;
                    }
                }
                let Some(off) = offset.at(row) else {
                    continue;
                };
                let eta: f64 = (0..*kx).map(|j| x_all[j] * est.b[j]).sum::<f64>() + off;
                let (a_uu, a_ll, a_ul, h_ee, h_eu, h_el) = if *probit {
                    if cat_idx == 0 {
                        let u = cuts[0] - eta;
                        let lam = inv_mills(u);
                        let auu = lam * (lam + u);
                        (auu, 0.0, 0.0, auu, -auu, 0.0)
                    } else if cat_idx == ncut {
                        let l = cuts[ncut - 1] - eta;
                        let lam = inv_mills(-l);
                        let all = lam * (lam - l);
                        (0.0, all, 0.0, all, 0.0, -all)
                    } else {
                        let l = cuts[cat_idx - 1] - eta;
                        let u = cuts[cat_idx] - eta;
                        let ln_p = ln_norm_interval(l, u);
                        if !ln_p.is_finite() {
                            continue;
                        }
                        let gu = (-LN_SQRT_2PI - 0.5 * u * u - ln_p).exp();
                        let gl = (-LN_SQRT_2PI - 0.5 * l * l - ln_p).exp();
                        let auu = gu * gu + u * gu;
                        let all = gl * gl - l * gl;
                        let aul = -gu * gl;
                        (
                            auu,
                            all,
                            aul,
                            auu + all + 2.0 * aul,
                            -(auu + aul),
                            -(all + aul),
                        )
                    }
                } else if cat_idx == 0 {
                    let fu = logistic(cuts[0] - eta);
                    let auu = fu * (1.0 - fu);
                    (auu, 0.0, 0.0, auu, -auu, 0.0)
                } else if cat_idx == ncut {
                    let fl = logistic(cuts[ncut - 1] - eta);
                    let all = fl * (1.0 - fl);
                    (0.0, all, 0.0, all, 0.0, -all)
                } else {
                    let l = cuts[cat_idx - 1] - eta;
                    let u = cuts[cat_idx] - eta;
                    let fl = logistic(l);
                    let fu = logistic(u);
                    let p = (fu - fl).max(1e-300);
                    let du = fu * (1.0 - fu);
                    let dl = fl * (1.0 - fl);
                    let gu = du / p;
                    let gl = dl / p;
                    let auu = gu * gu - gu * (1.0 - 2.0 * fu);
                    let all = gl * gl + gl * (1.0 - 2.0 * fl);
                    let aul = -gu * gl;
                    (auu, all, aul, du + dl, -du, -dl)
                };
                let w = ws[row];
                if w == 0.0 || !w.is_finite() {
                    continue;
                }
                let wh_ee = w * h_ee;
                for r in 0..*kx {
                    let xr = x_all[r];
                    if xr == 0.0 {
                        continue;
                    }
                    let wr = wh_ee * xr;
                    for c in r..*kx {
                        h_full[r * k + c] += wr * x_all[c];
                    }
                }
                if cat_idx < ncut {
                    let cu = *kx + cat_idx;
                    let wh_eu = w * h_eu;
                    for r in 0..*kx {
                        h_full[r * k + cu] += wh_eu * x_all[r];
                    }
                    h_full[cu * k + cu] += w * a_uu;
                }
                if cat_idx > 0 {
                    let cl = *kx + cat_idx - 1;
                    let wh_el = w * h_el;
                    for r in 0..*kx {
                        h_full[r * k + cl] += wh_el * x_all[r];
                    }
                    h_full[cl * k + cl] += w * a_ll;
                }
                if cat_idx > 0 && cat_idx < ncut {
                    let cu = *kx + cat_idx;
                    let cl = *kx + cat_idx - 1;
                    h_full[cl * k + cu] += w * a_ul;
                }
            }
            for r in 0..k {
                for c in 0..r {
                    h_full[r * k + c] = h_full[c * k + r];
                }
            }
            for (ra, &rf) in active_cols.iter().enumerate() {
                for (ca, &cf) in active_cols.iter().enumerate() {
                    h_act[ra * p + ca] = h_full[rf * k + cf];
                }
            }
        }
        ScoreMeta::Mlogit {
            kx,
            eq_outcomes,
            base_eq_pos,
            ..
        } => {
            let n_eq = eq_outcomes.len();
            let mut h_full = vec![0.0; k * k];
            let mut etas = vec![0.0; n_eq];
            let mut probs = vec![0.0; n_eq];
            for (row, &in_sub) in active_sample.iter().enumerate().take(n_rows) {
                if !in_sub || ws[row] == 0.0 {
                    continue;
                }
                let Some(x_all) = design_rows.get(row)? else {
                    continue;
                };
                let mut x_all = x_all.to_vec();
                for (c, xj) in est.design.columns.iter().zip(x_all.iter_mut()) {
                    if c.is_omitted {
                        *xj = 0.0;
                    }
                }
                let mut max_eta = 0.0_f64;
                for (e_idx, eta_slot) in etas.iter_mut().enumerate() {
                    if Some(e_idx) == *base_eq_pos {
                        *eta_slot = 0.0;
                        continue;
                    }
                    let start = e_idx * *kx;
                    let eta: f64 = (0..*kx).map(|j| x_all[start + j] * est.b[start + j]).sum();
                    if eta > max_eta {
                        max_eta = eta;
                    }
                    *eta_slot = eta;
                }
                let mut denom = if base_eq_pos.is_none() {
                    (-max_eta).exp()
                } else {
                    0.0
                };
                for (e_idx, &eta) in etas.iter().enumerate() {
                    if Some(e_idx) == *base_eq_pos {
                        denom += (-max_eta).exp();
                    } else {
                        denom += (eta - max_eta).exp();
                    }
                }
                let lse = max_eta + denom.ln();
                for (e_idx, prob_slot) in probs.iter_mut().enumerate() {
                    *prob_slot = if Some(e_idx) == *base_eq_pos {
                        0.0
                    } else {
                        (etas[e_idx] - lse).exp()
                    };
                }
                let w = ws[row];
                for ea in 0..n_eq {
                    if Some(ea) == *base_eq_pos {
                        continue;
                    }
                    let pa = probs[ea];
                    let sa = ea * *kx;
                    for (eb, &pb) in probs.iter().enumerate().skip(ea) {
                        if Some(eb) == *base_eq_pos {
                            continue;
                        }
                        let coeff = if ea == eb { pa * (1.0 - pa) } else { -pa * pb };
                        let wt = w * coeff;
                        let sb = eb * *kx;
                        for r in 0..*kx {
                            let xr = x_all[sa + r];
                            if xr == 0.0 {
                                continue;
                            }
                            let wr = wt * xr;
                            let c_start = if ea == eb { r } else { 0 };
                            for c in c_start..*kx {
                                h_full[(sa + r) * k + (sb + c)] += wr * x_all[sb + c];
                            }
                        }
                    }
                }
            }
            for r in 0..k {
                for c in 0..r {
                    h_full[r * k + c] = h_full[c * k + r];
                }
            }
            for (ra, &rf) in active_cols.iter().enumerate() {
                for (ca, &cf) in active_cols.iter().enumerate() {
                    h_act[ra * p + ca] = h_full[rf * k + cf];
                }
            }
        }
        _ => {
            // Scale-invariant central-difference negative Jacobian of `sum w_i * s_i(b)` for
            // remaining multi-equation `svy:` ML estimators (`tobit`, `intreg`, `nbreg`).
            let n_design = est.design.columns.len();
            let mut col_sq = vec![0.0; n_design];
            let mut n_act_rows = 0usize;
            for (row, &in_sub) in active_sample.iter().enumerate().take(n_rows) {
                if !in_sub || ws[row] == 0.0 {
                    continue;
                }
                if let Some(x_all) = design_rows.get(row)? {
                    n_act_rows += 1;
                    for j in 0..n_design.min(x_all.len()) {
                        if x_all[j].is_finite() {
                            col_sq[j] += x_all[j] * x_all[j];
                        }
                    }
                }
            }
            let mut scores = RowScores::of(session, est, meta);
            let mut eval_grad = |b_try: &[f64]| -> Result<Vec<f64>, SessionError> {
                let mut g = vec![0.0; k];
                for (row, &in_sub) in active_sample.iter().enumerate().take(n_rows) {
                    if !in_sub || ws[row] == 0.0 {
                        continue;
                    }
                    if let Some(sc) = scores.get(row, b_try)? {
                        let w = ws[row];
                        for j in 0..k {
                            g[j] += w * sc[j];
                        }
                    }
                }
                Ok(g)
            };
            let mut b_tmp = est.b.clone();
            for (ca, &cf) in active_cols.iter().enumerate() {
                let orig = b_tmp[cf];
                let x_rms = if cf < n_design && n_act_rows > 0 {
                    (col_sq[cf] / (n_act_rows as f64)).sqrt()
                } else {
                    0.0
                };
                let eps = if x_rms > 0.0 && x_rms.is_finite() {
                    (1e-6 / x_rms).max(orig.abs() * 1e-6)
                } else {
                    1e-6 * orig.abs().max(1.0)
                };
                b_tmp[cf] = orig + eps;
                let gp = eval_grad(&b_tmp)?;
                b_tmp[cf] = orig - eps;
                let gm = eval_grad(&b_tmp)?;
                b_tmp[cf] = orig;
                for (ra, &rf) in active_cols.iter().enumerate() {
                    h_act[ra * p + ca] = -(gp[rf] - gm[rf]) / (2.0 * eps);
                }
            }
            for r in 0..p {
                for c in 0..r {
                    let avg = 0.5 * (h_act[r * p + c] + h_act[c * p + r]);
                    h_act[r * p + c] = avg;
                    h_act[c * p + r] = avg;
                }
            }
        }
    }
    // Diagonally equilibrate `H` (`S H S` with `S_ii = 1 / sqrt(H_ii)`) before calling
    // `sym_invsym_pivoted` so extreme regressor scales (`1e-8`..`1e+8`) never trigger absolute
    // pivot thresholds or precision loss.
    let eq_scale: Vec<f64> = (0..p)
        .map(|i| {
            let d = h_act[i * p + i];
            if d.is_finite() && d > 0.0 {
                1.0 / d.sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let mut h_eq = vec![0.0; p * p];
    for r in 0..p {
        let sr = eq_scale[r];
        if sr == 0.0 {
            continue;
        }
        for c in 0..p {
            h_eq[r * p + c] = sr * h_act[r * p + c] * eq_scale[c];
        }
    }
    let (inv_eq, _) = crate::estimation::ml_common::sym_invsym_pivoted(&h_eq, p);
    let mut d_full = vec![0.0; k * k];
    for (ra, &rf) in active_cols.iter().enumerate() {
        let sr = eq_scale[ra];
        for (ca, &cf) in active_cols.iter().enumerate() {
            d_full[rf * k + cf] = sr * inv_eq[ra * p + ca] * eq_scale[ca];
        }
    }
    Ok(d_full)
}

/// The rows of a stored model. Stata reads them from the byte variable `_est_<name>` of 0 and 1,
/// also when it was replaced (black-box).
fn stored_rows(session: &StataSession, variable: &str) -> Result<Vec<bool>, SessionError> {
    let lost = || {
        let message = format!("{variable} does not mark the estimation sample in the data");
        SessionError::runtime(198, message)
    };
    let Some(ColumnData::Byte(cells)) = session.dataset().variable(variable).map(|v| v.data())
    else {
        return Err(lost());
    };
    let rows = cells.iter().map(|cell| match cell.raw() {
        0 => Ok(false),
        1 => Ok(true),
        _ if cell.is_missing() => Err(lost()),
        _ => Err(SessionError::runtime(13, "invalid stored results")),
    });
    let rows = rows.collect::<Result<Vec<bool>, _>>()?;
    rows.contains(&true).then_some(rows).ok_or_else(lost)
}

fn build_block(
    session: &StataSession,
    name: &str,
    e: &ReturnStore,
    est_opt: Option<&EstimationResult>,
    sample_override: Option<Vec<bool>>,
) -> Result<ModelBlock, SessionError> {
    let cmd = e.get_macro("cmd").unwrap_or_default().to_string();
    let vce = e.get_macro("vce").unwrap_or_default().to_ascii_lowercase();
    let is_svy_est = e
        .get_macro("prefix")
        .is_some_and(|p| p.eq_ignore_ascii_case("svy"))
        || vce == "linearized";
    if is_svy_est {
        if matches!(cmd.as_str(), "mean" | "total" | "proportion" | "tabulate") {
            return Err(SessionError::runtime(
                198,
                format!("{name} was estimated with svy: {cmd}; suest does not support {cmd}"),
            ));
        }
        if crate::estimation::svy::SvyDesign::load(session).is_none() {
            return Err(SessionError::runtime(
                119,
                "data not set up for svy, use svyset",
            ));
        }
    } else if !matches!(vce.as_str(), "" | "ols" | "oim") {
        return Err(SessionError::runtime(
            322,
            format!(
                "{name} was estimated with a nonstandard vce ({vce}); suest requires models fit \
                 with default model-based vce"
            ),
        ));
    }
    let wtype_str = e
        .get_macro("wtype")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let wexp_raw = e.get_macro("wexp").unwrap_or_default().to_string();
    crate::estimation::sample::refuse_random_weight(&wexp_raw)?;
    let wtype = match wtype_str.as_str() {
        "" => SuestWeightKind::None,
        "fweight" => SuestWeightKind::Frequency,
        "iweight" => SuestWeightKind::Importance,
        "aweight" => SuestWeightKind::Analytic,
        "pweight" if is_svy_est => SuestWeightKind::Probability,
        "pweight" => {
            return Err(SessionError::runtime(
                322,
                format!("{name} was estimated with pweights; re-estimate with iweights for suest"),
            ));
        }
        other => {
            return Err(SessionError::runtime(
                322,
                format!("{name} was estimated with unsupported weight type {other}"),
            ));
        }
    };
    let wexp_norm = if wtype == SuestWeightKind::None {
        String::new()
    } else {
        normalize_wexp(&wexp_raw)
    };

    let est = est_opt.cloned().ok_or_else(|| {
        SessionError::runtime(
            322,
            format!("stored estimates {name} lack the fitted design"),
        )
    })?;
    let n_rows = session.dataset().n_obs();
    let sample = match sample_override {
        Some(m) if m.len() == n_rows => m,
        _ => session
            .stored_estimate_sample(name)
            .filter(|m| m.len() == n_rows)
            .map(<[bool]>::to_vec)
            .ok_or_else(|| {
                SessionError::runtime(
                    459,
                    format!("estimation sample of {name} is not available in the data in memory"),
                )
            })?,
    };
    let active_sample = if is_svy_est {
        eval_svy_subpop_mask(session, &sample, e.get_macro("subpop"))?
    } else {
        sample.clone()
    };
    let k = est.b.len();

    let (meta, eqs, mut stripes, mut b, mut d) = match cmd.as_str() {
        "regress" if is_svy_est => {
            // Black-box Stata 19.5: `svy: regress` in `suest` omits `lnvar` and posts equation
            // `_` (single-model) or `<name>` (multi-model).
            let stripes: Vec<(String, String)> = est
                .stripes
                .iter()
                .map(|(_, t)| (String::new(), t.clone()))
                .collect();
            let meta = ScoreMeta::SvyRegress;
            let d = compute_svy_bread(session, &est, &meta, &active_sample, wtype, &wexp_raw)?;
            (meta, vec!["_".to_string()], stripes, est.b.clone(), d)
        }
        "regress" => {
            let rmse = scalar_of(e, "rmse")
                .ok_or_else(|| SessionError::runtime(322, format!("{name}: e(rmse) not found")))?;
            let n_m = scalar_of(e, "N").unwrap_or(0.0);
            let mut stripes: Vec<(String, String)> = est
                .stripes
                .iter()
                .map(|(_, t)| ("mean".to_string(), t.clone()))
                .collect();
            stripes.push(("lnvar".to_string(), "_cons".to_string()));
            let mut b = est.b.clone();
            b.push((rmse * rmse).ln());
            let kk = k + 1;
            let mut d = vec![0.0; kk * kk];
            for r in 0..k {
                for c in 0..k {
                    d[r * kk + c] = est.v[r * k + c];
                }
            }
            d[k * kk + k] = if n_m > 0.0 { 2.0 / n_m } else { 0.0 };
            (
                ScoreMeta::Regress,
                vec!["mean".to_string(), "lnvar".to_string()],
                stripes,
                b,
                d,
            )
        }
        "logit" | "logistic" => {
            let eq = est
                .stripes
                .first()
                .map(|(eq, _)| eq.clone())
                .filter(|eq| !eq.is_empty())
                .unwrap_or_else(|| est.depvar.clone());
            let stripes = est
                .stripes
                .iter()
                .map(|(_, t)| (eq.clone(), t.clone()))
                .collect();
            (
                ScoreMeta::Logit,
                vec![eq],
                stripes,
                est.b.clone(),
                est.v.clone(),
            )
        }
        "probit" => {
            let eq = est
                .stripes
                .first()
                .map(|(eq, _)| eq.clone())
                .filter(|eq| !eq.is_empty())
                .unwrap_or_else(|| est.depvar.clone());
            let stripes = est
                .stripes
                .iter()
                .map(|(_, t)| (eq.clone(), t.clone()))
                .collect();
            (
                ScoreMeta::Probit,
                vec![eq],
                stripes,
                est.b.clone(),
                est.v.clone(),
            )
        }
        "intreg" => {
            let mut deps = est.depvar.split_whitespace();
            let (Some(dep1), Some(dep2)) = (deps.next(), deps.next()) else {
                return Err(SessionError::runtime(
                    322,
                    format!("{name}: intreg requires two dependent variables"),
                ));
            };
            if k < 1 {
                return Err(SessionError::runtime(
                    322,
                    format!("{name}: malformed intreg estimates"),
                ));
            }
            let kx = est.stripes.iter().filter(|(eq, _)| eq == "model").count();
            let aw_model = if wtype == SuestWeightKind::Analytic {
                Some(compute_model_aw_norm(session, &sample, &wexp_raw)?)
            } else {
                None
            };
            let stripes = est.stripes.clone();
            let eqs = collect_eqnames(&stripes);
            (
                ScoreMeta::Intreg {
                    dep1: dep1.to_string(),
                    dep2: dep2.to_string(),
                    kx,
                    aw_model,
                },
                eqs,
                stripes,
                est.b.clone(),
                est.v.clone(),
            )
        }
        "tobit" => {
            if k < 1 {
                return Err(SessionError::runtime(
                    322,
                    format!("{name}: malformed tobit estimates"),
                ));
            }
            let kx = k - 1;
            let ll = parse_tobit_bound(e.get_macro("llopt"));
            let ul = parse_tobit_bound(e.get_macro("ulopt"));
            let stripes = est.stripes.clone();
            let eqs = collect_eqnames(&stripes);
            (
                ScoreMeta::Tobit { kx, ll, ul },
                eqs,
                stripes,
                est.b.clone(),
                est.v.clone(),
            )
        }
        "poisson" => {
            let eq = est
                .stripes
                .first()
                .map(|(eq, _)| eq.clone())
                .filter(|eq| !eq.is_empty())
                .unwrap_or_else(|| est.depvar.clone());
            let stripes = est
                .stripes
                .iter()
                .map(|(_, t)| (eq.clone(), t.clone()))
                .collect();
            (
                ScoreMeta::Poisson,
                vec![eq],
                stripes,
                est.b.clone(),
                est.v.clone(),
            )
        }
        "nbreg" => {
            if k < 1 {
                return Err(SessionError::runtime(
                    322,
                    format!("{name}: malformed nbreg estimates"),
                ));
            }
            let kx = k - 1;
            let constant_disp = e
                .get_macro("dispers")
                .is_some_and(|s| s.eq_ignore_ascii_case("constant"))
                || est
                    .stripes
                    .last()
                    .is_some_and(|(_, t)| t.eq_ignore_ascii_case("lndelta"));
            let stripes = est.stripes.clone();
            let eqs = collect_eqnames(&stripes);
            (
                ScoreMeta::Nbreg { kx, constant_disp },
                eqs,
                stripes,
                est.b.clone(),
                est.v.clone(),
            )
        }
        "ologit" | "oprobit" => {
            let cats: Vec<f64> = est
                .extra_matrices
                .get("cat")
                .map(|m| {
                    m.values
                        .iter()
                        .filter_map(|c| match c {
                            MatrixCell::Finite(v) => Some(*v),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            if cats.len() < 2 {
                return Err(SessionError::runtime(
                    322,
                    format!("{name}: ordered model lacks e(cat)"),
                ));
            }
            let ncut = cats.len() - 1;
            if k < ncut {
                return Err(SessionError::runtime(
                    322,
                    format!("{name}: malformed ordered estimates"),
                ));
            }
            let kx = k - ncut;
            let stripes = est.stripes.clone();
            let eqs = collect_eqnames(&stripes);
            (
                ScoreMeta::Ordered {
                    kx,
                    probit: cmd == "oprobit",
                    cats,
                },
                eqs,
                stripes,
                est.b.clone(),
                est.v.clone(),
            )
        }
        "mlogit" => {
            let outs: Vec<f64> = est
                .extra_matrices
                .get("out")
                .or_else(|| est.extra_matrices.get("cat"))
                .map(|m| {
                    m.values
                        .iter()
                        .filter_map(|c| match c {
                            MatrixCell::Finite(v) => Some(*v),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let base_outcome = scalar_of(e, "baseout")
                .or_else(|| scalar_of(e, "basecat"))
                .ok_or_else(|| {
                    SessionError::runtime(322, format!("{name}: mlogit lacks e(baseout)"))
                })?;
            // Count distinct equations in posting order.
            let mut eq_list: Vec<String> = Vec::new();
            for (eq, _) in &est.stripes {
                if eq_list.last() != Some(eq) {
                    eq_list.push(eq.clone());
                }
            }
            let n_eq = eq_list.len();
            if n_eq == 0 || k % n_eq != 0 {
                return Err(SessionError::runtime(
                    322,
                    format!("{name}: malformed mlogit estimates"),
                ));
            }
            let kx = k / n_eq;
            let (eq_outcomes, base_eq_pos) = if n_eq == outs.len() {
                let bpos = outs.iter().position(|&o| (o - base_outcome).abs() <= 1e-12);
                (outs, bpos)
            } else if n_eq + 1 == outs.len() {
                let non_base: Vec<f64> = outs
                    .into_iter()
                    .filter(|&o| (o - base_outcome).abs() > 1e-12)
                    .collect();
                (non_base, None)
            } else {
                return Err(SessionError::runtime(
                    322,
                    format!("{name}: mlogit e(out) does not match equation count"),
                ));
            };
            let stripes = est.stripes.clone();
            let eqs = collect_eqnames(&stripes);
            (
                ScoreMeta::Mlogit {
                    kx,
                    eq_outcomes,
                    base_eq_pos,
                    base_outcome,
                },
                eqs,
                stripes,
                est.b.clone(),
                est.v.clone(),
            )
        }
        other => {
            return Err(SessionError::runtime(
                322,
                format!("{name} was estimated with {other}; suest does not support {other}"),
            ));
        }
    };
    // For `svy:`-estimated non-regress models, `est.v` holds the Taylor-linearized VCE rather
    // than the model-based inverse Hessian; recompute `D = H^{-1}` on `active_sample`.
    if is_svy_est && !matches!(meta, ScoreMeta::SvyRegress) {
        d = compute_svy_bread(session, &est, &meta, &active_sample, wtype, &wexp_raw)?;
    }
    // Keep exact row-major sizes even for degenerate inputs.
    let kk = stripes.len();
    d.resize(kk * kk, 0.0);
    b.resize(kk, 0.0);
    stripes.truncate(kk);
    let pclass: Vec<f64> = if let Some(pc_mat) = e.get_matrix("b_pclass")
        && pc_mat.values.len() == kk
    {
        pc_mat
            .values
            .iter()
            .map(|c| match c {
                MatrixCell::Finite(v) => *v,
                _ => 0.0,
            })
            .collect()
    } else if cmd == "tobit" {
        stripes
            .iter()
            .map(|(eq, _)| if eq == "/" { 4.0 } else { 1.0 })
            .collect()
    } else {
        stripes
            .iter()
            .map(|(eq, _)| if eq == "/" { 2.0 } else { 0.0 })
            .collect()
    };
    Ok(ModelBlock {
        name: name.to_string(),
        meta,
        est,
        sample,
        active_sample,
        is_svy_est,
        wtype,
        wexp_raw,
        wexp_norm,
        eqs,
        stripes,
        b,
        pclass,
        d,
    })
}

fn numeric_at(session: &StataSession, var: &str, row: usize) -> Option<f64> {
    match session.dataset().variable(var)?.data().get_num(row) {
        Some(StataNum::Finite(v)) if v.is_finite() => Some(v),
        _ => None,
    }
}

fn number_at(column: &ColumnData, row: usize) -> Option<f64> {
    match column.get_num(row) {
        Some(StataNum::Finite(v)) if v.is_finite() => Some(v),
        _ => None,
    }
}

/// `e(offset)`: a variable, or `ln(<var>)` for `exposure()`. A variable that is gone has no numbers.
enum Offset<'a> {
    None,
    Is(Option<&'a ColumnData>),
    LogOf(Option<&'a ColumnData>),
}

impl<'a> Offset<'a> {
    fn of(session: &'a StataSession, est: &EstimationResult) -> Self {
        let column = |name: &str| session.dataset().variable(name).map(|v| v.data());
        let text = est.macros.get("offset").map_or("", |text| text.trim());
        let logged = text.strip_prefix("ln(").and_then(|s| s.strip_suffix(')'));
        match logged {
            _ if text.is_empty() => Self::None,
            Some(inner) => Self::LogOf(column(inner.trim())),
            None => Self::Is(column(text)),
        }
    }

    fn at(&self, row: usize) -> Option<f64> {
        match self {
            Self::None => Some(0.0),
            Self::Is(column) => number_at((*column)?, row),
            Self::LogOf(column) => {
                let v = number_at((*column)?, row)?;
                (v > 0.0).then(|| v.ln())
            }
        }
    }
}

fn eval_tobit_bound(session: &StataSession, bound: &TobitBound, row: usize) -> Option<f64> {
    match bound {
        TobitBound::Const(v) => Some(*v),
        TobitBound::Var(var) => numeric_at(session, var, row),
    }
}

/// The unweighted scores of a model, row by row.
struct RowScores<'a> {
    session: &'a StataSession,
    meta: &'a ScoreMeta,
    design: DesignRows<'a>,
    depvar: Option<&'a ColumnData>,
    offset: Offset<'a>,
    /// Whether the logarithm of sigma has regressors: `intreg` with `het()`.
    has_het: bool,
    scores: Vec<f64>,
}

impl<'a> RowScores<'a> {
    fn of(session: &'a StataSession, est: &'a EstimationResult, meta: &'a ScoreMeta) -> Self {
        let data = session.dataset();
        Self {
            session,
            meta,
            design: est.design.rows(data),
            depvar: data.variable(&est.depvar).map(|v| v.data()),
            offset: Offset::of(session, est),
            has_het: est.macros.contains_key("het"),
            scores: Vec::new(),
        }
    }

    /// The scores of row `row` for the coefficients `b_vec`, `None` if a number is missing.
    fn get(&mut self, row: usize, b_vec: &[f64]) -> Result<Option<&[f64]>, SessionError> {
        Ok(self.find(row, b_vec)?.then_some(&self.scores[..]))
    }

    fn find(&mut self, row: usize, b_vec: &[f64]) -> Result<bool, SessionError> {
        let session = self.session;
        // Omitted columns are zero.
        let Some(x_all) = self.design.get(row)? else {
            return Ok(false);
        };
        let Some(off) = self.offset.at(row) else {
            return Ok(false);
        };
        let depvar = || number_at(self.depvar?, row);
        let v = &mut self.scores;
        v.clear();
        match self.meta {
            ScoreMeta::Regress => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let xb: f64 = x_all.iter().zip(b_vec).map(|(a, b)| a * b).sum::<f64>() + off;
                let s2 = b_vec[b_vec.len() - 1].exp();
                let resid = y - xb;
                v.extend(x_all.iter().map(|xi| xi * resid / s2));
                v.push(-0.5 + resid * resid / (2.0 * s2));
            }
            ScoreMeta::SvyRegress => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let xb: f64 = x_all.iter().zip(b_vec).map(|(a, b)| a * b).sum::<f64>() + off;
                let resid = y - xb;
                v.extend(x_all.iter().map(|xi| xi * resid));
            }
            ScoreMeta::Logit => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let eta: f64 = x_all.iter().zip(b_vec).map(|(a, b)| a * b).sum::<f64>() + off;
                let p = 1.0 / (1.0 + (-eta).exp());
                let yy = if y != 0.0 { 1.0 } else { 0.0 };
                v.extend(x_all.iter().map(|xi| (yy - p) * xi));
            }
            ScoreMeta::Probit => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let eta: f64 = x_all.iter().zip(b_vec).map(|(a, b)| a * b).sum::<f64>() + off;
                let lambda = if y != 0.0 {
                    inv_mills(eta)
                } else {
                    -inv_mills(-eta)
                };
                v.extend(x_all.iter().map(|xi| lambda * xi));
            }
            ScoreMeta::Intreg {
                dep1,
                dep2,
                kx,
                aw_model,
            } => {
                let v1 = numeric_at(session, dep1, row);
                let v2 = numeric_at(session, dep2, row);
                if v1.is_none() && v2.is_none() {
                    return Ok(false);
                }
                let mu: f64 = (0..*kx).map(|j| x_all[j] * b_vec[j]).sum::<f64>() + off;
                // Without `het()` the log of sigma is one parameter.
                let own_z = match self.has_het {
                    true => &x_all[*kx..],
                    false => &[1.0][..],
                };
                let ln_s: f64 = own_z.iter().zip(&b_vec[*kx..]).map(|(z, b)| z * b).sum();
                let aw_sqrt = aw_model.as_ref().map_or(1.0, |v| v[row].sqrt());
                let s = ln_s.exp() / aw_sqrt;
                let inv_s = 1.0 / s;
                let (d_mu, d_ls) = match (v1, v2) {
                    (Some(l), Some(u)) if (u - l).abs() == 0.0 => {
                        let z = (l - mu) * inv_s;
                        (z * inv_s, z * z - 1.0)
                    }
                    (None, Some(u)) => {
                        let z = (u - mu) * inv_s;
                        let lam = inv_mills(z);
                        (-lam * inv_s, -lam * z)
                    }
                    (Some(l), None) => {
                        let z = (mu - l) * inv_s;
                        let lam = inv_mills(z);
                        (lam * inv_s, -lam * z)
                    }
                    (Some(l), Some(u)) => {
                        let a = (l - mu) * inv_s;
                        let b = (u - mu) * inv_s;
                        let ln_p = ln_norm_interval(a, b);
                        if !ln_p.is_finite() {
                            (0.0, 0.0)
                        } else {
                            let fb = (-LN_SQRT_2PI - 0.5 * b * b - ln_p).exp();
                            let fa = (-LN_SQRT_2PI - 0.5 * a * a - ln_p).exp();
                            (-(fb - fa) * inv_s, -(b * fb - a * fa))
                        }
                    }
                    (None, None) => unreachable!(),
                };
                let (d_mu, d_ls) = (d_mu / aw_sqrt, d_ls / aw_sqrt);
                v.extend(x_all[..*kx].iter().map(|xj| d_mu * xj));
                v.extend(own_z.iter().map(|z| d_ls * z));
            }
            ScoreMeta::Tobit { kx, ll, ul } => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let ll_v = match ll {
                    Some(b) => eval_tobit_bound(session, b, row),
                    None => None,
                };
                let ul_v = match ul {
                    Some(b) => eval_tobit_bound(session, b, row),
                    None => None,
                };
                let mu: f64 = (0..*kx).map(|j| x_all[j] * b_vec[j]).sum::<f64>() + off;
                let var = b_vec[*kx];
                let sigma = var.sqrt();
                let (d_mu, d_v) = if let Some(lb) = ll_v
                    && y <= lb
                {
                    let z = (lb - mu) / sigma;
                    let lam = inv_mills(z);
                    (-lam / sigma, -lam * z / (2.0 * var))
                } else if let Some(ub) = ul_v
                    && y >= ub
                {
                    let z = (mu - ub) / sigma;
                    let lam = inv_mills(z);
                    (lam / sigma, -lam * z / (2.0 * var))
                } else {
                    let r = y - mu;
                    (r / var, (r * r - var) / (2.0 * var * var))
                };
                v.extend(x_all[..*kx].iter().map(|xj| d_mu * xj));
                v.push(d_v);
            }
            ScoreMeta::Poisson => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let eta: f64 = x_all.iter().zip(b_vec).map(|(a, b)| a * b).sum::<f64>() + off;
                let mu = eta.exp();
                let d = y - mu;
                v.extend(x_all.iter().map(|xi| d * xi));
            }
            ScoreMeta::Nbreg { kx, constant_disp } => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let eta: f64 = (0..*kx).map(|j| x_all[j] * b_vec[j]).sum::<f64>() + off;
                let theta = b_vec[*kx].clamp(-35.0, 35.0);
                let mu = eta.exp();
                let (d_eta, d_th) = if *constant_disp {
                    let delta = theta.exp();
                    if delta < 1e-12 {
                        (y - mu, 0.0)
                    } else {
                        let m = mu / delta;
                        let p = 1.0 / (1.0 + delta);
                        let ln_p = -delta.ln_1p();
                        let d_term = digamma_diff(y, m) + ln_p;
                        (m * d_term, -m * d_term + p * (y - mu))
                    }
                } else {
                    let alpha = theta.exp();
                    let am = alpha * mu;
                    if am < 1e-12 && alpha < 1e-12 {
                        (y - mu, 0.0)
                    } else {
                        let m = 1.0 / alpha;
                        let one_plus = 1.0 + am;
                        let d_e = (y - mu) / one_plus;
                        let d_t =
                            -m * (digamma_diff(y, m) - am.ln_1p() + alpha * (mu - y) / one_plus);
                        (d_e, d_t)
                    }
                };
                v.extend(x_all[..*kx].iter().map(|xj| d_eta * xj));
                v.push(d_th);
            }
            ScoreMeta::Ordered { kx, probit, cats } => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let Some(cat_idx) = cats.iter().position(|&c| (c - y).abs() <= 1e-12) else {
                    return Ok(false);
                };
                let eta: f64 = (0..*kx).map(|j| x_all[j] * b_vec[j]).sum::<f64>() + off;
                let ncut = cats.len() - 1;
                let cuts = &b_vec[*kx..*kx + ncut];
                v.resize(*kx + ncut, 0.0);
                let (d_eta, d_cu, d_cl) = if *probit {
                    if cat_idx == 0 {
                        let u = cuts[0] - eta;
                        let lam = inv_mills(u);
                        (-lam, lam, 0.0)
                    } else if cat_idx == ncut {
                        let l = cuts[ncut - 1] - eta;
                        let lam = inv_mills(-l);
                        (lam, 0.0, -lam)
                    } else {
                        let l = cuts[cat_idx - 1] - eta;
                        let u = cuts[cat_idx] - eta;
                        let ln_p = ln_norm_interval(l, u);
                        if !ln_p.is_finite() {
                            (0.0, 0.0, 0.0)
                        } else {
                            let fu = (-LN_SQRT_2PI - 0.5 * u * u - ln_p).exp();
                            let fl = (-LN_SQRT_2PI - 0.5 * l * l - ln_p).exp();
                            (fl - fu, fu, -fl)
                        }
                    }
                } else {
                    let logistic = |z: f64| 1.0 / (1.0 + (-z).exp());
                    if cat_idx == 0 {
                        let fu = logistic(cuts[0] - eta);
                        let one_m = 1.0 - fu;
                        (-one_m, one_m, 0.0)
                    } else if cat_idx == ncut {
                        let fl = logistic(cuts[ncut - 1] - eta);
                        (fl, 0.0, -fl)
                    } else {
                        let l = cuts[cat_idx - 1] - eta;
                        let u = cuts[cat_idx] - eta;
                        let fl = logistic(l);
                        let fu = logistic(u);
                        let p = (fu - fl).max(1e-300);
                        let du = fu * (1.0 - fu) / p;
                        let dl = fl * (1.0 - fl) / p;
                        (fu + fl - 1.0, du, -dl)
                    }
                };
                for j in 0..*kx {
                    v[j] = d_eta * x_all[j];
                }
                if cat_idx < ncut {
                    v[*kx + cat_idx] = d_cu;
                }
                if cat_idx > 0 {
                    v[*kx + cat_idx - 1] = d_cl;
                }
            }
            ScoreMeta::Mlogit {
                kx,
                eq_outcomes,
                base_eq_pos,
                base_outcome,
            } => {
                let Some(y) = depvar() else {
                    return Ok(false);
                };
                let n_eq = eq_outcomes.len();
                let mut etas = Vec::with_capacity(n_eq);
                let mut max_eta = 0.0_f64;
                for e_idx in 0..n_eq {
                    if Some(e_idx) == *base_eq_pos {
                        etas.push(0.0);
                        continue;
                    }
                    let start = e_idx * *kx;
                    let eta: f64 = (0..*kx).map(|j| x_all[start + j] * b_vec[start + j]).sum();
                    if eta > max_eta {
                        max_eta = eta;
                    }
                    etas.push(eta);
                }
                let mut denom = if base_eq_pos.is_none() {
                    (-max_eta).exp()
                } else {
                    0.0
                };
                for (e_idx, &eta) in etas.iter().enumerate() {
                    if Some(e_idx) == *base_eq_pos {
                        denom += (-max_eta).exp();
                    } else {
                        denom += (eta - max_eta).exp();
                    }
                }
                let lse = max_eta + denom.ln();
                v.resize(n_eq * *kx, 0.0);
                let is_base_y = (y - *base_outcome).abs() <= 1e-12;
                for (e_idx, &out_v) in eq_outcomes.iter().enumerate() {
                    if Some(e_idx) == *base_eq_pos {
                        continue;
                    }
                    let p_m = (etas[e_idx] - lse).exp();
                    let ind = if !is_base_y && (y - out_v).abs() <= 1e-12 {
                        1.0
                    } else {
                        0.0
                    };
                    let diff = ind - p_m;
                    let start = e_idx * *kx;
                    for j in 0..*kx {
                        v[start + j] = diff * x_all[start + j];
                    }
                }
            }
        }
        Ok(true)
    }
}

/// Adds the scores of all models, one behind the other.
struct AllScores<'a> {
    models: Vec<(&'a ModelBlock, usize, RowScores<'a>)>,
}

impl<'a> AllScores<'a> {
    /// The scores of each model begin at its place in `offsets`.
    fn of(session: &'a StataSession, blocks: &'a [ModelBlock], offsets: &[usize]) -> Self {
        let models = blocks.iter().zip(offsets).map(|(block, &at)| {
            let scores = RowScores::of(session, &block.est, &block.meta);
            (block, at, scores)
        });
        Self {
            models: models.collect(),
        }
    }

    /// `out += weight s` for the scores `s` of row `row`, which are zero outside of the active
    /// sample of a model.
    fn add_row(&mut self, row: usize, weight: f64, out: &mut [f64]) -> Result<(), SessionError> {
        for (block, at, scores) in &mut self.models {
            if block.active_sample[row]
                && let Some(scores) = scores.get(row, &block.b)?
            {
                for (to, score) in out[*at..].iter_mut().zip(scores) {
                    *to += weight * *score;
                }
            }
        }
        Ok(())
    }
}

/// `sums += f s s'` for the scores `s`. `filled` is room for a list of columns.
fn add_outer(sums: &mut [f64], s: &[f64], f: f64, filled: &mut Vec<usize>) {
    filled.clear();
    filled.extend((0..s.len()).filter(|&c| s[c] != 0.0));
    // Zeros add nothing, but for a product with something that is not finite.
    let few = 2 * filled.len() < s.len() && filled.iter().all(|&c| (f * s[c]).is_finite());
    for &r in &*filled {
        let fs = f * s[r];
        let sums = &mut sums[r * s.len()..][..s.len()];
        if few {
            for &c in &*filled {
                sums[c] += fs * s[c];
            }
        } else {
            for (sum, x) in sums.iter_mut().zip(s) {
                *sum += fs * *x;
            }
        }
    }
}

/// Ordered key for survey strata / PSUs (matching `svy.rs` exact value comparison).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum SvyKey {
    Num(u64),
    Str(Vec<u8>),
    Row(usize),
}

fn svy_var_key(session: &StataSession, var: &str, row: usize) -> Result<SvyKey, SessionError> {
    let col = session
        .dataset()
        .variable(var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?
        .data();
    match col.get(row) {
        Some(crate::dataset::StataValue::Numeric(StataNum::Finite(v))) if v.is_finite() => {
            let norm = if v == 0.0 { 0.0 } else { v };
            Ok(SvyKey::Num(norm.to_bits()))
        }
        Some(crate::dataset::StataValue::Str(s)) if !s.is_empty() => {
            Ok(SvyKey::Str(s.into_bytes()))
        }
        Some(crate::dataset::StataValue::StrBytes(b)) if !b.is_empty() => Ok(SvyKey::Str(b)),
        Some(crate::dataset::StataValue::StrL(l)) if !l.as_bytes().is_empty() => {
            Ok(SvyKey::Str(l.as_bytes().to_vec()))
        }
        _ => Err(SessionError::runtime(
            459,
            format!("missing values in survey design variable {var}"),
        )),
    }
}

/// Taylor-linearized stratified PSU meat matrix over `union` rows, returning
/// `(meat, n_pop, n_strata, n_psu, any_missing_single)`.
#[allow(clippy::too_many_lines)]
fn compute_svy_meat(
    session: &StataSession,
    svy_design: &SuestSvyDesign,
    blocks: &[ModelBlock],
    offsets: &[usize],
    union: &[bool],
    union_weights: Option<&[f64]>,
    k: usize,
) -> Result<(Vec<f64>, f64, usize, usize, bool), SessionError> {
    let mut strata_map: BTreeMap<SvyKey, BTreeMap<SvyKey, Vec<usize>>> = BTreeMap::new();
    // The scores of the union's rows one after the other, and where those of a row begin.
    let mut row_scores: Vec<f64> = Vec::new();
    let mut starts = vec![0; union.len()];
    let mut scores = AllScores::of(session, blocks, offsets);
    let mut n_pop = 0.0;
    for (row, &in_u) in union.iter().enumerate() {
        if !in_u {
            continue;
        }
        let w_mult = union_weights.map_or(1.0, |ws| ws[row]);
        n_pop += w_mult;
        let skey = match &svy_design.strata1 {
            Some(v) => svy_var_key(session, v, row)?,
            None => SvyKey::Row(0),
        };
        let pkey = match &svy_design.su1 {
            Some(v) => svy_var_key(session, v, row)?,
            None => SvyKey::Row(row),
        };
        strata_map
            .entry(skey)
            .or_default()
            .entry(pkey)
            .or_default()
            .push(row);
        starts[row] = row_scores.len();
        row_scores.resize(row_scores.len() + k, 0.0);
        if w_mult != 0.0 {
            scores.add_row(row, w_mult, &mut row_scores[starts[row]..])?;
        }
    }
    let scores_of = |row: usize| &row_scores[starts[row]..][..k];

    let n_strata = strata_map.len();
    let n_psu: usize = strata_map.values().map(BTreeMap::len).sum();
    let mut grand_mean = vec![0.0; k];
    if svy_design.singleunit == "centered" && n_psu > 0 {
        for psu_map in strata_map.values() {
            for ridxs in psu_map.values() {
                for &ri in ridxs {
                    let sc = scores_of(ri);
                    for c in 0..k {
                        grand_mean[c] += sc[c];
                    }
                }
            }
        }
        let inv = 1.0 / (n_psu as f64);
        for g in &mut grand_mean {
            *g *= inv;
        }
    }

    let mut meat = vec![0.0; k * k];
    let mut multi_strata = 0usize;
    let mut single_strata = 0usize;
    let mut any_missing_single = false;
    for psu_map in strata_map.values() {
        let nh = psu_map.len();
        let first_row = psu_map.values().next().and_then(|r| r.first()).copied();
        let fpc_factor = match (&svy_design.fpc1, first_row) {
            (Some(fvar), Some(ri)) => {
                let fv = numeric_at(session, fvar, ri).ok_or_else(|| {
                    SessionError::runtime(459, format!("missing values in fpc variable {fvar}"))
                })?;
                if fv >= nh as f64 {
                    (1.0 - (nh as f64) / fv).max(0.0)
                } else if (0.0..=1.0).contains(&fv) {
                    (1.0 - fv).max(0.0)
                } else {
                    1.0
                }
            }
            _ => 1.0,
        };
        if nh < 2 {
            if fpc_factor == 0.0 {
                continue;
            }
            single_strata += 1;
            match svy_design.singleunit.as_str() {
                "certainty" | "scaled" => {}
                "centered" => {
                    if let Some(ridxs) = psu_map.values().next() {
                        let mut z = vec![0.0; k];
                        for &ri in ridxs {
                            let sc = scores_of(ri);
                            for c in 0..k {
                                z[c] += sc[c];
                            }
                        }
                        for a in 0..k {
                            let da = z[a] - grand_mean[a];
                            for b in 0..k {
                                meat[a * k + b] += fpc_factor * da * (z[b] - grand_mean[b]);
                            }
                        }
                    }
                }
                _ => {
                    any_missing_single = true;
                }
            }
            continue;
        }
        multi_strata += 1;
        let nhf = nh as f64;
        let mut z_list: Vec<Vec<f64>> = Vec::with_capacity(nh);
        let mut z_mean = vec![0.0; k];
        for ridxs in psu_map.values() {
            let mut z = vec![0.0; k];
            for &ri in ridxs {
                let sc = scores_of(ri);
                for c in 0..k {
                    z[c] += sc[c];
                }
            }
            for c in 0..k {
                z_mean[c] += z[c] / nhf;
            }
            z_list.push(z);
        }
        let scale = fpc_factor * (nhf / (nhf - 1.0));
        for z in &z_list {
            for a in 0..k {
                let da = z[a] - z_mean[a];
                if da == 0.0 {
                    continue;
                }
                let sda = scale * da;
                for b in 0..k {
                    meat[a * k + b] += sda * (z[b] - z_mean[b]);
                }
            }
        }
    }
    if svy_design.singleunit == "scaled" && single_strata > 0 && multi_strata > 0 {
        let factor = (multi_strata + single_strata) as f64 / (multi_strata as f64);
        for val in &mut meat {
            *val *= factor;
        }
    }
    Ok((meat, n_pop, n_strata, n_psu, any_missing_single))
}

/// Execute `suest namelist [, vce(cluster clustvar) cluster(clustvar) svy level(#) dir
/// coeflegend]`.
#[allow(clippy::too_many_lines)]
pub fn exec_suest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (names_text, opts_text) = split_options(rest);
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut cluster: Option<String> = None;
    let mut explicit_svy = false;
    let mut display = DisplayOptions::default();
    for opt in parse_options(opts_text)? {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().unwrap_or_default().trim();
        if is_level_option(&lower) {
            level = parse_level_option(opt.arg.as_deref())?;
            continue;
        }
        match lower.as_str() {
            "vce" => {
                let mut words = arg.split_whitespace();
                let kind = words.next().unwrap_or_default().to_ascii_lowercase();
                if kind.len() >= 2 && "cluster".starts_with(&kind) {
                    let var = words.next().ok_or_else(|| {
                        SessionError::syntax("vce(cluster) requires a cluster variable")
                    })?;
                    cluster = Some(var.to_string());
                } else if !kind.is_empty() && "robust".starts_with(&kind) {
                    cluster = None;
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("vce({arg}) not allowed"),
                    ));
                }
            }
            "cl" | "clu" | "clus" | "clust" | "cluste" | "cluster" => {
                cluster = Some(arg.to_string());
            }
            "dir" | "coeflegend" | "eform" | "noheader" | "notable" => {
                if lower == "noheader" {
                    display.noheader = true;
                }
                if lower == "notable" {
                    display.notable = true;
                }
            }
            "svy" => {
                opt.no_arg()?;
                explicit_svy = true;
            }
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    let mut names: Vec<String> = Vec::new();
    for word in names_text.split_whitespace() {
        // Black-box Stata 19.5: `.` is the stored result that is active, if it is one, and a result
        // that the list names twice counts once.
        let listed = if word == "." {
            let active = session.e_returns().get_macro("_estimates_name");
            let active = active.filter(|name| session.stored_estimates().contains_key(*name));
            vec![active.unwrap_or(word).to_string()]
        } else {
            super::estimates::listed_results(session, word)?
        };
        for name in listed {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    if names.is_empty() && !names_text.trim().is_empty() {
        return Err(SessionError::syntax("no estimation results are stored"));
    }
    if names.is_empty() {
        // Replay.
        let Some(active) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if active.cmd != "suest" {
            return Err(SessionError::runtime(198, "namelist required"));
        }
        active.publish_with_display(session, level, display)?;
        post_table_r(session, &active, level, display);
        return Ok(());
    }

    session.materialize_deferred_esample();
    let n_rows = session.dataset().n_obs();
    let mut blocks = Vec::with_capacity(names.len());
    for name in &names {
        if name == "." {
            let Some(active_est) = session.active_estimation().cloned() else {
                return Err(SessionError::runtime(301, "last estimates not found"));
            };
            let active_e = session.e_returns().clone();
            let active_sample = session
                .e_sample()
                .filter(|m| m.len() == n_rows)
                .map(<[bool]>::to_vec);
            blocks.push(build_block(
                session,
                name,
                &active_e,
                Some(&active_est),
                active_sample,
            )?);
        } else {
            let slot = session
                .stored_estimates()
                .get(name)
                .cloned()
                .ok_or_else(|| {
                    SessionError::runtime(111, format!("estimation result {name} not found"))
                })?;
            blocks.push(build_block(
                session,
                name,
                &slot.e_returns,
                slot.estimation.as_ref(),
                Some(stored_rows(session, &slot.effective_sample_var())?),
            )?);
        }
    }

    // Black-box Stata 19.5: cannot mix `svy:` and non-`svy` models (`r(322)`).
    let any_svy_est = blocks.iter().any(|b| b.is_svy_est);
    let all_svy_est = blocks.iter().all(|b| b.is_svy_est);
    if any_svy_est && !all_svy_est {
        return Err(SessionError::runtime(
            322,
            "cannot combine svy and non-svy estimation results in suest",
        ));
    }
    let svy_mode = all_svy_est || explicit_svy;
    if svy_mode && cluster.is_some() {
        return Err(SessionError::runtime(
            198,
            "option vce(cluster) not allowed with svy",
        ));
    }

    // Resolve and validate survey design when in `svy_mode`.
    // Black-box Stata 19.5: both `svy:` models and `suest ..., svy` read the active `svyset`
    // design currently in memory (including `dof(#)` and updated PSU/strata/FPC/singleunit,
    // failing with `r(119)` after `svyset, clear`), requiring all combined models to match
    // the active `svyset` weight specification (`r(322)` otherwise).
    let active_svy_design: Option<SuestSvyDesign> = if svy_mode {
        let d = crate::estimation::svy::SvyDesign::load(session)
            .ok_or_else(|| SessionError::runtime(119, "data not set up for svy, use svyset"))?;
        if d.stages > 1 {
            return Err(SessionError::not_implemented("multi-stage suest, svy"));
        }
        let wexp_raw = d.wexp.clone().unwrap_or_default();
        let wexp_norm = normalize_wexp(&wexp_raw);
        let svy_has_w = d.wtype.is_some() && !wexp_norm.is_empty();
        let svy_is_iw = d.wtype.as_deref() == Some("iweight");
        for b in &blocks {
            if svy_has_w {
                let expected_wt = if all_svy_est && !svy_is_iw {
                    SuestWeightKind::Probability
                } else {
                    SuestWeightKind::Importance
                };
                if b.wtype != expected_wt || b.wexp_norm != wexp_norm {
                    return Err(SessionError::runtime(
                        322,
                        format!(
                            "{} has weights inconsistent with current svyset settings",
                            b.name
                        ),
                    ));
                }
            } else if b.wtype != SuestWeightKind::None {
                return Err(SessionError::runtime(
                    322,
                    format!("{} has weights inconsistent with unweighted svyset", b.name),
                ));
            }
        }
        Some(SuestSvyDesign {
            su1: d.su1.filter(|s| !s.is_empty() && s != "_n"),
            strata1: d.strata1.filter(|s| !s.is_empty()),
            fpc1: d.fpc1.filter(|s| !s.is_empty()),
            wtype: d.wtype,
            wexp_raw,
            singleunit: d.singleunit,
            dof: d.dof,
        })
    } else {
        None
    };

    // Black-box Stata 19.5: all combined models must share the exact same `(wtype, wexp)`.
    let common_wtype = blocks[0].wtype;
    let common_wexp_raw = blocks[0].wexp_raw.clone();
    let common_wexp_norm = blocks[0].wexp_norm.clone();
    for b in &blocks[1..] {
        if b.wtype != common_wtype || b.wexp_norm != common_wexp_norm {
            return Err(SessionError::runtime(
                322,
                "inconsistent weighting types or weight expressions across models in suest",
            ));
        }
    }

    let multi = blocks.len() > 1;
    let mut union: Vec<bool> = (0..n_rows)
        .map(|r| blocks.iter().any(|b| b.sample[r]))
        .collect();

    // Evaluate shared weights over the union sample (normalizing `aweight` once over positive-
    // weight rows in the union; keeping zero-weight rows in `svy:` survey design samples;
    // allowing signed finite `iweight` values; rejecting negative `fweight`/`aweight`/`pweight`
    // with `r(402)` and non-integer `fweight` with `r(401)`).
    let svy_allows_neg_w =
        active_svy_design.as_ref().and_then(|d| d.wtype.as_deref()) == Some("iweight");
    let union_weights: Option<Vec<f64>> = if common_wtype != SuestWeightKind::None {
        let expr = common_wexp_raw.trim().trim_start_matches('=').trim();
        let ast = parse_expr(expr)?;
        let mut ws = vec![0.0; n_rows];
        let mut wsum = 0.0;
        let mut n_pos_aw = 0usize;
        for (r, in_u) in union.iter_mut().enumerate() {
            if !*in_u {
                continue;
            }
            let v = match eval_expr(&ast, session, Some(r))?.as_num()? {
                StataNum::Finite(x) if x.is_finite() => {
                    if svy_mode {
                        if x < 0.0 && !svy_allows_neg_w {
                            return Err(SessionError::runtime(402, "negative weights encountered"));
                        }
                        x
                    } else {
                        match common_wtype {
                            SuestWeightKind::Frequency => {
                                if x < 0.0 {
                                    return Err(SessionError::runtime(
                                        402,
                                        "negative weights encountered",
                                    ));
                                }
                                if (x - x.round()).abs() > 1e-9 {
                                    return Err(SessionError::runtime(
                                        401,
                                        "may not use noninteger frequency weights",
                                    ));
                                }
                                x
                            }
                            SuestWeightKind::Analytic => {
                                if x < 0.0 {
                                    return Err(SessionError::runtime(
                                        402,
                                        "negative weights encountered",
                                    ));
                                }
                                if x > 0.0 {
                                    wsum += x;
                                    n_pos_aw += 1;
                                }
                                x
                            }
                            SuestWeightKind::Importance => x,
                            SuestWeightKind::None | SuestWeightKind::Probability => unreachable!(),
                        }
                    }
                }
                _ => {
                    if svy_mode {
                        *in_u = false;
                    }
                    0.0
                }
            };
            ws[r] = v;
        }
        if !svy_mode && common_wtype == SuestWeightKind::Analytic && n_pos_aw > 0 && wsum > 0.0 {
            let scale = (n_pos_aw as f64) / wsum;
            for (r, &in_u) in union.iter().enumerate() {
                if in_u && ws[r] > 0.0 {
                    ws[r] *= scale;
                }
            }
        }
        Some(ws)
    } else {
        None
    };
    let n_union = union.iter().filter(|&&u| u).count();

    // Stacked stripes, coefficients, pclass, and bread `D`.
    let mut stripes = Vec::new();
    let mut b = Vec::new();
    let mut pclass = Vec::new();
    let mut offsets = Vec::with_capacity(blocks.len());
    for block in &blocks {
        offsets.push(stripes.len());
        let eq_prefix = if block.name == "." {
            "_LAST"
        } else {
            block.name.as_str()
        };
        for ((eq, term), &pc) in block.stripes.iter().zip(&block.pclass) {
            let is_free_param = eq == "/";
            let out_eq = if multi {
                if is_free_param {
                    format!("/{eq_prefix}")
                } else if eq.is_empty() || eq == "_" {
                    eq_prefix.to_string()
                } else {
                    format!("{eq_prefix}_{eq}")
                }
            } else {
                eq.clone()
            };
            stripes.push((out_eq, term.clone()));
            pclass.push(MatrixCell::Finite(pc));
        }
        b.extend_from_slice(&block.b);
    }
    let k = stripes.len();
    let mut d = vec![0.0; k * k];
    for (block, &off) in blocks.iter().zip(&offsets) {
        let kb = block.stripes.len();
        for r in 0..kb {
            for c in 0..kb {
                d[(off + r) * k + off + c] = block.d[r * kb + c];
            }
        }
    }

    // Compute sandwich meat, covariance, and survey/cluster metadata.
    let mut svy_stats: Option<(f64, usize, usize)> = None;
    let mut n_clusters = 0usize;
    let mut v = if let Some(ref svy_design) = active_svy_design {
        let (meat, n_pop, n_strata, n_psu, any_missing_single) = compute_svy_meat(
            session,
            svy_design,
            &blocks,
            &offsets,
            &union,
            union_weights.as_deref(),
            k,
        )?;
        svy_stats = Some((n_pop, n_strata, n_psu));
        if any_missing_single {
            vec![0.0; k * k]
        } else {
            let dm = matmul(&d, &meat, k);
            matmul(&dm, &d, k)
        }
    } else {
        // Active non-zero-weight rows for cluster/observation meat counts (matching Stata 19.5:
        // zero-weight rows stay in `e(N)` but are excluded from active clusters and `G/(G-1)`).
        let active_meat: Vec<bool> = (0..n_rows)
            .map(|r| union[r] && union_weights.as_ref().is_none_or(|ws| ws[r] != 0.0))
            .collect();
        let active_rows: Vec<usize> = (0..n_rows).filter(|&r| active_meat[r]).collect();
        // The cluster of every active row, numbered as they appear.
        let clusters = match &cluster {
            Some(var) => {
                let column = session
                    .dataset()
                    .variable(var)
                    .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?
                    .data();
                Some(number_rows(column, &active_rows))
            }
            None => None,
        };
        // Black-box Stata 19.5: a missing (numeric `.`/`.a`-`.z` or empty string) cluster id inside
        // the combined estimation sample is `_rc = 459`; outside it, it is ignored.
        if let Some(var) = &cluster {
            let column = session
                .dataset()
                .variable(var)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?
                .data();
            if union
                .iter()
                .enumerate()
                .any(|(r, &u)| u && column.get(r).is_none_or(|v| v.is_missing()))
            {
                return Err(SessionError::runtime(
                    459,
                    format!("missing values in cluster variable {var}"),
                ));
            }
        }
        n_clusters = clusters.as_ref().map_or(active_rows.len(), |(_, n)| *n);

        let mut meat = vec![0.0; k * k];
        let mut scores = AllScores::of(session, &blocks, &offsets);
        let weight = |row: usize| union_weights.as_ref().map_or(1.0, |ws| ws[row]);
        let mut filled = Vec::with_capacity(k);
        let mut row_s = vec![0.0; k];
        let scale = if common_wtype == SuestWeightKind::Frequency && cluster.is_none() {
            let mut w_total = 0.0;
            for &row in &active_rows {
                w_total += weight(row);
                row_s.fill(0.0);
                scores.add_row(row, 1.0, &mut row_s)?;
                add_outer(&mut meat, &row_s, weight(row), &mut filled);
            }
            if w_total > 1.0 {
                w_total / (w_total - 1.0)
            } else {
                1.0
            }
        } else {
            match &clusters {
                None => {
                    for &row in &active_rows {
                        row_s.fill(0.0);
                        scores.add_row(row, weight(row), &mut row_s)?;
                        add_outer(&mut meat, &row_s, 1.0, &mut filled);
                    }
                }
                Some((of_row, _)) => {
                    let mut sums = vec![0.0; n_clusters * k];
                    for (&row, &cluster) in active_rows.iter().zip(of_row) {
                        scores.add_row(row, weight(row), &mut sums[cluster as usize * k..][..k])?;
                    }
                    for sums in sums.chunks_exact(k.max(1)) {
                        add_outer(&mut meat, sums, 1.0, &mut filled);
                    }
                }
            }
            let g = n_clusters as f64;
            if g > 1.0 { g / (g - 1.0) } else { 1.0 }
        };

        let dm = matmul(&d, &meat, k);
        let mut v_out = matmul(&dm, &d, k);
        for val in &mut v_out {
            *val *= scale;
        }
        v_out
    };
    // Exact symmetry.
    for r in 0..k {
        for c in 0..r {
            let avg = 0.5 * (v[r * k + c] + v[c * k + r]);
            v[r * k + c] = avg;
            v[c * k + r] = avg;
        }
    }
    // Black-box Stata 19.5: `suest` posts `e(rank)` from the combined model bread `D`
    // (sum of non-omitted parameters across combined models), not capped by `N_clust - 1`.
    let rank = crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&d, k);

    let mut scalars = BTreeMap::new();
    scalars.insert("N".to_string(), StataScalar::from_f64(n_union as f64));
    scalars.insert("rank".to_string(), StataScalar::from_f64(rank as f64));
    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), "suest".to_string());
    for (i, block) in blocks.iter().enumerate() {
        macros.insert(format!("eqnames{}", i + 1), block.eqs.join(" "));
    }
    macros.insert("names".to_string(), names.join(" "));
    if let (Some(svy_design), Some((n_pop, n_strata, n_psu))) = (&active_svy_design, svy_stats) {
        let df_r = svy_design
            .dof
            .unwrap_or_else(|| (n_psu.saturating_sub(n_strata)) as f64);
        scalars.insert("N_pop".to_string(), StataScalar::from_f64(n_pop));
        scalars.insert(
            "N_strata".to_string(),
            StataScalar::from_f64(n_strata as f64),
        );
        scalars.insert("N_psu".to_string(), StataScalar::from_f64(n_psu as f64));
        scalars.insert("df_r".to_string(), StataScalar::from_f64(df_r));
        scalars.insert("stages".to_string(), StataScalar::from_f64(1.0));
        macros.insert("prefix".to_string(), "svy".to_string());
        macros.insert("vce".to_string(), "linearized".to_string());
        macros.insert("vcetype".to_string(), "Linearized".to_string());
        macros.insert("singleunit".to_string(), svy_design.singleunit.clone());
        if let Some(ref su) = svy_design.su1 {
            macros.insert("su1".to_string(), su.clone());
        }
        if let Some(ref st) = svy_design.strata1 {
            macros.insert("strata1".to_string(), st.clone());
        }
        if let Some(ref fp) = svy_design.fpc1 {
            macros.insert("fpc1".to_string(), fp.clone());
        }
        if let Some(ref wt) = svy_design.wtype {
            macros.insert("wtype".to_string(), wt.clone());
            macros.insert("wexp".to_string(), svy_design.wexp_raw.clone());
        }
    } else {
        macros.insert("vcetype".to_string(), "Robust".to_string());
        match common_wtype {
            SuestWeightKind::None | SuestWeightKind::Probability => {}
            SuestWeightKind::Frequency => {
                macros.insert("wtype".to_string(), "fweight".to_string());
                macros.insert("wexp".to_string(), common_wexp_raw);
            }
            SuestWeightKind::Importance => {
                macros.insert("wtype".to_string(), "iweight".to_string());
                macros.insert("wexp".to_string(), common_wexp_raw);
            }
            SuestWeightKind::Analytic => {
                macros.insert("wtype".to_string(), "aweight".to_string());
                macros.insert("wexp".to_string(), common_wexp_raw);
            }
        }
        match &cluster {
            Some(var) => {
                macros.insert("vce".to_string(), "cluster".to_string());
                macros.insert("clustvar".to_string(), var.clone());
                scalars.insert(
                    "N_clust".to_string(),
                    StataScalar::from_f64(n_clusters as f64),
                );
            }
            None => {
                macros.insert("vce".to_string(), "robust".to_string());
            }
        }
    }
    macros.insert("properties".to_string(), "b V".to_string());
    let mut extra = BTreeMap::new();
    extra.insert(
        "b_pclass".to_string(),
        StataMatrix {
            rows: 1,
            cols: k,
            row_stripes: vec![(String::new(), "r1".to_string())],
            col_stripes: stripes.clone(),
            values: pclass,
            notes: Default::default(),
        },
    );
    let result = EstimationResult {
        cmd: "suest".to_string(),
        depvar: String::new(),
        title: if svy_mode {
            "Survey: Simultaneous results for ".to_string() + &names.join(", ")
        } else {
            "Simultaneous results for ".to_string() + &names.join(", ")
        },
        stripes,
        b,
        v,
        scalars,
        macros,
        extra_matrices: extra,
        esample: union,
        design: FittedDesignSpec {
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
        use_t_dist: svy_mode,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)?;
    post_table_r(session, &result, level, display);
    Ok(())
}

fn matmul(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    if b.iter().all(|cell| cell.is_finite()) {
        // The zeros of `a` add zeros.
        return matrix_product(a, b, [k, k, k]);
    }
    let mut out = vec![0.0; k * k];
    for r in 0..k {
        for m in 0..k {
            let x = a[r * k + m];
            if x == 0.0 {
                continue;
            }
            for c in 0..k {
                out[r * k + c] += x * b[m * k + c];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::session::{MatrixCell, StataScalar, StataSession};

    const MODELS: &str = r#"
        set seed 3
        set obs 1200
        generate double x = rnormal()
        generate double z = rnormal()
        generate byte b = x - z + rnormal() > 0
        generate long id = 1 + mod(_n * 7, 400)
        generate str name = "u" + string(id * 3 + 1000)
        generate double half = id / 2 - 50
        generate long row = 5000 - _n
        logit b x
        estimates store second
        logit b x z
        estimates store first
    "#;

    /// The variances after `command`, row by row.
    fn variances(session: &mut StataSession, command: &str) -> Vec<f64> {
        session.run_script(command).unwrap();
        let cells = &session.e_returns().get_matrix("V").unwrap().values;
        let numbers = cells.iter().map(|cell| match cell {
            MatrixCell::Finite(v) => *v,
            other => panic!("{command}: {other:?}"),
        });
        numbers.collect()
    }

    #[test]
    fn many_clusters_of_every_type() {
        let mut session = StataSession::new(std::env::temp_dir());
        session.run_script(MODELS).unwrap();
        let numbers = variances(&mut session, "suest first second, vce(cluster id)");
        let clusters = session.e_returns().get_scalar("N_clust");
        assert!(matches!(clusters, Some(StataScalar::Float(400.0))));
        for other in ["name", "half"] {
            let command = format!("suest first second, vce(cluster {other})");
            assert_eq!(numbers, variances(&mut session, &command), "{other}");
        }
        // Every model has the variances of its own fit with these clusters.
        for (command, width, start) in [
            ("logit b x z, vce(cluster id)", 3, 0),
            ("logit b x, vce(cluster id)", 2, 3),
        ] {
            let alone = variances(&mut session, command);
            for (at, v) in alone.iter().enumerate() {
                let together = numbers[(start + at / width) * 5 + start + at % width];
                assert!((v - together).abs() < 1e-14, "{command}: {v} {together}");
            }
        }
    }

    #[test]
    fn a_cluster_for_every_row_is_no_cluster() {
        let mut session = StataSession::new(std::env::temp_dir());
        session.run_script(MODELS).unwrap();
        let rows = variances(&mut session, "suest first second");
        let clusters = variances(&mut session, "suest first second, vce(cluster row)");
        assert_eq!(rows, clusters);
    }
}
