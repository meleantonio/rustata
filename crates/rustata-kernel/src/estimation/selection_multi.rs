//! Pure-Rust sample-selection, endogenous-treatment, multivariate discrete, conditional logit,
//! and multi-equation linear system estimators:
//!
//! - `heckman`: Heckman selection model (full ML default & `twostep` with Heckman-Greene VCE).
//! - `heckprobit`: Probit model with sample selection (ML via Genz bivariate normal CDF).
//! - `etregress`: Linear regression with endogenous treatment effects (ML & `twostep`).
//! - `biprobit`: Bivariate probit (shared-RHS and two-equation forms, ML via Genz $\Phi_2$).
//! - `mprobit`: Multinomial probit (independent errors, 15-point Gauss-Hermite quadrature).
//! - `clogit`: Conditional fixed-effects logistic regression (exact Krailo-Pike / Howard
//!   differentiated DP recursion; core engine reused by `xtlogit, fe` in M2).
//! - `sureg` / `reg3`: Zellner SUR and 3SLS multi-equation linear systems (`corr`, `isure`,
//!   `ireg3`, `2sls`, `ols`, `sure`, `small`, `dfk`, `dfk2`, `endog()`, `exog()`, `inst()`).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use rustata_mata::choice_sets::{Choices, DpOrder, Evaluation, LANES, Member, Work, part_width};
use rustata_mata::triangles::{
    CrossCells, SIDE, add_cross_products, add_outer_product, add_weighted_rows, unpack_upper,
};
use rustata_mata::vmath;

use crate::commands::{extract_if_in, is_valid_stata_varname, parse_options, split_options};
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::dataset::{ColumnData, StataNum, StataStorageType, StataValue, StataVariable};
use crate::estimation::VceOptionBuilder;
use crate::estimation::bivariate_rows::{BiprobitAt, BivariateTerms, TERMS, bivariate_terms};
use crate::estimation::count_censored::{resolve_ml_vce, validate_ml_vce, wald_model_test};
use crate::estimation::design_rows::{DesignRows, Index, likelihood_threads, row_dots_from};
use crate::estimation::factor::{
    ExpandedDesignMatrix, FittedColumnSpec, FittedComponent, expand_design_matrix,
    expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_vec;
use crate::estimation::glm_count::parse_stata_float;
use crate::estimation::gradient_steps::{
    Block, Equation, MOVED, POINTS, StepModel, gradients_at_steps,
};
use crate::estimation::gram::screen_collinear_sequential;
use crate::estimation::group_numbers::places_by_key;
use crate::estimation::heavy_math::{
    BvnAtRho, aux_column_spec, bvn_cdf, bvn_cdf_derivs, combine_designs, continuous_column_spec,
    extract_paren_groups, extract_system_eq_chunks, gauss_hermite_normal, inv_mills,
    inv_mills_deriv, inv_mills_each, ln_norm_cdf, ln_norm_cdf_and_inv_mills,
    ln_norm_cdf_inv_mills_and_deriv, maximize_damped, maximize_damped_spd, norm_cdf, norm_pdf,
    parse_paren_eqs, parse_single_paren_eq, resolve_single_var, single_level_column_spec,
    split_leading_tokens, weighted_ols,
};
use crate::estimation::ml_common::{
    COLLINEAR_TOL, MlDerivs, MlFit, MlProblem, ModelDataSpec, Technique, VceSpec, abbrev,
    build_model_data, chi2_tail, cluster_groups, cross, cross_vec, effective_n, embed, f_tail,
    fmt_value, gather_x, invert_sym, is_ignorable_ml_option, kept_values, mat_vec, matmul,
    mirror_upper, parse_iterate, parse_vce, put, put_macros, put_weight_macros, sandwich,
    screen_collinear, screen_collinear_with_threads, sym_eigen, sym_invsym_pivoted, symmetrize,
    wald,
};
use crate::estimation::normal_rows::mills;
use crate::estimation::ordered_products::{Cells, FEW_COLS};
use crate::estimation::panel_columns::{PanelColumns, small};
use crate::estimation::probit::{build_omitted_screen_cols, probit_as_is, screen_column_float32};
use crate::estimation::product_factor::reject_blocks;
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink,
    abbreviated_display_option, is_level_option, parse_level_option,
};
use crate::estimation::row_blocks::{
    self, ROWS, add_index, add_up, in_row_order, index_of, multiply, multiply_all, needs_scores,
    no_derivs, rows_before, sum_in_order,
};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::estimation::system_instruments::{Instruments, Limits, independent_columns};
use crate::parallel::for_each_task;
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::session::{MatrixCell, SessionError, StataMatrix, StataMissing, StataSession};

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

// ---------------------------------------------------------------------------------------------
// Shared helpers: quick univariate probit, VCE, replay, select()/treat() parsing
// ---------------------------------------------------------------------------------------------

struct QuickProbitMl<'a> {
    x: DesignRows<'a>,
    y: &'a [bool],
    w: &'a [f64],
    off: &'a [f64],
    p: usize,
}

impl QuickProbitMl<'_> {
    /// The log likelihood of the `rows`, and in a block of three columns its derivative by the index
    /// and the second one, times -1.
    fn rows<const K: usize>(
        &self,
        b: &[f64],
        rows: Range<usize>,
        terms: &mut row_blocks::Block<K>,
    ) {
        let y = &self.y[rows.clone()];
        let mut z = index_of(&self.x, b, self.off, &rows);
        for (z, y) in z.iter_mut().zip(y) {
            *z = if *y { *z } else { -*z };
        }
        mills(&z[..y.len()], terms);
        if let [_, slope, curvature] = &mut terms[..] {
            for (slope, y) in slope.iter_mut().zip(y) {
                *slope = if *y { *slope } else { -*slope };
            }
            curvature.iter_mut().for_each(|v| *v = -*v);
        }
    }
}

impl MlProblem for QuickProbitMl<'_> {
    fn dim(&self) -> usize {
        self.p
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        sum_in_order(self.y.len(), self.x.threads(), |rows, terms| {
            self.rows(b, rows.clone(), terms);
            let good = rows_before(rows.len(), |k| terms[0][k].is_finite());
            multiply(&mut terms[0], &self.w[rows]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let n = self.y.len();
        let mut ll = 0.0;
        let mut grad = vec![0.0; self.p];
        let mut h = Vec::with_capacity(n);
        let compute = |rows: Range<usize>, terms: &mut row_blocks::Block<3>| {
            self.rows(b, rows.clone(), terms);
            multiply_all(terms, &self.w[rows.clone()]);
            rows.len()
        };
        in_row_order(n, self.x.threads(), compute, |rows, terms| {
            let [li, slope, curvature] = terms.each_ref().map(|v| &v[..rows.len()]);
            add_up(&mut ll, li);
            add_index(&self.x, self.p, &rows, slope, &mut grad);
            h.extend_from_slice(curvature);
        });
        let neg_h = self.x.xtx_by_rows(&h);
        MlDerivs { ll, grad, neg_h }
    }
}

fn fit_quick_probit(
    x: &[f64],
    y: &[bool],
    w: &[f64],
    off: &[f64],
    p: usize,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<(Vec<f64>, Vec<f64>, f64), SessionError> {
    let n = y.len();
    let x = if DesignRows::mostly_zeros(&[x], p) {
        DesignRows::nonzero_of(x, n, p)
    } else {
        DesignRows::all(x, n, p)
    }
    .with_threads(threads);
    let prob = QuickProbitMl { x, y, w, off, p };
    let fit = maximize_damped(&prob, vec![0.0; p], 150, cancel)?;
    let v = match invert_sym(&fit.derivs.neg_h, p) {
        Some(inv) => inv,
        None => sym_invsym_pivoted(&fit.derivs.neg_h, p).0,
    };
    Ok((fit.b, v, fit.derivs.ll))
}

fn parse_twostep_capable_vce(arg: &str) -> Result<VceSpec, SessionError> {
    let trimmed = arg.trim();
    if abbrev(&trimmed.to_ascii_lowercase(), "conventional", 4) {
        return Ok(VceSpec::Unadjusted);
    }
    parse_vce(trimmed)
}

fn opg_variance_pivoted_multi(
    p: usize,
    scores: &[f64],
    w: &[f64],
    weight_kind: Option<WeightKind>,
) -> (Vec<f64>, usize) {
    let n = w.len();
    let mut info = vec![0.0; p * p];
    let is_fw = matches!(weight_kind, Some(WeightKind::Frequency));
    for i in 0..n {
        let s = &scores[i * p..(i + 1) * p];
        let mult = if is_fw { w[i] } else { w[i] * w[i] };
        for a in 0..p {
            let sa = mult * s[a];
            for b in a..p {
                info[a * p + b] += sa * s[b];
            }
        }
    }
    for a in 0..p {
        for b in (a + 1)..p {
            info[b * p + a] = info[a * p + b];
        }
    }
    sym_invsym_pivoted(&info, p)
}

#[allow(clippy::too_many_arguments)]
fn compute_vce_generic(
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
    let (bread, rank_h) = match invert_sym(neg_h, p) {
        Some(inv) => (inv, p),
        None => sym_invsym_pivoted(neg_h, p),
    };
    match vce {
        VceSpec::Oim | VceSpec::Unadjusted => Ok((bread, rank_h)),
        VceSpec::Opg => Ok(opg_variance_pivoted_multi(p, scores, w, weight_kind)),
        VceSpec::Robust => {
            let v = sandwich(&bread, p, scores, w, weight_kind, None, n_eff);
            let (_, rk) = sym_invsym_pivoted(&v, p);
            Ok((v, rk))
        }
        VceSpec::Cluster(_) => {
            let v = sandwich(&bread, p, scores, w, weight_kind, clusters, n_eff);
            let (_, rk) = sym_invsym_pivoted(&v, p);
            Ok((v, rk))
        }
        VceSpec::Eim | VceSpec::Hac { .. } => unreachable!(),
    }
}

fn try_replay_multi(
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

struct ParsedSelectSpec {
    depvar: Option<String>,
    rhs_raw: String,
    noconstant: bool,
    offset_var: Option<String>,
}

/// The outcome of `varlist` and its regressors. Black-box Stata 19.5: `y = x` is `y x` here.
fn split_outcome(varlist: &str) -> (&str, &str) {
    let (depvar, rest) = match varlist.find(|c: char| c == '=' || c.is_whitespace()) {
        Some(end) => varlist.split_at(end),
        None => (varlist, ""),
    };
    let rest = rest.trim_start();
    match rest.strip_prefix('=') {
        Some(list) if !list.starts_with('=') => (depvar, list.trim()),
        _ => (depvar, rest.trim_end()),
    }
}

fn parse_select_clause(
    session: &StataSession,
    raw: &str,
) -> Result<ParsedSelectSpec, SessionError> {
    let (body, opts_raw) = split_options(raw);
    let mut noconstant = false;
    let mut offset_var = None;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if abbrev(&lower, "noconstant", 3) && opt.arg.is_none() {
            noconstant = true;
        } else if abbrev(&lower, "offset", 3) {
            let v = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset_var = Some(resolve_single_var(session, v));
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed in select()/treat()", opt.name),
            ));
        }
    }
    let trimmed = body.trim();
    let (depvar, rhs_raw) = if let Some(eq_pos) = trimmed.find('=') {
        let lhs = trimmed[..eq_pos].trim();
        let rhs = trimmed[eq_pos + 1..].trim();
        if lhs.is_empty() {
            return Err(SessionError::syntax(
                "dependent variable required before '='",
            ));
        }
        (Some(resolve_single_var(session, lhs)), rhs.to_string())
    } else {
        (None, trimmed.to_string())
    };
    Ok(ParsedSelectSpec {
        depvar,
        rhs_raw,
        noconstant,
        offset_var,
    })
}

fn add_generated_var(
    session: &mut StataSession,
    name: &str,
    values: &[Option<f64>],
    label: &str,
) -> Result<(), SessionError> {
    let n_obs = session.dataset().n_obs();
    let mut col = ColumnData::empty_of_type(StataStorageType::Double, n_obs);
    for row in 0..n_obs {
        match values.get(row).copied().flatten() {
            Some(v) if v.is_finite() => {
                col.set_value(row, StataValue::Numeric(StataNum::from_f64(v)))?;
            }
            _ => {
                col.set_value(
                    row,
                    StataValue::Numeric(StataNum::Missing(StataMissing::Dot)),
                )?;
            }
        }
    }
    let mut var = StataVariable::new(name, col);
    var.label = Some(label.to_string());
    session.dataset_mut().add_variable(var)
}

/// Build selection-model estimation sample where:
/// - `Z` (selection covariates), `sel_dep` (if given), `sel_off`, cluster, weights must be non-missing on ALL kept rows;
/// - When `sel_dep` is NOT given, a row is selected iff `depvar` and all outcome covariates `X` and `out_off` are non-missing (and non-selected iff `depvar` is missing);
/// - When `sel_dep` IS given, a row is selected iff `sel_dep != 0`, and selected rows with missing `depvar` or outcome `X` are excluded!
type SelectionSampleOut = (SampleIndexMap, Vec<bool>, Vec<f64>, Vec<f64>);

#[allow(clippy::too_many_arguments)]
fn build_selection_sample(
    session: &StataSession,
    if_expr: Option<String>,
    in_range: Option<crate::commands::InRange>,
    weight: Option<crate::estimation::sample::WeightSpec>,
    depvar: &str,
    sel_dep: Option<&str>,
    x_vars: &[String],
    z_vars: &[String],
    out_off: Option<&str>,
    sel_off: Option<&str>,
    extra_any: &[String],
) -> Result<SelectionSampleOut, SessionError> {
    // Validate outcome variables exist and are numeric
    for v in std::iter::once(depvar)
        .chain(x_vars.iter().map(String::as_str))
        .chain(out_off)
    {
        let col = session
            .dataset()
            .variable(v)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {v} not found")))?;
        if !col.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {v} is string; numeric variable required"
            )));
        }
    }

    let mut req_num = z_vars.to_vec();
    if let Some(sd) = sel_dep {
        req_num.push(sd.to_string());
    }
    if let Some(so) = sel_off {
        req_num.push(so.to_string());
    }

    let base = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: req_num,
            required_any_type_vars: extra_any.to_vec(),
            weight,
        },
    )?;

    let ds = session.dataset();
    let dep_col = ds.variable(depvar).unwrap().data();
    let sel_col = sel_dep.map(|sd| ds.variable(sd).unwrap().data());
    let x_cols: Vec<_> = x_vars
        .iter()
        .map(|v| ds.variable(v).unwrap().data())
        .collect();
    let out_off_col = out_off.map(|v| ds.variable(v).unwrap().data());

    let mut dropped = Vec::new();
    let mut selected = Vec::new();
    let mut y_vals = Vec::new();

    for (ki, &orig_row) in base.kept_rows().iter().enumerate() {
        let y_opt = match dep_col.get_num(orig_row) {
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        };
        let x_ok = x_cols
            .iter()
            .all(|c| matches!(c.get_num(orig_row), Some(StataNum::Finite(_))))
            && out_off_col
                .as_ref()
                .is_none_or(|c| matches!(c.get_num(orig_row), Some(StataNum::Finite(_))));
        let is_sel = match sel_col {
            Some(sc) => match sc.get_num(orig_row) {
                Some(StataNum::Finite(v)) => v != 0.0,
                _ => {
                    dropped.push(ki);
                    continue;
                }
            },
            None => y_opt.is_some(),
        };
        if is_sel {
            if let Some(yv) = y_opt
                && x_ok
            {
                selected.push(true);
                y_vals.push(yv);
            } else {
                dropped.push(ki);
            }
        } else {
            selected.push(false);
            y_vals.push(0.0);
        }
    }

    let solver_map = base.project_solver_drops(&dropped)?;
    let n = solver_map.n_solver();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let sample = SampleIndexMap::from_kept_rows(
        base.original_n_obs(),
        solver_map.solver_to_original().to_vec(),
    );
    let w = solver_map
        .solver_weights()
        .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    Ok((sample, selected, y_vals, w))
}

// ---------------------------------------------------------------------------------------------
// 1. heckman — Heckman selection model (ML & twostep)
// ---------------------------------------------------------------------------------------------

struct HeckmanMl<'a> {
    x: &'a [f64],
    z: &'a [f64],
    y: &'a [f64],
    sel: &'a [bool],
    w: &'a [f64],
    off_x: &'a [f64],
    off_z: &'a [f64],
    n: usize,
    px: usize,
    pz: usize,
    threads: usize,
}

/// `rho`, `sqrt(1 - rho^2)` and `sigma` of [`HeckmanMl`] at `L` points.
struct HeckmanPoints<const L: usize> {
    rho: [f64; L],
    s_rho: [f64; L],
    sigma: [f64; L],
}

impl<const L: usize> HeckmanPoints<L> {
    /// At the points with these last two parameters.
    fn new(at: impl Fn(usize) -> [f64; 2]) -> Self {
        let rho = std::array::from_fn(|e| at(e)[0].tanh());
        Self {
            rho,
            s_rho: rho.map(|r: f64| (1.0 - r * r).sqrt()),
            sigma: std::array::from_fn(|e| at(e)[1].exp()),
        }
    }
}

impl StepModel for HeckmanMl<'_> {
    type Points = HeckmanPoints<POINTS>;

    fn weights(&self) -> &[f64] {
        self.w
    }

    fn equations(&self) -> Vec<Equation<'_>> {
        let equation = |first, k, x, start| Equation {
            first,
            k,
            x,
            start: Some(start),
        };
        vec![
            equation(0, self.px, self.x, self.off_x),
            equation(self.px, self.pz, self.z, self.off_z),
        ]
    }

    #[inline(always)]
    fn derivatives(
        &self,
        points: &mut HeckmanPoints<POINTS>,
        rows: Range<usize>,
        index: &[Block],
        d: &mut [Block],
    ) {
        for (r, i) in rows.enumerate() {
            let row = self.row_derivs(i, &index[0][r], &index[1][r], points);
            for (d, row) in d.iter_mut().zip(row) {
                d[r] = row;
            }
        }
    }
}

impl HeckmanMl<'_> {
    /// The log likelihood and the scores of row `i`, one formula after the other.
    #[cfg(test)]
    fn obs_ll_and_grad(&self, i: usize, b: &[f64]) -> (f64, Vec<f64>) {
        let p = self.px + self.pz + 2;
        let mut g = vec![0.0; p];
        let athrho = b[self.px + self.pz];
        let lnsig = b[self.px + self.pz + 1];
        let rho = athrho.tanh();
        let omr2 = 1.0 - rho * rho;
        if !(omr2 > 1e-14 && lnsig.is_finite() && lnsig.abs() < 30.0) {
            return (f64::NEG_INFINITY, g);
        }
        let s_rho = omr2.sqrt();
        let sigma = lnsig.exp();

        let zrow = &self.z[i * self.pz..(i + 1) * self.pz];
        let mut zg = self.off_z[i];
        for j in 0..self.pz {
            zg += zrow[j] * b[self.px + j];
        }
        if !self.sel[i] {
            let li = ln_norm_cdf(-zg);
            let lam = inv_mills(-zg);
            for j in 0..self.pz {
                g[self.px + j] = -lam * zrow[j];
            }
            return (li, g);
        }
        let xrow = &self.x[i * self.px..(i + 1) * self.px];
        let mut xb = self.off_x[i];
        for j in 0..self.px {
            xb += xrow[j] * b[j];
        }
        let u = (self.y[i] - xb) / sigma;
        let arg = (zg + rho * u) / s_rho;
        let li = -LN_SQRT_2PI - lnsig - 0.5 * u * u + ln_norm_cdf(arg);
        let lam = inv_mills(arg);

        // Derivatives:
        // du/d(xb) = -1/sigma, du/d(lnsig) = -u
        // d(arg)/d(xb) = -rho / (sigma * s_rho)
        // d(arg)/d(zg) = 1 / s_rho
        // d(arg)/d(athrho): d(rho)/d(athrho) = omr2, d(1/s_rho)/d(rho) = rho / s_rho^3
        //   d(arg)/d(rho) = (u * s_rho^2 + rho * (zg + rho*u)) / s_rho^3 = (u + rho*zg) / s_rho^3
        //   => d(arg)/d(athrho) = (u + rho*zg) / s_rho
        // d(arg)/d(lnsig) = -rho * u / s_rho
        let d_xb = u / sigma - lam * rho / (sigma * s_rho);
        let d_zg = lam / s_rho;
        let d_athrho = lam * (u + rho * zg) / s_rho;
        let d_lnsig = -1.0 + u * u - lam * rho * u / s_rho;

        for j in 0..self.px {
            g[j] = d_xb * xrow[j];
        }
        for j in 0..self.pz {
            g[self.px + j] = d_zg * zrow[j];
        }
        g[self.px + self.pz] = d_athrho;
        g[self.px + self.pz + 1] = d_lnsig;
        (li, g)
    }

    /// The derivatives of the log likelihood of row `i` in `xb`, `zg`, `athrho` and `lnsig` at `L`
    /// points, as in [`Self::obs_ll_and_grad`].
    #[inline(always)]
    fn row_derivs<const L: usize>(
        &self,
        i: usize,
        xb: &[f64; L],
        zg: &[f64; L],
        at: &HeckmanPoints<L>,
    ) -> [[f64; L]; 4] {
        if !self.sel[i] {
            // Most groups of points leave this index as it is.
            let same = zg.iter().all(|z| z.to_bits() == zg[0].to_bits());
            let d_zg = if same {
                let [lam] = inv_mills_each(&[-zg[0]]);
                [-lam; L]
            } else {
                inv_mills_each(&zg.map(|zg| -zg)).map(|lam| -lam)
            };
            return [[0.0; L], d_zg, [0.0; L], [0.0; L]];
        }
        let HeckmanPoints { rho, s_rho, sigma } = at;
        let u: [f64; L] = std::array::from_fn(|e| (self.y[i] - xb[e]) / sigma[e]);
        let arg: [f64; L] = std::array::from_fn(|e| (zg[e] + rho[e] * u[e]) / s_rho[e]);
        let lam = inv_mills_each(&arg);
        [
            std::array::from_fn(|e| u[e] / sigma[e] - lam[e] * rho[e] / (sigma[e] * s_rho[e])),
            std::array::from_fn(|e| lam[e] / s_rho[e]),
            std::array::from_fn(|e| lam[e] * (u[e] + rho[e] * zg[e]) / s_rho[e]),
            std::array::from_fn(|e| -1.0 + u[e] * u[e] - lam[e] * rho[e] * u[e] / s_rho[e]),
        ]
    }

    /// Whether the point is in the parameter space. The gradient is zero outside.
    fn inside(rho: f64, lnsig: f64) -> bool {
        1.0 - rho * rho > 1e-14 && lnsig.is_finite() && lnsig.abs() < 30.0
    }

    /// The indexes `xb` and `zg` of all rows.
    fn indexes(&self, b: &[f64]) -> [Vec<f64>; 2] {
        let (bx, bz) = b[..self.px + self.pz].split_at(self.px);
        [
            row_dots_from(self.off_x.to_vec(), self.x, bx),
            row_dots_from(self.off_z.to_vec(), self.z, bz),
        ]
    }

    /// The sum over the rows of the gradients of [`Self::obs_ll_and_grad`].
    fn grad(&self, b: &[f64]) -> Vec<f64> {
        let (px, p) = (self.px, b.len());
        let mut grad = vec![0.0; p];
        let at = HeckmanPoints::new(|_| [b[p - 2], b[p - 1]]);
        let [xb, zg] = self.indexes(b);
        for (i, &w) in self.w.iter().enumerate() {
            let [[d_xb], [d_zg], [d_athrho], [d_lnsig]] =
                self.row_derivs(i, &[xb[i]], &[zg[i]], &at);
            let mut add = |first: usize, d: f64, row: &[f64]| {
                for (cell, x) in grad[first..].iter_mut().zip(row) {
                    *cell += w * (d * x);
                }
            };
            if self.sel[i] {
                add(0, d_xb, &self.x[i * px..(i + 1) * px]);
                add(p - 2, d_athrho, &[1.0]);
                add(p - 1, d_lnsig, &[1.0]);
            }
            add(px, d_zg, &self.z[i * self.pz..(i + 1) * self.pz]);
        }
        grad
    }

    /// The gradient at `b` and the negative Hessian that [`neg_hessian_from_grad`] forms from
    /// central differences of it. Every sum adds the terms of [`Self::obs_ll_and_grad`] in the
    /// same order.
    fn grad_and_neg_hessian(&self, b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let p = b.len();
        let h: Vec<f64> = b.iter().map(|v| 1e-6 * v.abs().max(1.0)).collect();
        // The last two parameters at point `e` of the group from `first` on.
        let last = |first: usize, e: usize| {
            [p - 2, p - 1].map(|j| match e {
                _ if first + e / 2 != j => b[j],
                _ if e.is_multiple_of(2) => b[j] + h[j],
                _ => b[j] - h[j],
            })
        };
        let points = |first| HeckmanPoints::new(|e| last(first, e));
        let groups = gradients_at_steps(self, b, &h, self.threads, points);

        // The last group has points to spare that move no coefficient, unless four divides `p`.
        let spare = 2 * (p % MOVED);
        let grad = match groups.last() {
            _ if !Self::inside(b[p - 2].tanh(), b[p - 1]) => vec![0.0; p],
            Some(group) if spare > 0 => group.grad.iter().map(|cell| cell[spare]).collect(),
            _ => self.grad(b),
        };
        let mut neg_h = vec![0.0; p * p];
        for group in groups {
            for (c, h) in h[group.first..].iter().take(MOVED).enumerate() {
                let exist = [2 * c, 2 * c + 1]
                    .map(|e| Self::inside(group.points.rho[e], last(group.first, e)[1]));
                group.write_column(c, *h, exist, &mut neg_h);
            }
        }
        symmetrize(&mut neg_h, p);
        (grad, neg_h)
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let (px, pz, p) = (self.px, self.pz, b.len());
        let mut sc = vec![0.0; self.n * p];
        if !Self::inside(b[p - 2].tanh(), b[p - 1]) {
            return sc;
        }
        let at = HeckmanPoints::new(|_| [b[p - 2], b[p - 1]]);
        let [xb, zg] = self.indexes(b);
        for (i, sc) in sc.chunks_exact_mut(p).enumerate() {
            let d = self.row_derivs(i, &[xb[i]], &[zg[i]], &at);
            let [[d_xb], [d_zg], [d_athrho], [d_lnsig]] = d;
            let z = &self.z[i * pz..(i + 1) * pz];
            (sc[px..].iter_mut().zip(z)).for_each(|(sc, z)| *sc = d_zg * z);
            if self.sel[i] {
                let x = &self.x[i * px..(i + 1) * px];
                sc.iter_mut().zip(x).for_each(|(sc, x)| *sc = d_xb * x);
                (sc[p - 2], sc[p - 1]) = (d_athrho, d_lnsig);
            }
        }
        sc
    }
}

impl MlProblem for HeckmanMl<'_> {
    fn dim(&self) -> usize {
        self.px + self.pz + 2
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let athrho = b[self.px + self.pz];
        let lnsig = b[self.px + self.pz + 1];
        if !athrho.is_finite() || athrho.abs() > 15.0 || !lnsig.is_finite() || lnsig.abs() > 25.0 {
            return f64::NEG_INFINITY;
        }
        let rho = athrho.tanh();
        let omr2 = 1.0 - rho * rho;
        if omr2 <= 1e-14 {
            return f64::NEG_INFINITY;
        }
        let s_rho = omr2.sqrt();
        let sigma = lnsig.exp();
        let [xb, zg] = self.indexes(b);
        let threads = if self.n < 32_768 { 1 } else { self.threads };
        sum_in_order(self.n, threads, |rows, [ll]| {
            let n = rows.len();
            // Where the outcome is known, its density comes on top.
            let [mut z, mut density] = [[0.0; ROWS]; 2];
            for (k, i) in rows.clone().enumerate() {
                let u = (self.y[i] - xb[i]) / sigma;
                density[k] = -LN_SQRT_2PI - lnsig - 0.5 * u * u;
                z[k] = if self.sel[i] {
                    (zg[i] + rho * u) / s_rho
                } else {
                    -zg[i]
                };
            }
            mills(&z[..n], std::slice::from_mut(ll));
            for (k, i) in rows.clone().enumerate() {
                ll[k] = if self.sel[i] {
                    density[k] + ll[k]
                } else {
                    ll[k]
                };
            }
            let good = rows_before(n, |k| ll[k].is_finite());
            multiply(ll, &self.w[rows]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        let ll = self.loglik(b);
        if !ll.is_finite() {
            return MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; p],
                neg_h: vec![0.0; p * p],
            };
        }
        let (grad, neg_h) = self.grad_and_neg_hessian(b);
        MlDerivs { ll, grad, neg_h }
    }
}

/// Execute `heckman depvar [indepvars] [if] [in] [weight], select(...) [twostep mills() options]`.
pub fn exec_heckman(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_heckman_inner(session, rest))
}

/// What `heckman, twostep` does with a correlation beyond 1.
const RHO_RULES: [&str; 4] = ["rhosigma", "rhotrunc", "rholimited", "rhoforce"];

fn exec_heckman_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut select_raw: Option<String> = None;
    let mut twostep = false;
    let mut rho_rule = None;
    let mut include_constant = true;
    let mut offset_out: Option<String> = None;
    let mut mills_var: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut techniques: Vec<String> = Vec::new();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "select", 3) {
            select_raw = Some(arg.unwrap_or_default());
        } else if abbrev(&lower, "twostep", 3) && arg.is_none() {
            twostep = true;
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset_out = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "mills", 4) || abbrev(&lower, "nshazard", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("mills() requires a new variable name"))?;
            if !is_valid_stata_varname(v) {
                return Err(SessionError::runtime(198, format!("{v} invalid name")));
            }
            if session.dataset().variable(v).is_some() {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {v} already defined"),
                ));
            }
            mills_var = Some(v.to_string());
        } else if lower == "vce" {
            vce_builder.set_vce(parse_twostep_capable_vce(arg.as_deref().unwrap_or(""))?)?;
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
            let list = arg.ok_or_else(|| SessionError::syntax("technique() requires a list"))?;
            techniques.push(list.trim().to_string());
        } else if let Some(rule) = RHO_RULES
            .iter()
            .find(|r| abbrev(&name, r, 4) && arg.is_none())
        {
            if rho_rule.replace(*rule).is_some() {
                return Err(SessionError::syntax(
                    "only one of rhosigma, rhotrunc, rholimited and rhoforce is allowed",
                ));
            }
        } else if is_ignorable_ml_option(&lower)
            || lower == "first"
            || lower == "noskip"
            || lower == "collinear"
            || lower == "from"
        {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    MlTolerances::from_command(rest)?;
    // Black-box Stata 19.5: `heckman, twostep` does not read the list. Otherwise the last list
    // counts, only in lower case, and only `bhhh` itself, not `bhhh 0`, changes the default VCE.
    let mut technique = Technique::default();
    if twostep && techniques.len() > 1 {
        return Err(SessionError::syntax("technique() may be given only once"));
    }
    let list = techniques.pop().filter(|_| !twostep).unwrap_or_default();
    if list.contains(|c: char| c.is_ascii_uppercase()) || technique.set(Some(&list)).is_err() {
        return Err(SessionError::runtime(
            111,
            format!("technique({list}) invalid"),
        ));
    }

    if try_replay_multi(session, "heckman", main_raw, level, display)? {
        return Ok(());
    }

    let sel_str =
        select_raw.ok_or_else(|| SessionError::runtime(198, "option select() required"))?;
    let sel_spec = parse_select_clause(session, &sel_str)?;
    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if twostep {
        if let Some(ref v) = vce_opt
            && !matches!(v, VceSpec::Unadjusted)
        {
            return Err(SessionError::runtime(
                198,
                format!("vce({}) not allowed with twostep", v.stata_name()),
            ));
        }
    } else if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    if twostep && let Some(ref wt) = weight {
        let rc = if wt.kind == WeightKind::Probability {
            198
        } else {
            101
        };
        return Err(SessionError::runtime(
            rc,
            "weights not allowed with twostep",
        ));
    }
    if weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Analytic)
    {
        return Err(SessionError::runtime(101, "aweight not allowed"));
    }
    let vce = if twostep {
        VceSpec::Unadjusted
    } else {
        let weight_kind = weight.as_ref().map(|w| w.kind);
        let default_vce = technique.vce(None, weight_kind).filter(|_| list == "bhhh");
        resolve_ml_vce(vce_opt.or(default_vce), weight_kind)?
    };
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, rhs_raw) = split_outcome(varlist);
    let depvar = resolve_single_var(session, dep_raw);
    let rhs_exp_str = expand_plain_wildcards(session.dataset(), rhs_raw)?;
    let parsed_x = parse_factor_varlist(&rhs_exp_str)?;
    let sel_rhs_exp_str = expand_plain_wildcards(session.dataset(), &sel_spec.rhs_raw)?;
    let parsed_z = parse_factor_varlist(&sel_rhs_exp_str)?;

    let mut ts_terms = vec![depvar.clone()];
    if let Some(ref sd) = sel_spec.depvar {
        ts_terms.push(sd.clone());
    }
    ts_terms.extend(parsed_x.referenced_variables());
    ts_terms.extend(parsed_z.referenced_variables());
    materialize_ts_columns(session, &ts_terms)?;

    let mut extra_any = Vec::new();
    if let VceSpec::Cluster(ref c) = vce {
        extra_any.push(c.clone());
    }

    let (sample, selected, y_vals, w) = build_selection_sample(
        session,
        if_expr,
        in_range,
        weight.clone(),
        &depvar,
        sel_spec.depvar.as_deref(),
        &parsed_x.referenced_variables(),
        &parsed_z.referenced_variables(),
        offset_out.as_deref(),
        sel_spec.offset_var.as_deref(),
        &extra_any,
    )?;

    let w_kind = weight.as_ref().map(|w| w.kind);

    let n = sample.n_kept();
    let sel_rows: Vec<usize> = (0..n).filter(|&i| selected[i]).collect();
    if sel_rows.is_empty() {
        return Err(SessionError::runtime(2000, "no selected observations"));
    }
    if sel_rows.len() == n {
        return Err(SessionError::runtime(2000, "no nonselected observations"));
    }
    let all_rows: Vec<usize> = (0..n).collect();
    let sel_eq_name = sel_spec
        .depvar
        .clone()
        .unwrap_or_else(|| "select".to_string());

    // Expand X on selected rows? Expand on full `sample` so column indexing matches, but screen X collinearity on `sel_rows`!
    // Wait: on non-selected rows, X variables might be missing if `select(varlist_s)` had no LHS!
    // Build X on `sel_sample` (selected rows only) so missing X on non-selected rows never fails expand_design_matrix!
    let sel_orig_rows: Vec<usize> = sel_rows.iter().map(|&i| sample.kept_rows()[i]).collect();
    let sel_sample = SampleIndexMap::from_kept_rows(sample.original_n_obs(), sel_orig_rows);
    let mut x_exp_sel = expand_design_matrix(
        session.dataset(),
        &sel_sample,
        &parsed_x,
        &depvar,
        include_constant,
    )?;
    let mut z_exp = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_z,
        &sel_eq_name,
        !sel_spec.noconstant,
    )?;

    let sel_w: Vec<f64> = sel_rows.iter().map(|&i| w[i]).collect();
    let sel_idx_local: Vec<usize> = (0..sel_rows.len()).collect();
    let kept_x = screen_collinear(&mut x_exp_sel, &sel_idx_local, &sel_w, false);
    let kept_z = screen_collinear(&mut z_exp, &all_rows, &w, false);

    let px = kept_x.len();
    let pz = kept_z.len();
    let x_sel_mat = gather_x(&x_exp_sel, &sel_idx_local, &kept_x);
    let z_mat = gather_x(&z_exp, &all_rows, &kept_z);

    // Scatter x_sel_mat into full n x px matrix (zeros on non-selected rows, never read when !sel[i])
    let mut x_full = vec![0.0; n * px];
    for (si, &i) in sel_rows.iter().enumerate() {
        x_full[i * px..(i + 1) * px].copy_from_slice(&x_sel_mat[si * px..(si + 1) * px]);
    }

    let off_z = match &sel_spec.offset_var {
        Some(v) => kept_values(session, v, &sample)?,
        None => vec![0.0; n],
    };
    let off_x_sel = match &offset_out {
        Some(v) => kept_values(session, v, &sel_sample)?,
        None => vec![0.0; sel_rows.len()],
    };
    let mut off_x_full = vec![0.0; n];
    for (si, &i) in sel_rows.iter().enumerate() {
        off_x_full[i] = off_x_sel[si];
    }

    let cancel = session.cancel_token().clone();
    let threads = likelihood_threads(n, session);
    // Step 1: Probit for selection equation
    let (gamma_hat, v_gamma, ll_probit) =
        fit_quick_probit(&z_mat, &selected, &w, &off_z, pz, threads, &cancel)?;

    let mut zg_all = vec![0.0; n];
    let mut lambda_all = vec![0.0; n];
    for i in 0..n {
        let mut zg = off_z[i];
        for j in 0..pz {
            zg += z_mat[i * pz + j] * gamma_hat[j];
        }
        zg_all[i] = zg;
        lambda_all[i] = inv_mills(zg);
    }

    // Step 2: OLS on selected rows with inverse Mills ratio
    let n_sel = sel_rows.len();
    let p_w = px + 1;
    let mut w_mat = vec![0.0; n_sel * p_w];
    let mut y_sel = vec![0.0; n_sel];
    let mut z_sel = vec![0.0; n_sel * pz];
    let mut delta_sel = vec![0.0; n_sel];
    for (si, &i) in sel_rows.iter().enumerate() {
        w_mat[si * p_w..si * p_w + px].copy_from_slice(&x_sel_mat[si * px..(si + 1) * px]);
        w_mat[si * p_w + px] = lambda_all[i];
        y_sel[si] = y_vals[i] - off_x_sel[si];
        z_sel[si * pz..(si + 1) * pz].copy_from_slice(&z_mat[i * pz..(i + 1) * pz]);
        let lam = lambda_all[i];
        delta_sel[si] = lam * (lam + zg_all[i]);
    }
    let ones_sel = vec![1.0; n_sel];
    let b_2s = weighted_ols(&w_mat, &y_sel, &ones_sel, n_sel, p_w)
        .ok_or_else(|| SessionError::runtime(498, "two-step regression singular"))?;
    let beta_2s = &b_2s[..px];
    let beta_lam = b_2s[px];

    let mut e_sq_sum = 0.0;
    let mut delta_sum = 0.0;
    for si in 0..n_sel {
        let mut pred = 0.0;
        for j in 0..p_w {
            pred += w_mat[si * p_w + j] * b_2s[j];
        }
        let r = y_sel[si] - pred;
        e_sq_sum += r * r;
        delta_sum += delta_sel[si];
    }
    let n_sel_f = n_sel as f64;
    let sigma2_raw = (e_sq_sum / n_sel_f + (delta_sum / n_sel_f) * beta_lam * beta_lam).max(1e-300);
    let sigma_raw = sigma2_raw.sqrt();
    let rho_2s_raw = beta_lam / sigma_raw;
    // Black-box Stata 19.5: by default (`rhosigma`) a correlation beyond 1 becomes 1, and sigma
    // becomes `|lambda|`, so that `lambda == rho * sigma` holds. `rhotrunc` leaves sigma alone.
    // `rhoforce` leaves both, and so does `rholimited`, but its variances count the squared
    // correlation as 1 in the part of the residuals. The start of the ML fit is that of `rhosigma`.
    let rho_rule = rho_rule.filter(|_| twostep).unwrap_or("rhosigma");
    let beyond = rho_2s_raw.abs() > 1.0;
    let rho_2s = match rho_rule {
        "rhosigma" | "rhotrunc" if beyond => rho_2s_raw.signum(),
        _ => rho_2s_raw,
    };
    let (sigma_2s, sigma2_2s) = if beyond && rho_rule == "rhosigma" {
        let s = beta_lam.abs();
        (s, s * s)
    } else {
        (sigma_raw, sigma2_raw)
    };

    let is_fw = w_kind == Some(WeightKind::Frequency);
    let n_eff = effective_n(&w, &all_rows, w_kind);
    let n_sel_eff: f64 = if is_fw {
        sel_rows.iter().map(|&i| w[i]).sum()
    } else {
        n_sel_f
    };
    let n_nonsel_eff = n_eff - n_sel_eff;

    if twostep {
        // Heckman-Greene corrected covariance matrix for [beta, lambda]
        let wtw = cross(&w_mat, &w_mat, &ones_sel, n_sel, p_w, p_w);
        let wtw_inv = invert_sym(&wtw, p_w)
            .ok_or_else(|| SessionError::runtime(498, "two-step design matrix singular"))?;
        let rho2 = rho_2s * rho_2s;
        let limited = match rho_rule {
            "rholimited" => rho2.min(1.0),
            _ => rho2,
        };
        let w1: Vec<f64> = delta_sel.iter().map(|&d| 1.0 - limited * d).collect();
        let m1 = cross(&w_mat, &w_mat, &w1, n_sel, p_w, p_w);
        let q_wz = cross(&w_mat, &z_sel, &delta_sel, n_sel, p_w, pz); // p_w x pz
        let qv = matmul(&q_wz, &v_gamma, p_w, pz, pz);
        let mut qvq = vec![0.0; p_w * p_w];
        for a in 0..p_w {
            for c in 0..p_w {
                let mut acc = 0.0;
                for m in 0..pz {
                    acc += qv[a * pz + m] * q_wz[c * pz + m];
                }
                qvq[a * p_w + c] = rho2 * acc;
            }
        }
        let mid: Vec<f64> = m1.iter().zip(&qvq).map(|(a, b)| a + b).collect();
        let tmp = matmul(&wtw_inv, &mid, p_w, p_w, p_w);
        let mut v_wl = matmul(&tmp, &wtw_inv, p_w, p_w, p_w);
        for v in &mut v_wl {
            *v *= sigma2_2s;
        }
        symmetrize(&mut v_wl, p_w);

        // Assemble [X, Z, /mills:lambda] (Stata order: X, Z, lambda; cross(X/lambda, Z) = 0)
        let p_act = px + pz + 1;
        let mut b_act = Vec::with_capacity(p_act);
        b_act.extend_from_slice(beta_2s);
        b_act.extend_from_slice(&gamma_hat);
        b_act.push(beta_lam);

        let mut v_act = vec![0.0; p_act * p_act];
        for a in 0..px {
            for c in 0..px {
                v_act[a * p_act + c] = v_wl[a * p_w + c];
            }
            v_act[a * p_act + (px + pz)] = v_wl[a * p_w + px];
            v_act[(px + pz) * p_act + a] = v_wl[px * p_w + a];
        }
        v_act[(px + pz) * p_act + (px + pz)] = v_wl[px * p_w + px];
        for a in 0..pz {
            for c in 0..pz {
                v_act[(px + a) * p_act + (px + c)] = v_gamma[a * pz + c];
            }
        }
        symmetrize(&mut v_act, p_act);
        // Black-box Stata 19.5: with a correlation beyond 1, the formula can give variances that no
        // estimator has. Where a covariance is larger than its two variances allow, the block of the
        // outcome equation becomes 0, but not its covariances with `lambda`.
        let is_impossible = (0..p_w).any(|a| {
            (0..a).any(|c| {
                let largest = (v_wl[a * p_w + a] * v_wl[c * p_w + c]).sqrt();
                v_wl[a * p_w + c].abs() > largest
            })
        });
        if is_impossible {
            for a in 0..px {
                v_act[a * p_act..a * p_act + px].fill(0.0);
            }
        }
        let (_, rank_act) = sym_invsym_pivoted(&v_act, p_act);

        let kx = x_exp_sel.spec.n_cols();
        let kz = z_exp.spec.n_cols();
        let k_total = kx + kz + 1;
        let mut act_cols = kept_x.clone();
        act_cols.extend(kept_z.iter().map(|&c| kx + c));
        act_cols.push(kx + kz);
        let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);

        let design = combine_designs(
            &depvar,
            &[&x_exp_sel.spec, &z_exp.spec],
            vec![aux_column_spec("/mills", "lambda")],
        );
        let stripes: Vec<(String, String)> =
            design.columns.iter().map(|c| c.stripe.clone()).collect();

        // The test leaves out the slopes without a positive variance given everything else in the
        // model and the slopes that it takes before them.
        let is_constant =
            |c: &FittedColumnSpec| matches!(c.components.as_slice(), [FittedComponent::Constant]);
        let (slopes, others): (Vec<usize>, Vec<usize>) =
            (0..p_act).partition(|&a| a < px && !is_constant(&design.columns[kept_x[a]]));
        let tested = pivots_after(&v_act, p_act, &others, slopes);
        let non_cons_x: Vec<usize> = tested.into_iter().map(|a| kept_x[a]).collect();
        let (chi2, df_m) = wald(&b_full, &v_full, k_total, &non_cons_x);
        let selambda = v_wl[px * p_w + px].sqrt();

        let mut scalars = BTreeMap::new();
        put(&mut scalars, "N", n_eff);
        put(&mut scalars, "N_selected", n_sel_eff);
        put(&mut scalars, "N_nonselected", n_nonsel_eff);
        // Without a list of outcome variables, there is no test at all.
        let df_shown = match design.columns[..kx].iter().all(is_constant) {
            true => f64::NAN,
            false => df_m as f64,
        };
        put(&mut scalars, "df_m", df_shown);
        put(&mut scalars, "chi2", chi2);
        put(&mut scalars, "p", chi2_tail(df_m as f64, chi2));
        put(&mut scalars, "rho", rho_2s);
        put(&mut scalars, "sigma", sigma_2s);
        put(&mut scalars, "lambda", beta_lam);
        put(&mut scalars, "selambda", selambda);
        put(&mut scalars, "fconverged", 1.0);
        put(&mut scalars, "rank", rank_act as f64);

        let mut macros = BTreeMap::new();
        let dep_macro = match &sel_spec.depvar {
            Some(sd) => format!("{depvar} {sd}"),
            None => depvar.clone(),
        };
        put_macros(
            &mut macros,
            &[
                ("cmd", "heckman"),
                ("cmdline", &format!("heckman {}", rest.trim())),
                ("depvar", &dep_macro),
                ("predict", "heckma_p"),
                ("title", "Heckman selection model -- two-step estimates"),
                ("title2", "(regression model with sample selection)"),
                ("method", "two-step"),
                ("rhometh", rho_rule),
                ("vce", "conventional"),
                ("chi2type", "Wald"),
                ("properties", "b V"),
            ],
        );
        if let Some(ref o) = offset_out {
            macros.insert("offset1".to_string(), o.clone());
        }
        if let Some(ref o) = sel_spec.offset_var {
            macros.insert("offset2".to_string(), o.clone());
        }

        let res = EstimationResult {
            cmd: "heckman".to_string(),
            depvar: dep_macro,
            title: "Heckman selection model -- two-step estimates".to_string(),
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
        if let Some(ref mvar) = mills_var {
            let mut full_m = vec![None; session.dataset().n_obs()];
            for (ki, &orig_row) in sample.kept_rows().iter().enumerate() {
                full_m[orig_row] = Some(lambda_all[ki]);
            }
            add_generated_var(session, mvar, &full_m, "nonselection hazard")?;
        }
        return res.publish_owned_with_display(session, level, display);
    }

    // Independent-equations comparison log-likelihood (rho = 0): Probit LL + OLS normal LL on selected
    let b_ols_sel =
        weighted_ols(&x_sel_mat, &y_sel, &sel_w, n_sel, px).unwrap_or_else(|| vec![0.0; px]);
    let mut rss_ind = 0.0;
    let mut w_sel_sum = 0.0;
    for si in 0..n_sel {
        let mut pr = 0.0;
        for j in 0..px {
            pr += x_sel_mat[si * px + j] * b_ols_sel[j];
        }
        rss_ind += sel_w[si] * (y_sel[si] - pr).powi(2);
        w_sel_sum += sel_w[si];
    }
    let sig2_ind = (rss_ind / w_sel_sum.max(1.0)).max(1e-30);
    let ll_ols_sel = -0.5 * w_sel_sum * (1.0 + (2.0 * std::f64::consts::PI * sig2_ind).ln());
    let ll_indep = ll_probit + ll_ols_sel;

    // Standardize outcome `y` by `y_scale` and design matrices `X` (on selected rows) and `Z`
    // via `DesignScale` so Heckman ML optimization and numerical Hessians are scale-invariant
    // even for large-scale outcomes (`y ~ 1e6`) or covariates.
    let y_scale = sig2_ind.sqrt().clamp(1e-6, 1e12);
    let ln_y_scale = y_scale.ln();
    let x_has_const = include_constant
        && kept_x.last().is_some_and(|&c| {
            matches!(
                x_exp_sel.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        });
    let z_has_const = !sel_spec.noconstant
        && kept_z.last().is_some_and(|&c| {
            matches!(
                z_exp.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        });
    let (x_scale, x_sel_std) =
        crate::estimation::heavy_math::DesignScale::fit(&x_sel_mat, &sel_w, n_sel, px, x_has_const);
    let (z_scale, z_std) =
        crate::estimation::heavy_math::DesignScale::fit(&z_mat, &w, n, pz, z_has_const);
    let mut x_full_std = vec![0.0; n * px];
    for (si, &i) in sel_rows.iter().enumerate() {
        x_full_std[i * px..(i + 1) * px].copy_from_slice(&x_sel_std[si * px..(si + 1) * px]);
    }
    let y_scaled: Vec<f64> = y_vals.iter().map(|&v| v / y_scale).collect();
    let off_x_scaled: Vec<f64> = off_x_full.iter().map(|&v| v / y_scale).collect();

    let to_std_beta = |ds: &crate::estimation::heavy_math::DesignScale, b_raw: &[f64], s_y: f64| {
        let mut out = vec![0.0; ds.px];
        let mut cons_shift = 0.0;
        for j in 0..ds.px {
            let bj = b_raw[j] / s_y;
            if ds.has_const && j == ds.px - 1 {
                continue;
            }
            out[j] = bj * ds.scale[j];
            cons_shift += bj * ds.mean[j];
        }
        if ds.has_const && ds.px > 0 {
            out[ds.px - 1] = b_raw[ds.px - 1] / s_y + cons_shift;
        }
        out
    };

    // Full ML starting from two-step solution (in standardized coordinates).
    let mut b0 = Vec::with_capacity(px + pz + 2);
    b0.extend(to_std_beta(&x_scale, beta_2s, y_scale));
    b0.extend(to_std_beta(&z_scale, &gamma_hat, 1.0));
    b0.push(rho_2s.clamp(-0.85, 0.85).atanh());
    b0.push(sigma_2s.ln() - ln_y_scale);

    let prob = HeckmanMl {
        x: &x_full_std,
        z: &z_std,
        y: &y_scaled,
        sel: &selected,
        w: &w,
        off_x: &off_x_scaled,
        off_z: &off_z,
        n,
        px,
        pz,
        threads: session.processors(),
    };
    let mut fit = maximize_damped_spd(&prob, b0.clone(), max_iter, &cancel)?;
    // When the initial run fails to converge (e.g. starting in a non-concave saddle without an
    // exclusion restriction), probe the opposite-sign correlation basin from the well-scaled
    // independent-equations start and accept it only if it converges with higher LL.
    // Never switch away from an already-converged fit (matching Stata 19.5's two-step basin).
    if !explicit_iterate && !fit.converged {
        let mut b_opp = Vec::with_capacity(px + pz + 2);
        b_opp.extend(to_std_beta(&x_scale, &b_ols_sel, y_scale));
        b_opp.extend(to_std_beta(&z_scale, &gamma_hat, 1.0));
        let opp_sign = if rho_2s >= 0.0 { -1.0 } else { 1.0 };
        b_opp.push(opp_sign * 0.85_f64.atanh());
        b_opp.push(0.0); // ln(sigma_ols / y_scale) = 0
        if let Ok(cand) = maximize_damped_spd(&prob, b_opp, max_iter, &cancel) {
            let better = cand.derivs.ll.is_finite()
                && ((cand.converged && !fit.converged && cand.derivs.ll >= fit.derivs.ll - 1e-4)
                    || (cand.converged && cand.derivs.ll > fit.derivs.ll + 1e-2)
                    || (!fit.converged && cand.derivs.ll > fit.derivs.ll + 1e-2));
            if better {
                fit = cand;
            }
        }
    }
    fit.derivs.ll -= w_sel_sum * ln_y_scale;

    let p = px + pz + 2;
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &sample, &all_rows)?),
        _ => None,
    };
    let scores = if needs_scores(&vce) {
        prob.scores(&fit.b)
    } else {
        Vec::new()
    };
    let (v_std, rank_act) = compute_vce_generic(
        &fit.derivs.neg_h,
        &scores,
        &w,
        w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    // Unscale parameters and covariance back to original `(y, X, Z)` coordinates.
    let mut b_act_orig = Vec::with_capacity(p);
    for bj in x_scale.beta_to_orig(&fit.b[..px]) {
        b_act_orig.push(bj * y_scale);
    }
    b_act_orig.extend(z_scale.beta_to_orig(&fit.b[px..px + pz]));
    b_act_orig.push(fit.b[px + pz]);
    b_act_orig.push(fit.b[px + pz + 1] + ln_y_scale);

    let mut t_full = vec![0.0; p * p];
    for i in 0..p {
        t_full[i * p + i] = 1.0;
    }
    for j in 0..px {
        if x_scale.has_const && j == px - 1 {
            t_full[j * p + j] = y_scale;
            continue;
        }
        t_full[j * p + j] = y_scale / x_scale.scale[j];
        if x_scale.has_const {
            t_full[(px - 1) * p + j] = -y_scale * x_scale.mean[j] / x_scale.scale[j];
        }
    }
    for j in 0..pz {
        let idx = px + j;
        if z_scale.has_const && j == pz - 1 {
            continue;
        }
        t_full[idx * p + idx] = 1.0 / z_scale.scale[j];
        if z_scale.has_const {
            t_full[(px + pz - 1) * p + idx] = -z_scale.mean[j] / z_scale.scale[j];
        }
    }
    let tv = matmul(&t_full, &v_std, p, p, p);
    let mut v_act = vec![0.0; p * p];
    for r in 0..p {
        for c in r..p {
            let mut acc = 0.0;
            for k in 0..p {
                acc += tv[r * p + k] * t_full[c * p + k];
            }
            v_act[r * p + c] = acc;
            v_act[c * p + r] = acc;
        }
    }
    fit.b = b_act_orig;

    let athrho = fit.b[px + pz];
    let lnsig = fit.b[px + pz + 1];
    let rho = athrho.tanh();
    let sigma = lnsig.exp();
    let lambda = rho * sigma;
    let g_a = (1.0 - rho * rho) * sigma;
    let g_s = lambda;
    let i_a = px + pz;
    let i_s = px + pz + 1;
    let var_lam = g_a * g_a * v_act[i_a * p + i_a]
        + 2.0 * g_a * g_s * v_act[i_a * p + i_s]
        + g_s * g_s * v_act[i_s * p + i_s];
    let selambda = var_lam.max(0.0).sqrt();

    let kx = x_exp_sel.spec.n_cols();
    let kz = z_exp.spec.n_cols();
    let k_total = kx + kz + 2;
    let mut act_cols = kept_x.clone();
    act_cols.extend(kept_z.iter().map(|&c| kx + c));
    act_cols.push(kx + kz);
    act_cols.push(kx + kz + 1);
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let design = combine_designs(
        &depvar,
        &[&x_exp_sel.spec, &z_exp.spec],
        vec![
            aux_column_spec("/", "athrho"),
            aux_column_spec("/", "lnsigma"),
        ],
    );
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons_x: Vec<usize> = kept_x
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_m, p_val) = wald_model_test(
        &b_full,
        &v_full,
        k_total,
        &non_cons_x,
        p,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
    );

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_selected", n_sel_eff);
    put(&mut scalars, "N_nonselected", n_nonsel_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "rho", rho);
    put(&mut scalars, "sigma", sigma);
    put(&mut scalars, "lambda", lambda);
    put(&mut scalars, "selambda", selambda);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 4.0);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 2.0);
    put(&mut scalars, "k_aux", 2.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", 0.0);

    let dep_macro = match &sel_spec.depvar {
        Some(sd) => format!("{depvar} {sd}"),
        None => depvar.clone(),
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "heckman"),
            ("cmdline", &format!("heckman {}", rest.trim())),
            ("depvar", &dep_macro),
            ("predict", "heckma_p"),
            ("title", "Heckman selection model"),
            ("title2", "(regression model with sample selection)"),
            ("method", "ml"),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if matches!(vce, VceSpec::Oim | VceSpec::Opg) {
        let chi2_c = (2.0 * (fit.derivs.ll - ll_indep)).max(0.0);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", chi2_tail(1.0, chi2_c));
        macros.insert("chi2_ct".to_string(), "LR".to_string());
    } else {
        let chi2_c = (athrho * athrho) / v_act[i_a * p + i_a].max(1e-30);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", chi2_tail(1.0, chi2_c));
        macros.insert("chi2_ct".to_string(), "Wald".to_string());
    }
    if let Some(ref o) = offset_out {
        macros.insert("offset1".to_string(), o.clone());
    }
    if let Some(ref o) = sel_spec.offset_var {
        macros.insert("offset2".to_string(), o.clone());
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
        cmd: "heckman".to_string(),
        depvar: dep_macro,
        title: "Heckman selection model".to_string(),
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
    if let Some(ref mvar) = mills_var {
        let gamma_ml = &fit.b[px..px + pz];
        let mut full_m = vec![None; session.dataset().n_obs()];
        for (ki, &orig_row) in sample.kept_rows().iter().enumerate() {
            let mut zg = off_z[ki];
            for j in 0..pz {
                zg += z_mat[ki * pz + j] * gamma_ml[j];
            }
            full_m[orig_row] = Some(inv_mills(zg));
        }
        add_generated_var(session, mvar, &full_m, "nonselection hazard")?;
    }
    res.publish_owned_with_display(session, level, display)
}

// ---------------------------------------------------------------------------------------------
// 2. heckprobit — Probit model with sample selection
// ---------------------------------------------------------------------------------------------

/// Adds the terms of a row with weight `w` to the log likelihood of two probit equations with
/// correlated errors, to its gradient, and to the upper triangle of its negative Hessian.
///
/// The parameters are the coefficients of `rows[0]` and of `rows[1]`, then `athrho`. The row's
/// outcomes have the signs `q = 2y - 1`, the linear indexes `e`, and the probability `prob`.
fn add_bivariate_row(
    sums: &mut MlDerivs,
    rows: [&[f64]; 2],
    w: f64,
    q: [f64; 2],
    e: [f64; 2],
    rho: f64,
    prob: f64,
) {
    add_bivariate_terms(sums, rows, &bivariate_terms(w, q, e, rho, prob));
}

/// [`add_bivariate_row`] with the terms of the row.
fn add_bivariate_terms(sums: &mut MlDerivs, rows: [&[f64]; 2], t: &BivariateTerms) {
    let [row1, row2] = rows;
    let (p1, th) = (row1.len(), row1.len() + row2.len());
    let p = th + 1;
    let add = |cells: &mut [f64], f: f64, row: &[f64]| {
        let cells = cells.iter_mut().zip(row);
        cells.for_each(|(cell, x)| *cell += f * x);
    };
    sums.ll += t.ll;
    for (j, &x) in row1.iter().enumerate().filter(|(_, x)| **x != 0.0) {
        sums.grad[j] += t.g[0] * x;
        let cells = &mut sums.neg_h[j * p..(j + 1) * p];
        add(&mut cells[j..p1], t.h11 * x, &row1[j..]);
        add(&mut cells[p1..th], t.h12 * x, row2);
        cells[th] += t.h_th[0] * x;
    }
    for (j, &x) in row2.iter().enumerate().filter(|(_, x)| **x != 0.0) {
        let k = p1 + j;
        sums.grad[k] += t.g[1] * x;
        let cells = &mut sums.neg_h[k * p..(k + 1) * p];
        add(&mut cells[k..th], t.h22 * x, &row2[j..]);
        cells[th] += t.h_th[1] * x;
    }
    sums.grad[th] += t.g[2];
    sums.neg_h[th * p + th] += t.h_th[2];
}

/// [`add_bivariate_row`] for the columns and values of the regressors that are not zero, with `p1`
/// columns in the first equation. The products of `t` with the regressors are finite.
fn add_bivariate_nonzeros(
    sums: &mut MlDerivs,
    rows: [(&[u32], &[f64]); 2],
    p1: usize,
    t: &BivariateTerms,
) {
    let th = sums.grad.len() - 1;
    let add = |cells: &mut [f64], f: f64, (cols, vals): (&[u32], &[f64])| {
        for (&c, x) in cols.iter().zip(vals) {
            cells[c as usize] += f * x;
        }
    };
    let [(cols1, vals1), (cols2, vals2)] = rows;
    sums.ll += t.ll;
    for (k, (&j, x)) in cols1.iter().zip(vals1).enumerate() {
        sums.grad[j as usize] += t.g[0] * x;
        let cells = &mut sums.neg_h[j as usize * (th + 1)..][..=th];
        add(cells, t.h11 * x, (&cols1[k..], &vals1[k..]));
        add(&mut cells[p1..], t.h12 * x, rows[1]);
        cells[th] += t.h_th[0] * x;
    }
    for (k, (&j, x)) in cols2.iter().zip(vals2).enumerate() {
        let j = p1 + j as usize;
        sums.grad[j] += t.g[1] * x;
        let cells = &mut sums.neg_h[j * (th + 1)..][..=th];
        add(&mut cells[p1..], t.h22 * x, (&cols2[k..], &vals2[k..]));
        cells[th] += t.h_th[1] * x;
    }
    sums.grad[th] += t.g[2];
    sums.neg_h[th * (th + 1) + th] += t.h_th[2];
}

/// Stata's `binormal()` is 0 below this, which makes the log likelihood missing (black-box 19.5).
const LEAST_BINORMAL: f64 = 1e-15;

struct HeckprobitMl<'a> {
    x: &'a [f64],
    z: &'a [f64],
    y: &'a [bool],
    sel: &'a [bool],
    w: &'a [f64],
    off_x: &'a [f64],
    off_z: &'a [f64],
    n: usize,
    px: usize,
    pz: usize,
}

impl HeckprobitMl<'_> {
    fn obs_ll_and_grad_into(&self, i: usize, b: &[f64], g: &mut [f64]) -> f64 {
        g.fill(0.0);
        let athrho = b[self.px + self.pz];
        let rho = athrho.tanh();
        let omr2 = 1.0 - rho * rho;
        let zrow = &self.z[i * self.pz..(i + 1) * self.pz];
        let mut zg = self.off_z[i];
        for j in 0..self.pz {
            zg += zrow[j] * b[self.px + j];
        }
        if !self.sel[i] {
            let (li, lam) = ln_norm_cdf_and_inv_mills(-zg);
            for j in 0..self.pz {
                g[self.px + j] = -lam * zrow[j];
            }
            return li;
        }
        let xrow = &self.x[i * self.px..(i + 1) * self.px];
        let mut xb = self.off_x[i];
        for j in 0..self.px {
            xb += xrow[j] * b[j];
        }
        let q = if self.y[i] { 1.0 } else { -1.0 };
        let a = q * xb;
        let r_eff = q * rho;
        let prob = bvn_cdf(a, zg, r_eff);
        if prob.is_nan() || prob < LEAST_BINORMAL {
            return f64::NEG_INFINITY;
        }
        let (da, db, dr) = bvn_cdf_derivs(a, zg, r_eff);
        let inv_prob = 1.0 / prob;
        let d_xb = q * da * inv_prob;
        let d_zg = db * inv_prob;
        let d_athrho = q * omr2 * dr * inv_prob;
        for j in 0..self.px {
            g[j] = d_xb * xrow[j];
        }
        for j in 0..self.pz {
            g[self.px + j] = d_zg * zrow[j];
        }
        g[self.px + self.pz] = d_athrho;
        prob.ln()
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let p = self.px + self.pz + 1;
        let mut sc = vec![0.0; self.n * p];
        for i in 0..self.n {
            let _ = self.obs_ll_and_grad_into(i, b, &mut sc[i * p..(i + 1) * p]);
        }
        sc
    }
}

impl MlProblem for HeckprobitMl<'_> {
    fn dim(&self) -> usize {
        self.px + self.pz + 1
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let athrho = b[self.px + self.pz];
        if !athrho.is_finite() {
            return f64::NEG_INFINITY;
        }
        let rho = athrho.tanh();
        let cdf = [BvnAtRho::new(rho), BvnAtRho::new(-rho)];
        let mut ll = 0.0;
        for i in 0..self.n {
            let zrow = &self.z[i * self.pz..(i + 1) * self.pz];
            let mut zg = self.off_z[i];
            for j in 0..self.pz {
                zg += zrow[j] * b[self.px + j];
            }
            let li = if !self.sel[i] {
                ln_norm_cdf(-zg)
            } else {
                let xrow = &self.x[i * self.px..(i + 1) * self.px];
                let mut xb = self.off_x[i];
                for j in 0..self.px {
                    xb += xrow[j] * b[j];
                }
                let q = if self.y[i] { 1.0 } else { -1.0 };
                let p = cdf[usize::from(!self.y[i])].cdf(q * xb, zg);
                if p.is_nan() || p < LEAST_BINORMAL {
                    return f64::NEG_INFINITY;
                }
                p.ln()
            };
            if !li.is_finite() {
                return f64::NEG_INFINITY;
            }
            ll += self.w[i] * li;
        }
        ll
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let px = self.px;
        let pz = self.pz;
        let p = px + pz + 1;
        let th_idx = px + pz;
        let athrho = b[th_idx];
        if !athrho.is_finite() {
            return MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; p],
                neg_h: vec![0.0; p * p],
            };
        }
        let rho = athrho.tanh();
        let cdf = [BvnAtRho::new(rho), BvnAtRho::new(-rho)];
        let mut sums = MlDerivs {
            ll: 0.0,
            grad: vec![0.0; p],
            neg_h: vec![0.0; p * p],
        };

        for i in 0..self.n {
            let wi = self.w[i];
            let zrow = &self.z[i * pz..(i + 1) * pz];
            let mut zg = self.off_z[i];
            for j in 0..pz {
                zg += zrow[j] * b[px + j];
            }
            if !self.sel[i] {
                let (li, lam, dlam) = ln_norm_cdf_inv_mills_and_deriv(-zg);
                if !li.is_finite() {
                    return MlDerivs {
                        ll: f64::NEG_INFINITY,
                        grad: vec![0.0; p],
                        neg_h: vec![0.0; p * p],
                    };
                }
                sums.ll += wi * li;
                let gz = -wi * lam;
                let nh_zz = -wi * dlam;
                for a in 0..pz {
                    let za = zrow[a];
                    if za == 0.0 {
                        continue;
                    }
                    sums.grad[px + a] += gz * za;
                    let fza = nh_zz * za;
                    let cells = &mut sums.neg_h[(px + a) * p..][px + a..px + pz];
                    for (cell, z) in cells.iter_mut().zip(&zrow[a..]) {
                        *cell += fza * z;
                    }
                }
                continue;
            }

            let xrow = &self.x[i * px..(i + 1) * px];
            let mut xb = self.off_x[i];
            for j in 0..px {
                xb += xrow[j] * b[j];
            }
            let q = if self.y[i] { 1.0 } else { -1.0 };
            let prob = cdf[usize::from(!self.y[i])].cdf(q * xb, zg);
            if prob.is_nan() || prob < LEAST_BINORMAL {
                return MlDerivs {
                    ll: f64::NEG_INFINITY,
                    grad: vec![0.0; p],
                    neg_h: vec![0.0; p * p],
                };
            }
            add_bivariate_row(&mut sums, [xrow, zrow], wi, [q, 1.0], [xb, zg], rho, prob);
        }

        mirror_upper(&mut sums.neg_h, p);
        sums
    }
}

/// Execute `heckprobit depvar [indepvars] [if] [in] [weight], select(...) [options]`.
pub fn exec_heckprobit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_heckprobit_inner(session, rest)
    })
}

fn exec_heckprobit_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut select_raw: Option<String> = None;
    let mut include_constant = true;
    let mut offset_out: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "select", 3) {
            select_raw = Some(arg.unwrap_or_default());
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset_out = Some(resolve_single_var(session, v));
        } else if lower == "vce" {
            vce_builder.set_vce(parse_twostep_capable_vce(arg.as_deref().unwrap_or(""))?)?;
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
        } else if is_ignorable_ml_option(&lower)
            || lower == "first"
            || lower == "collinear"
            || lower == "from"
        {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    let tolerances = MlTolerances::from_command(rest)?;
    if try_replay_multi(session, "heckprobit", main_raw, level, display)? {
        return Ok(());
    }

    let sel_str =
        select_raw.ok_or_else(|| SessionError::runtime(198, "option select() required"))?;
    let sel_spec = parse_select_clause(session, &sel_str)?;
    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    if weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Analytic)
    {
        return Err(SessionError::runtime(101, "aweight not allowed"));
    }
    let weight_kind = weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, rhs_raw) = split_outcome(varlist);
    let depvar = resolve_single_var(session, dep_raw);
    let rhs_exp_str = expand_plain_wildcards(session.dataset(), rhs_raw)?;
    let parsed_x = parse_factor_varlist(&rhs_exp_str)?;
    let sel_rhs_exp_str = expand_plain_wildcards(session.dataset(), &sel_spec.rhs_raw)?;
    let parsed_z = parse_factor_varlist(&sel_rhs_exp_str)?;

    let mut ts_terms = vec![depvar.clone()];
    if let Some(ref sd) = sel_spec.depvar {
        ts_terms.push(sd.clone());
    }
    ts_terms.extend(parsed_x.referenced_variables());
    ts_terms.extend(parsed_z.referenced_variables());
    materialize_ts_columns(session, &ts_terms)?;

    let mut extra_any = Vec::new();
    if let VceSpec::Cluster(ref c) = vce {
        extra_any.push(c.clone());
    }

    let before = session.rng_state();
    let (sample, selected, y_vals, w) = build_selection_sample(
        session,
        if_expr,
        in_range,
        weight.clone(),
        &depvar,
        sel_spec.depvar.as_deref(),
        &parsed_x.referenced_variables(),
        &parsed_z.referenced_variables(),
        offset_out.as_deref(),
        sel_spec.offset_var.as_deref(),
        &extra_any,
    )?;
    crate::estimation::sample::refuse_random_sample(session, &before, "heckprobit")?;

    let w_kind = weight.as_ref().map(|w| w.kind);

    let n = sample.n_kept();
    let sel_rows: Vec<usize> = (0..n).filter(|&i| selected[i]).collect();
    if sel_rows.is_empty() || sel_rows.len() == n {
        return Err(SessionError::runtime(
            2000,
            "insufficient selected or nonselected observations",
        ));
    }
    let all_rows: Vec<usize> = (0..n).collect();
    let sel_eq_name = sel_spec
        .depvar
        .clone()
        .unwrap_or_else(|| "select".to_string());

    let sel_orig_rows: Vec<usize> = sel_rows.iter().map(|&i| sample.kept_rows()[i]).collect();
    let sel_sample = SampleIndexMap::from_kept_rows(sample.original_n_obs(), sel_orig_rows);
    let mut x_exp_sel = expand_design_matrix(
        session.dataset(),
        &sel_sample,
        &parsed_x,
        &depvar,
        include_constant,
    )?;
    let mut z_exp = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_z,
        &sel_eq_name,
        !sel_spec.noconstant,
    )?;

    let sel_w: Vec<f64> = sel_rows.iter().map(|&i| w[i]).collect();
    let sel_idx_local: Vec<usize> = (0..sel_rows.len()).collect();
    let kept_x = screen_collinear(&mut x_exp_sel, &sel_idx_local, &sel_w, false);
    let kept_z = screen_collinear(&mut z_exp, &all_rows, &w, false);
    let px = kept_x.len();
    let pz = kept_z.len();
    let x_sel_mat = gather_x(&x_exp_sel, &sel_idx_local, &kept_x);
    let z_mat = gather_x(&z_exp, &all_rows, &kept_z);

    let mut x_full = vec![0.0; n * px];
    for (si, &i) in sel_rows.iter().enumerate() {
        x_full[i * px..(i + 1) * px].copy_from_slice(&x_sel_mat[si * px..(si + 1) * px]);
    }
    let off_z = match &sel_spec.offset_var {
        Some(v) => kept_values(session, v, &sample)?,
        None => vec![0.0; n],
    };
    let off_x_sel = match &offset_out {
        Some(v) => kept_values(session, v, &sel_sample)?,
        None => vec![0.0; sel_rows.len()],
    };
    let mut off_x_full = vec![0.0; n];
    for (si, &i) in sel_rows.iter().enumerate() {
        off_x_full[i] = off_x_sel[si];
    }

    let y_bool: Vec<bool> = y_vals.iter().map(|&v| v != 0.0).collect();
    let y_sel_bool: Vec<bool> = sel_rows.iter().map(|&i| y_bool[i]).collect();
    let cancel = session.cancel_token().clone();

    // Black-box Stata 19.5 (`trace`): `probit` for the selection, then for the outcome with the
    // inverse of Mills' ratio as one more regressor, whose coefficient is the first correlation.
    let columns = |exp: &ExpandedDesignMatrix, kept: &[usize]| -> Vec<Vec<f64>> {
        kept.iter().map(|&c| exp.full_columns[c].clone()).collect()
    };
    let probit = |columns: &[Vec<f64>], constant, w: &[f64], off: &[f64], y: &[bool]| {
        let columns: Vec<&[f64]> = columns.iter().map(|c| &c[..]).collect();
        let tolerances = &MlTolerances::DEFAULT;
        probit_as_is(&columns, constant, [w, off], y, tolerances, &cancel)
    };
    let mut x_columns = columns(&x_exp_sel, &kept_x);
    let (beta, ll_out) = probit(
        &x_columns,
        include_constant,
        &sel_w,
        &off_x_sel,
        &y_sel_bool,
    )?;
    let z_columns = columns(&z_exp, &kept_z);
    let (gamma, ll_sel) = probit(&z_columns, !sel_spec.noconstant, &w, &off_z, &selected)?;
    let ll_c = ll_out + ll_sel;

    let mills = |&i: &usize| {
        let row = &z_mat[i * pz..(i + 1) * pz];
        inv_mills(row.iter().zip(&gamma).fold(off_z[i], |s, (z, g)| s + z * g))
    };
    let at = px - usize::from(include_constant);
    x_columns.insert(at, sel_rows.iter().map(mills).collect());
    let with_mills = probit(
        &x_columns,
        include_constant,
        &sel_w,
        &off_x_sel,
        &y_sel_bool,
    );
    let prob = HeckprobitMl {
        x: &x_full,
        z: &z_mat,
        y: &y_bool,
        sel: &selected,
        w: &w,
        off_x: &off_x_full,
        off_z: &off_z,
        n,
        px,
        pz,
    };
    let start = with_mills.ok().map(|(mut b, _)| {
        let rho = b.remove(at).clamp(-0.85, 0.85);
        b.extend_from_slice(&gamma);
        b.push(rho.atanh());
        b
    });
    // Without a likelihood there, Stata starts from zeros.
    let b0 = start
        .filter(|b| prob.loglik(b).is_finite())
        .unwrap_or_else(|| vec![0.0; px + pz + 1]);
    let fit = maximize_along_ml(&prob, b0, max_iter, &tolerances, false, &cancel)?;
    let without_correlation = || [&beta[..], &gamma, &[0.0]].concat();
    let call = MlCall {
        max_iter,
        tolerances: &tolerances,
        cancel: &cancel,
        reach: None,
    };
    let far = fit.b[px + pz].abs() > 3.0;
    let fit = or_from_elsewhere(&prob, fit, ll_c, far, without_correlation, &call)?;
    let failed = !fit.converged && !explicit_iterate;

    let p = px + pz + 1;
    let is_fw = w_kind == Some(WeightKind::Frequency);
    let n_eff = effective_n(&w, &all_rows, w_kind);
    let n_sel_eff: f64 = if is_fw {
        sel_rows.iter().map(|&i| w[i]).sum()
    } else {
        sel_rows.len() as f64
    };
    let n_nonsel_eff = n_eff - n_sel_eff;
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &sample, &all_rows)?),
        _ => None,
    };
    let scores = if needs_scores(&vce) {
        prob.scores(&fit.b)
    } else {
        Vec::new()
    };
    let (v_act, rank_act) = compute_vce_generic(
        &fit.derivs.neg_h,
        &scores,
        &w,
        w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    let athrho = fit.b[px + pz];
    let rho = athrho.tanh();

    let kx = x_exp_sel.spec.n_cols();
    let kz = z_exp.spec.n_cols();
    let k_total = kx + kz + 1;
    let mut act_cols = kept_x.clone();
    act_cols.extend(kept_z.iter().map(|&c| kx + c));
    act_cols.push(kx + kz);
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let design = combine_designs(
        &depvar,
        &[&x_exp_sel.spec, &z_exp.spec],
        vec![aux_column_spec("/", "athrho")],
    );
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons_x: Vec<usize> = kept_x
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_m, p_val) = wald_model_test(
        &b_full,
        &v_full,
        k_total,
        &non_cons_x,
        p,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
    );

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_selected", n_sel_eff);
    put(&mut scalars, "N_nonselected", n_nonsel_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "rho", rho);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 3.0);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 2.0);
    put(&mut scalars, "k_aux", 1.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", if failed { 430.0 } else { 0.0 });

    let dep_macro = match &sel_spec.depvar {
        Some(sd) => format!("{depvar} {sd}"),
        None => depvar.clone(),
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "heckprobit"),
            ("cmdline", &format!("heckprobit {}", rest.trim())),
            ("depvar", &dep_macro),
            ("predict", "heckprobit_p"),
            ("title", "Probit model with sample selection"),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if matches!(vce, VceSpec::Oim | VceSpec::Opg) {
        // Stata drops the sign where `iterate()` stops below the comparison model.
        let chi2_c = (2.0 * (fit.derivs.ll - ll_c)).abs();
        put(&mut scalars, "ll_c", ll_c);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", chi2_tail(1.0, chi2_c));
        macros.insert("chi2_ct".to_string(), "LR".to_string());
    } else {
        let i_a = px + pz;
        let chi2_c = (athrho * athrho) / v_act[i_a * p + i_a].max(1e-30);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", chi2_tail(1.0, chi2_c));
        macros.insert("chi2_ct".to_string(), "Wald".to_string());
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
    if let Some(ref o) = offset_out {
        macros.insert("offset1".to_string(), o.clone());
    }
    if let Some(ref o) = sel_spec.offset_var {
        macros.insert("offset2".to_string(), o.clone());
    }
    put_weight_macros(&mut macros, weight.as_ref());

    let res = EstimationResult {
        cmd: "heckprobit".to_string(),
        depvar: dep_macro,
        title: "Probit model with sample selection".to_string(),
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
        prediction_link: PredictionLink::Probit,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)?;
    not_converged(failed)
}

// ---------------------------------------------------------------------------------------------
// 3. etregress — Linear regression with endogenous treatment effects (ML & twostep)
// ---------------------------------------------------------------------------------------------

struct EtregressMl<'a> {
    /// `n x px_all` outcome design including the treatment indicator column.
    x: DesignRows<'a>,
    z: DesignRows<'a>,
    y: &'a [f64],
    t: &'a [bool],
    w: &'a [f64],
    off_x: &'a [f64],
    off_z: &'a [f64],
    n: usize,
    px: usize,
    pz: usize,
    poutcomes: bool,
}

impl EtregressMl<'_> {
    fn n_aux(&self) -> usize {
        if self.poutcomes { 4 } else { 2 }
    }

    /// The linear indexes of the outcome and of the treatment.
    fn indexes<'s>(&'s self, b: &'s [f64]) -> [Index<'s>; 2] {
        let (x, z) = b.split_at(self.px);
        [self.x.index(x), self.z.index(&z[..self.pz])]
    }

    /// Evaluate per-observation `(ll, grad)` using cancellation-free hyperbolic exponentials
    /// `ep = 0.5 * exp(athrho)` and `em = 0.5 * exp(-athrho)`:
    /// `arg = q * (zg * cosh(a) + u * sinh(a)) = q * ((zg + u) * ep + (zg - u) * em)`.
    /// This preserves full 53-bit precision even near boundary correlations (`|athrho| ~ 17..35`)
    /// where naive `1 - tanh(a)^2` suffers catastrophic cancellation.
    fn obs_ll_and_grad(&self, i: usize, b: &[f64], indexes: &[Index<'_>; 2]) -> (f64, Vec<f64>) {
        let p = self.px + self.pz + self.n_aux();
        let mut g = vec![0.0; p];
        let aux_off = if self.poutcomes && self.t[i] { 2 } else { 0 };
        let athrho = b[self.px + self.pz + aux_off];
        let lnsig = b[self.px + self.pz + aux_off + 1];
        if !(athrho.is_finite() && athrho.abs() <= 20.0 && lnsig.is_finite() && lnsig.abs() < 30.0)
        {
            return (f64::NEG_INFINITY, g);
        }
        let ep = 0.5 * athrho.exp();
        let em = 0.5 * (-athrho).exp();
        let ch = ep + em;
        let sh = ep - em;
        let sigma = lnsig.exp();

        let (xrow, zrow) = (self.x.row(i), self.z.row(i));
        let xb = indexes[0].at(i, self.off_x[i]);
        let zg = indexes[1].at(i, self.off_z[i]);
        let u = (self.y[i] - xb) / sigma;
        let q = if self.t[i] { 1.0 } else { -1.0 };
        let arg = q * ((zg + u) * ep + (zg - u) * em);
        let li = -LN_SQRT_2PI - lnsig - 0.5 * u * u + ln_norm_cdf(arg);
        let lam = inv_mills(arg);

        let d_arg_xb = -q * sh / sigma;
        let d_arg_zg = q * ch;
        let d_arg_a = q * ((zg + u) * ep - (zg - u) * em);
        let d_arg_s = -q * u * sh;

        let d_xb = u / sigma + lam * d_arg_xb;
        let d_zg = lam * d_arg_zg;
        let d_athrho = lam * d_arg_a;
        let d_lnsig = -1.0 + u * u + lam * d_arg_s;

        for j in 0..self.px {
            g[j] = d_xb * xrow[j];
        }
        for j in 0..self.pz {
            g[self.px + j] = d_zg * zrow[j];
        }
        g[self.px + self.pz + aux_off] = d_athrho;
        g[self.px + self.pz + aux_off + 1] = d_lnsig;
        (li, g)
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let p = self.px + self.pz + self.n_aux();
        let mut sc = vec![0.0; self.n * p];
        let indexes = self.indexes(b);
        for i in 0..self.n {
            let (_, gi) = self.obs_ll_and_grad(i, b, &indexes);
            sc[i * p..(i + 1) * p].copy_from_slice(&gi);
        }
        sc
    }
}

impl MlProblem for EtregressMl<'_> {
    fn dim(&self) -> usize {
        self.px + self.pz + self.n_aux()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let n_pairs = if self.poutcomes { 2 } else { 1 };
        let mut params = [(0.0, 0.0, 0.0, 0.0); 2];
        for k in 0..n_pairs {
            let athrho = b[self.px + self.pz + 2 * k];
            let lnsig = b[self.px + self.pz + 2 * k + 1];
            if !athrho.is_finite()
                || athrho.abs() > 20.0
                || !lnsig.is_finite()
                || lnsig.abs() > 25.0
            {
                return f64::NEG_INFINITY;
            }
            params[k] = (
                0.5 * athrho.exp(),
                0.5 * (-athrho).exp(),
                lnsig,
                lnsig.exp(),
            );
        }
        let mut ll = 0.0;
        let indexes = self.indexes(b);
        for i in 0..self.n {
            let (ep, em, lnsig, sigma) = if self.poutcomes && self.t[i] {
                params[1]
            } else {
                params[0]
            };
            let xb = indexes[0].at(i, self.off_x[i]);
            let zg = indexes[1].at(i, self.off_z[i]);
            let u = (self.y[i] - xb) / sigma;
            let q = if self.t[i] { 1.0 } else { -1.0 };
            let arg = q * ((zg + u) * ep + (zg - u) * em);
            let li = -LN_SQRT_2PI - lnsig - 0.5 * u * u + ln_norm_cdf(arg);
            if !li.is_finite() {
                return f64::NEG_INFINITY;
            }
            ll += self.w[i] * li;
        }
        ll
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        let n_pairs = if self.poutcomes { 2 } else { 1 };
        let mut params = [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0); 2];
        for k in 0..n_pairs {
            let athrho = b[self.px + self.pz + 2 * k];
            let lnsig = b[self.px + self.pz + 2 * k + 1];
            if !athrho.is_finite()
                || athrho.abs() > 20.0
                || !lnsig.is_finite()
                || lnsig.abs() > 25.0
            {
                return MlDerivs {
                    ll: f64::NEG_INFINITY,
                    grad: vec![0.0; p],
                    neg_h: vec![0.0; p * p],
                };
            }
            let ep = 0.5 * athrho.exp();
            let em = 0.5 * (-athrho).exp();
            params[k] = (ep, em, ep + em, ep - em, lnsig, lnsig.exp());
        }
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let indexes = self.indexes(b);
        // A few columns take less time row by row.
        let few = match (self.x.all_entries(), self.z.all_entries()) {
            (Some(x), Some(z)) if self.px + self.pz < FEW_COLS => Some((x, z)),
            _ => None,
        };
        let mut by_xx = self.x.products(&self.x, Cells::Upper);
        let mut by_xz = self.x.products(&self.z, Cells::All);
        let mut by_zz = self.z.products(&self.z, Cells::Upper);

        for i in 0..self.n {
            let aux_off = if self.poutcomes && self.t[i] { 2 } else { 0 };
            let (ep, em, ch, sh, lnsig, sigma) = if self.poutcomes && self.t[i] {
                params[1]
            } else {
                params[0]
            };
            let inv_sig = 1.0 / sigma;
            let xb = indexes[0].at(i, self.off_x[i]);
            let zg = indexes[1].at(i, self.off_z[i]);
            let u = (self.y[i] - xb) * inv_sig;
            let q = if self.t[i] { 1.0 } else { -1.0 };
            let arg = q * ((zg + u) * ep + (zg - u) * em);
            let li = -LN_SQRT_2PI - lnsig - 0.5 * u * u + ln_norm_cdf(arg);
            if !li.is_finite() {
                return MlDerivs {
                    ll: f64::NEG_INFINITY,
                    grad: vec![0.0; p],
                    neg_h: vec![0.0; p * p],
                };
            }
            let wi = self.w[i];
            ll += wi * li;

            let lam = inv_mills(arg);
            let lam_p = inv_mills_deriv(arg);

            let da_xb = -q * sh * inv_sig;
            let da_zg = q * ch;
            let da_a = q * ((zg + u) * ep - (zg - u) * em);
            let da_s = -q * u * sh;

            let g_xb = u * inv_sig + lam * da_xb;
            let g_zg = lam * da_zg;
            let g_a = lam * da_a;
            let g_s = -1.0 + u * u + lam * da_s;

            let idx_a = self.px + self.pz + aux_off;
            let idx_s = idx_a + 1;
            grad[idx_a] += wi * g_a;
            grad[idx_s] += wi * g_s;

            // Analytic negative Hessian blocks (`-d^2 li / d(theta_r) d(theta_c)`)
            let nh_xb_xb = wi * (inv_sig * inv_sig - lam_p * da_xb * da_xb);
            let nh_xb_zg = wi * (-lam_p * da_xb * da_zg);
            let nh_xb_a = wi * (-(lam_p * da_xb * da_a + lam * (-q * ch * inv_sig)));
            let nh_xb_s =
                wi * (2.0 * u * inv_sig - (lam_p * da_xb * da_s + lam * (q * sh * inv_sig)));
            let nh_zg_zg = wi * (-lam_p * da_zg * da_zg);
            let nh_zg_a = wi * (-(lam_p * da_zg * da_a + lam * (q * sh)));
            let nh_zg_s = wi * (-lam_p * da_zg * da_s);
            let nh_a_a = wi * (-(lam_p * da_a * da_a + lam * arg));
            let nh_a_s = wi * (-(lam_p * da_a * da_s + lam * (-q * u * ch)));
            let nh_s_s = wi * (2.0 * u * u - (lam_p * da_s * da_s + lam * (q * u * sh)));

            if let Some((x, z)) = few {
                let x = &x[i * self.px..(i + 1) * self.px];
                let z = &z[i * self.pz..(i + 1) * self.pz];
                for (r, xr) in x.iter().enumerate() {
                    grad[r] += wi * g_xb * xr;
                    for c in r..self.px {
                        neg_h[r * p + c] += nh_xb_xb * xr * x[c];
                    }
                    for (c, zc) in z.iter().enumerate() {
                        neg_h[r * p + (self.px + c)] += nh_xb_zg * xr * zc;
                    }
                    neg_h[r * p + idx_a] += nh_xb_a * xr;
                    neg_h[r * p + idx_s] += nh_xb_s * xr;
                }
                for (r, zr) in z.iter().enumerate() {
                    let rr = self.px + r;
                    grad[rr] += wi * g_zg * zr;
                    for c in r..self.pz {
                        neg_h[rr * p + (self.px + c)] += nh_zg_zg * zr * z[c];
                    }
                    neg_h[rr * p + idx_a] += nh_zg_a * zr;
                    neg_h[rr * p + idx_s] += nh_zg_s * zr;
                }
            } else {
                let (grad_x, grad_z) = grad.split_at_mut(self.px);
                self.x.add_row(i, wi * g_xb, 1.0, grad_x);
                self.z.add_row(i, wi * g_zg, 1.0, grad_z);
                by_xx.add(i, nh_xb_xb);
                by_xz.add(i, nh_xb_zg);
                by_zz.add(i, nh_zg_zg);
                let rows_z = self.px * p;
                for (at, of_x, of_z) in [(idx_a, nh_xb_a, nh_zg_a), (idx_s, nh_xb_s, nh_zg_s)] {
                    self.x.add_column(i, of_x, &mut neg_h[at..], p);
                    self.z.add_column(i, of_z, &mut neg_h[rows_z + at..], p);
                }
            }
            neg_h[idx_a * p + idx_a] += nh_a_a;
            neg_h[idx_a * p + idx_s] += nh_a_s;
            neg_h[idx_s * p + idx_s] += nh_s_s;
        }
        by_xx.finish(&mut neg_h, p);
        by_xz.finish(&mut neg_h[self.px..], p);
        by_zz.finish(&mut neg_h[self.px * (p + 1)..], p);
        // Mirror upper triangle to lower triangle
        for r in 0..p {
            for c in (r + 1)..p {
                neg_h[c * p + r] = neg_h[r * p + c];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Execute `etregress depvar [indepvars] [if] [in] [weight], treat(depvar_t = indepvars_t) [twostep options]`.
pub fn exec_etregress(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_etregress_inner(session, rest))
}

fn exec_etregress_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut treat_raw: Option<String> = None;
    let mut twostep = false;
    let mut poutcomes = false;
    let mut include_constant = true;
    let mut hazard_var: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut saw_technique = false;
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "treat", 2) {
            treat_raw = Some(arg.unwrap_or_default());
        } else if abbrev(&lower, "twostep", 3) && arg.is_none() {
            twostep = true;
        } else if abbrev(&lower, "poutcomes", 3) && arg.is_none() {
            poutcomes = true;
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "hazard", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("hazard() requires a new variable name"))?;
            if !is_valid_stata_varname(v) {
                return Err(SessionError::runtime(198, format!("{v} invalid name")));
            }
            if session.dataset().variable(v).is_some() {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {v} already defined"),
                ));
            }
            hazard_var = Some(v.to_string());
        } else if lower == "vce" {
            vce_builder.set_vce(parse_twostep_capable_vce(arg.as_deref().unwrap_or(""))?)?;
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
            saw_technique = arg.is_some_and(|list| !list.trim().is_empty());
        } else if is_ignorable_ml_option(&lower)
            || lower == "first"
            || lower == "collinear"
            || lower == "from"
        {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    MlTolerances::from_command(rest)?;
    if try_replay_multi(session, "etregress", main_raw, level, display)? {
        return Ok(());
    }
    if twostep && saw_technique {
        return Err(SessionError::runtime(
            198,
            "option technique() not allowed with twostep",
        ));
    }
    if twostep && poutcomes {
        return Err(SessionError::runtime(
            198,
            "options twostep and poutcomes may not be combined",
        ));
    }

    let treat_str =
        treat_raw.ok_or_else(|| SessionError::runtime(198, "option treat() required"))?;
    let treat_spec = parse_select_clause(session, &treat_str)?;
    if treat_spec.offset_var.is_some() {
        return Err(SessionError::runtime(198, "option offset() not allowed"));
    }
    let treat_var = treat_spec
        .depvar
        .ok_or_else(|| SessionError::runtime(198, "treat() requires depvar_t = varlist_t"))?;

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if twostep {
        if let Some(ref v) = vce_opt
            && !matches!(v, VceSpec::Unadjusted)
        {
            return Err(SessionError::runtime(
                198,
                format!("vce({}) not allowed with twostep", v.stata_name()),
            ));
        }
    } else if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    if twostep && let Some(ref wt) = weight {
        let rc = if wt.kind == WeightKind::Probability {
            198
        } else {
            101
        };
        return Err(SessionError::runtime(
            rc,
            "weights not allowed with twostep",
        ));
    }
    let vce = if twostep {
        VceSpec::Unadjusted
    } else {
        let weight_kind = weight.as_ref().map(|w| w.kind);
        resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?
    };
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, rhs_raw) = split_outcome(varlist);
    let depvar = resolve_single_var(session, dep_raw);
    let rhs_exp_str = expand_plain_wildcards(session.dataset(), rhs_raw)?;
    let parsed_x = parse_factor_varlist(&rhs_exp_str)?;
    let tr_rhs_exp_str = expand_plain_wildcards(session.dataset(), &treat_spec.rhs_raw)?;
    let parsed_z = parse_factor_varlist(&tr_rhs_exp_str)?;

    let mut ts_terms = vec![depvar.clone(), treat_var.clone()];
    ts_terms.extend(parsed_x.referenced_variables());
    ts_terms.extend(parsed_z.referenced_variables());
    materialize_ts_columns(session, &ts_terms)?;

    let mut req_num = vec![depvar.clone(), treat_var.clone()];
    req_num.extend(parsed_x.referenced_variables());
    req_num.extend(parsed_z.referenced_variables());
    if let Some(ref so) = treat_spec.offset_var {
        req_num.push(so.clone());
    }
    let mut req_any = Vec::new();
    if let VceSpec::Cluster(ref c) = vce {
        req_any.push(c.clone());
    }

    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: req_num,
            required_any_type_vars: req_any,
            weight: weight.clone(),
        },
    )?;
    let n = sample.n_kept();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let w_kind = weight.as_ref().map(|w| w.kind);
    let mut w = sample
        .weights()
        .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    // Stata `etregress [aw=w]` normalizes analytic weights to sum to N, matching `[iw=w/mean(w)]`
    // for b, ll, and all VCEs (and using variance-weighted OLS ll for the LR independence test).
    if w_kind == Some(WeightKind::Analytic) {
        let wsum: f64 = w.iter().sum();
        if wsum > 0.0 {
            let scale = (n as f64) / wsum;
            for wi in &mut w {
                *wi *= scale;
            }
        }
    }

    let y = extract_numeric_vec(session.dataset(), &depvar, sample.kept_rows())?;
    let t_raw = extract_numeric_vec(session.dataset(), &treat_var, sample.kept_rows())?;
    if t_raw.iter().any(|&v| v != 0.0 && v != 1.0) {
        return Err(SessionError::runtime(
            450,
            format!("{treat_var} is not a 0/1 variable"),
        ));
    }
    let t_bool: Vec<bool> = t_raw.iter().map(|&v| v != 0.0).collect();
    if t_bool.iter().all(|&b| b) || t_bool.iter().all(|&b| !b) {
        return Err(SessionError::runtime(
            450,
            "treatment variable has no variation",
        ));
    }

    let mut x_exp = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_x,
        &depvar,
        include_constant,
    )?;
    let all_rows: Vec<usize> = (0..n).collect();
    let t_col_vals: Vec<f64> = t_bool.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();

    // Black-box Stata 19.5: collapse duplicate explicit standalone `<lvl>.<treat>` columns
    // (e.g. `0.sel 0.sel`) and normalize paired standalone `0.<treat>` + `1.<treat>` (in either
    // order, under both ML and twostep, with or without `noconstant`) to canonical `0b.<treat> 1.<treat>`.
    {
        let mut idx = 0usize;
        while idx < x_exp.spec.columns.len() {
            let is_dup_treat_lvl = x_exp.spec.columns[idx].is_duplicate
                && matches!(
                    x_exp.spec.columns[idx].components.as_slice(),
                    [FittedComponent::FactorLevel { var, .. }] if var == &treat_var
                );
            if is_dup_treat_lvl {
                x_exp.spec.columns.remove(idx);
                x_exp.full_columns.remove(idx);
            } else {
                idx += 1;
            }
        }
        let pos0 = x_exp.spec.columns.iter().position(|col| {
            !col.is_base
                && !col.is_omitted
                && matches!(
                    col.components.as_slice(),
                    [FittedComponent::FactorLevel {
                        var,
                        level: 0,
                        tag: crate::estimation::factor::LevelTag::Normal,
                    }] if var == &treat_var
                )
        });
        let pos1 = x_exp.spec.columns.iter().position(|col| {
            !col.is_base
                && !col.is_omitted
                && matches!(
                    col.components.as_slice(),
                    [FittedComponent::FactorLevel {
                        var,
                        level: 1,
                        tag: crate::estimation::factor::LevelTag::Normal,
                    }] if var == &treat_var
                )
        });
        if let (Some(p0), Some(p1)) = (pos0, pos1) {
            let first = p0.min(p1);
            let second = p0.max(p1);
            let mut c0 = x_exp.spec.columns[p0].clone();
            c0.is_base = true;
            c0.is_omitted = true;
            c0.components = vec![FittedComponent::FactorLevel {
                var: treat_var.clone(),
                level: 0,
                tag: crate::estimation::factor::LevelTag::Base,
            }];
            c0.stripe.1 = format!("0b.{treat_var}");
            let c1 = single_level_column_spec(&depvar, &format!("1.{treat_var}"), &treat_var, 1);
            x_exp.spec.columns.remove(second);
            x_exp.full_columns.remove(second);
            x_exp.spec.columns[first] = c0;
            x_exp.full_columns[first] = vec![0.0; n];
            x_exp.spec.columns.insert(first + 1, c1);
            x_exp.full_columns.insert(first + 1, t_col_vals.clone());
        }
    }

    let kept_x = if twostep {
        // Black-box Stata 19.5 `etregress, twostep`:
        // 1. First screen user-supplied outcome regressors with `_cons` protected (so ordinary
        //    collinear covariates like `alt = 1 - x1` or `sel 0.sel` omit `o.alt` / `0o.sel` and
        //    retain `_cons`).
        let _ = screen_collinear(&mut x_exp, &all_rows, &w, false);
        // 2. Append `<treat>` immediately before `_cons`, then screen the remaining non-omitted
        //    columns left-to-right (putting `_cons` last so `0.sel` + appended `sel` drops `_cons`
        //    while `sel` + appended `sel` drops appended `sel`), preserving plain stripes on
        //    omitted `_cons` and appended `<treat>`.
        let insert_pos = if include_constant {
            x_exp.spec.columns.len().saturating_sub(1)
        } else {
            x_exp.spec.columns.len()
        };
        let t_col_spec = continuous_column_spec(&depvar, &treat_var, &treat_var);
        x_exp.spec.columns.insert(insert_pos, t_col_spec);
        x_exp.full_columns.insert(insert_pos, t_col_vals);

        let asked: Vec<usize> = (0..x_exp.spec.columns.len())
            .filter(|&c| !x_exp.spec.columns[c].is_omitted)
            .collect();
        let columns: Vec<&[f64]> = asked.iter().map(|&c| &x_exp.full_columns[c][..]).collect();
        let limits = Limits {
            nothing: 0.0,
            spanned: 1e-9,
            largest: f64::MAX,
        };
        let found = independent_columns(&columns, &w, limits);
        let kept: Vec<usize> = found.into_iter().map(|j| asked[j]).collect();
        for c in asked {
            if kept.binary_search(&c).is_ok() {
                continue;
            }
            let column = &mut x_exp.spec.columns[c];
            column.is_omitted = true;
            if c != insert_pos
                && !matches!(column.components.as_slice(), [FittedComponent::Constant])
            {
                column.stripe.1 = FittedColumnSpec::format_stripe_term(&column.components, true);
            }
        }
        kept
    } else {
        // Black-box Stata 19.5 ML treatment-term resolution:
        // 1. Screen collinearity on the user's raw outcome RHS first (so `sel i.sel` omits
        //    `1o.sel`, whereas `i.sel sel` omits `o.sel`).
        let _ = screen_collinear(&mut x_exp, &all_rows, &w, false);
        // 2. Remove any non-omitted bare continuous `<treat>` terms (while preserving any
        //    already-omitted `o.<treat>` term from e.g. `i.sel sel`).
        let mut idx = 0usize;
        while idx < x_exp.spec.columns.len() {
            let is_active_bare_treat = !x_exp.spec.columns[idx].is_omitted
                && matches!(
                    x_exp.spec.columns[idx].components.as_slice(),
                    [FittedComponent::Continuous { var, .. }] if var == &treat_var
                );
            if is_active_bare_treat {
                x_exp.spec.columns.remove(idx);
                x_exp.full_columns.remove(idx);
            } else {
                idx += 1;
            }
        }
        // 3. Ensure `1.<treat>` is present: if a standalone `1.<treat>` (kept or `1o.<treat>`)
        //    already exists, leave it; if only `0.<treat>` exists, mark it `0b.<treat>` and
        //    insert `1.<treat>` right after it; otherwise insert `1.<treat>` right before `_cons`.
        let has_factor_1 = x_exp.spec.columns.iter().any(|col| {
            matches!(
                col.components.as_slice(),
                [FittedComponent::FactorLevel { var, level: 1, .. }] if var == &treat_var
            )
        });
        if !has_factor_1 {
            let t_col_spec =
                single_level_column_spec(&depvar, &format!("1.{treat_var}"), &treat_var, 1);
            let factor_0_pos = x_exp.spec.columns.iter().position(|col| {
                matches!(
                    col.components.as_slice(),
                    [FittedComponent::FactorLevel { var, level: 0, .. }] if var == &treat_var
                )
            });
            if let Some(pos0) = factor_0_pos {
                x_exp.spec.columns[pos0].is_base = true;
                x_exp.spec.columns[pos0].is_omitted = true;
                x_exp.spec.columns[pos0].components = vec![FittedComponent::FactorLevel {
                    var: treat_var.clone(),
                    level: 0,
                    tag: crate::estimation::factor::LevelTag::Base,
                }];
                x_exp.spec.columns[pos0].stripe.1 = format!("0b.{treat_var}");
                x_exp.full_columns[pos0] = vec![0.0; n];
                x_exp.spec.columns.insert(pos0 + 1, t_col_spec);
                x_exp.full_columns.insert(pos0 + 1, t_col_vals);
            } else {
                let insert_pos = if include_constant {
                    x_exp.spec.columns.len().saturating_sub(1)
                } else {
                    x_exp.spec.columns.len()
                };
                x_exp.spec.columns.insert(insert_pos, t_col_spec);
                x_exp.full_columns.insert(insert_pos, t_col_vals);
            }
        }
        screen_collinear(&mut x_exp, &all_rows, &w, false)
    };

    let mut z_exp = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_z,
        &treat_var,
        !treat_spec.noconstant,
    )?;
    // Black-box Stata 19.5: conflicting explicit/default factor bases across outcome and
    // treatment equations (including inside interactions, plus standalone `i.` vs `ibn.`)
    // return r(198).
    {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum FactorBaseKind {
            Level(i64),
            None,
        }
        let mut x_bases: BTreeMap<String, FactorBaseKind> = BTreeMap::new();
        for col in &x_exp.spec.columns {
            let standalone = col.components.len() == 1;
            for comp in &col.components {
                if let FittedComponent::FactorLevel { var, level, tag } = comp {
                    match tag {
                        crate::estimation::factor::LevelTag::Base => {
                            x_bases.insert(var.clone(), FactorBaseKind::Level(*level));
                        }
                        crate::estimation::factor::LevelTag::BaseNone if standalone => {
                            x_bases.insert(var.clone(), FactorBaseKind::None);
                        }
                        _ => {}
                    }
                }
            }
        }
        for col in &z_exp.spec.columns {
            let standalone = col.components.len() == 1;
            for comp in &col.components {
                if let FittedComponent::FactorLevel { var, level, tag } = comp {
                    let z_kind = match tag {
                        crate::estimation::factor::LevelTag::Base => {
                            Some(FactorBaseKind::Level(*level))
                        }
                        crate::estimation::factor::LevelTag::BaseNone if standalone => {
                            Some(FactorBaseKind::None)
                        }
                        _ => None,
                    };
                    if let Some(zk) = z_kind
                        && let Some(&xk) = x_bases.get(var)
                        && xk != zk
                    {
                        return Err(SessionError::runtime(
                            198,
                            format!("conflicting base levels for factor variable {var}"),
                        ));
                    }
                }
            }
        }
        // Preserve Stata's first-occurrence interaction component ordering across equations
        // keyed by variable-kind signature (ignoring specific factor levels so e.g.
        // `1o.g3#co.x1#co.x2` aligns all levels of `i.g3#c.x2#c.x1`).
        type VarSig = Vec<(u8, String)>;
        let comp_var_id = |c: &FittedComponent| -> (u8, String) {
            match c {
                FittedComponent::FactorLevel { var, .. } => (0, var.clone()),
                FittedComponent::Continuous { var, .. } => (1, var.clone()),
                FittedComponent::Constant => (2, String::new()),
            }
        };
        let inter_sig = |col: &FittedColumnSpec| -> VarSig {
            let mut v: VarSig = col.components.iter().map(comp_var_id).collect();
            v.sort();
            v
        };
        let mut out_inter_order: BTreeMap<VarSig, VarSig> = BTreeMap::new();
        for col in &x_exp.spec.columns {
            if col.components.len() >= 2 {
                out_inter_order
                    .entry(inter_sig(col))
                    .or_insert_with(|| col.components.iter().map(comp_var_id).collect());
            }
        }
        for col in &mut z_exp.spec.columns {
            if col.components.len() >= 2
                && let Some(target_order) = out_inter_order.get(&inter_sig(col))
                && target_order.len() == col.components.len()
            {
                let mut pool = col.components.clone();
                let mut reordered = Vec::with_capacity(pool.len());
                let mut all_matched = true;
                for want in target_order {
                    if let Some(pos) = pool.iter().position(|c| &comp_var_id(c) == want) {
                        reordered.push(pool.remove(pos));
                    } else {
                        all_matched = false;
                        break;
                    }
                }
                if all_matched {
                    col.components = reordered;
                    col.stripe.1 =
                        FittedColumnSpec::format_stripe_term(&col.components, col.is_omitted);
                }
            }
        }
    }
    let kept_z = screen_collinear(&mut z_exp, &all_rows, &w, false);

    // Black-box Stata 19.5: under ML, `e(chi2_ct)` switches from LR to Wald whenever either the
    // outcome or treatment equation has any omitted/base column (`k_omitted > 0`).
    let has_treat_interaction =
        kept_x.len() < x_exp.spec.n_cols() || kept_z.len() < z_exp.spec.n_cols();
    let x_mat = gather_x(&x_exp, &all_rows, &kept_x);
    let z_mat = gather_x(&z_exp, &all_rows, &kept_z);
    let px = kept_x.len();
    let pz = kept_z.len();
    let off_z = match &treat_spec.offset_var {
        Some(v) => kept_values(session, v, &sample)?,
        None => vec![0.0; n],
    };
    let off_x = vec![0.0; n];
    let cancel = session.cancel_token().clone();

    let threads = likelihood_threads(n, session);
    // Step 1: Probit of treatment on Z
    let (gamma_hat, v_gamma, ll_probit) =
        fit_quick_probit(&z_mat, &t_bool, &w, &off_z, pz, threads, &cancel)?;

    let mut zg_all = vec![0.0; n];
    let mut haz_all = vec![0.0; n];
    let mut delta_all = vec![0.0; n];
    for i in 0..n {
        let mut zg = off_z[i];
        for j in 0..pz {
            zg += z_mat[i * pz + j] * gamma_hat[j];
        }
        zg_all[i] = zg;
        let h = if t_bool[i] {
            inv_mills(zg)
        } else {
            -inv_mills(-zg)
        };
        haz_all[i] = h;
        delta_all[i] = h * (h + zg);
    }

    // Step 2: OLS of y on [X, t, h]
    let p_w = px + 1;
    let mut w_mat = vec![0.0; n * p_w];
    for i in 0..n {
        w_mat[i * p_w..i * p_w + px].copy_from_slice(&x_mat[i * px..(i + 1) * px]);
        w_mat[i * p_w + px] = haz_all[i];
    }
    let ones_n = vec![1.0; n];
    let b_2s = weighted_ols(&w_mat, &y, &ones_n, n, p_w)
        .ok_or_else(|| SessionError::runtime(498, "two-step regression singular"))?;
    let beta_2s = &b_2s[..px];
    let beta_lam = b_2s[px];

    let mut e_sq_sum = 0.0;
    let mut d_sum = 0.0;
    for i in 0..n {
        let mut pr = 0.0;
        for j in 0..p_w {
            pr += w_mat[i * p_w + j] * b_2s[j];
        }
        e_sq_sum += (y[i] - pr).powi(2);
        d_sum += delta_all[i];
    }
    let nf = n as f64;
    let sigma2_2s = (e_sq_sum / nf + (d_sum / nf) * beta_lam * beta_lam).max(1e-12);
    let sigma_2s = sigma2_2s.sqrt();
    let rho_2s = (beta_lam / sigma_2s).clamp(-1.0, 1.0);
    let n_eff = effective_n(&w, &all_rows, w_kind);
    let dep_macro = format!("{depvar} {treat_var}");

    if twostep {
        let wtw = cross(&w_mat, &w_mat, &ones_n, n, p_w, p_w);
        let wtw_inv = invert_sym(&wtw, p_w)
            .ok_or_else(|| SessionError::runtime(498, "two-step design matrix singular"))?;
        let rho2 = rho_2s * rho_2s;
        let w1: Vec<f64> = delta_all.iter().map(|&d| 1.0 - rho2 * d).collect();
        let m1 = cross(&w_mat, &w_mat, &w1, n, p_w, p_w);
        let q_wz = cross(&w_mat, &z_mat, &delta_all, n, p_w, pz);
        let qv = matmul(&q_wz, &v_gamma, p_w, pz, pz);
        let mut qvq = vec![0.0; p_w * p_w];
        for a in 0..p_w {
            for c in 0..p_w {
                let mut acc = 0.0;
                for m in 0..pz {
                    acc += qv[a * pz + m] * q_wz[c * pz + m];
                }
                qvq[a * p_w + c] = rho2 * acc;
            }
        }
        let mid: Vec<f64> = m1.iter().zip(&qvq).map(|(a, b)| a + b).collect();
        let tmp = matmul(&wtw_inv, &mid, p_w, p_w, p_w);
        let mut v_wl = matmul(&tmp, &wtw_inv, p_w, p_w, p_w);
        for v in &mut v_wl {
            *v *= sigma2_2s;
        }
        symmetrize(&mut v_wl, p_w);

        let p_act = px + pz + 1;
        let mut b_act = Vec::with_capacity(p_act);
        b_act.extend_from_slice(beta_2s);
        b_act.extend_from_slice(&gamma_hat);
        b_act.push(beta_lam);

        let mut v_act = vec![0.0; p_act * p_act];
        for a in 0..px {
            for c in 0..px {
                v_act[a * p_act + c] = v_wl[a * p_w + c];
            }
            v_act[a * p_act + (px + pz)] = v_wl[a * p_w + px];
            v_act[(px + pz) * p_act + a] = v_wl[px * p_w + a];
        }
        v_act[(px + pz) * p_act + (px + pz)] = v_wl[px * p_w + px];
        for a in 0..pz {
            for c in 0..pz {
                v_act[(px + a) * p_act + (px + c)] = v_gamma[a * pz + c];
            }
        }
        symmetrize(&mut v_act, p_act);
        let (_, rank_act) = sym_invsym_pivoted(&v_act, p_act);

        let kx = x_exp.spec.n_cols();
        let kz = z_exp.spec.n_cols();
        let k_total = kx + kz + 1;
        let mut act_cols = kept_x.clone();
        act_cols.extend(kept_z.iter().map(|&c| kx + c));
        act_cols.push(kx + kz);
        let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);

        let design = combine_designs(
            &depvar,
            &[&x_exp.spec, &z_exp.spec],
            vec![aux_column_spec("hazard", "lambda")],
        );
        let stripes: Vec<(String, String)> =
            design.columns.iter().map(|c| c.stripe.clone()).collect();

        // Black-box Stata 19.5: `etregress, twostep` computes model Wald `e(chi2)` by running
        // unqualified `test <indepvars> <treatvar>` across both outcome and treatment equations.
        // In each equation, Stata resolves each unique order-independent term key to its FIRST
        // matching column in stripe order (e.g. `c.x1#c.x2` matches `c.x2#c.x1` across equations,
        // and if the first occurrence in an equation is omitted, that equation's term is skipped).
        let mut seen_out_terms: BTreeSet<String> = BTreeSet::new();
        let mut out_terms: BTreeSet<String> = BTreeSet::new();
        let mut test_idx: Vec<usize> = Vec::new();
        for (c, col) in x_exp.spec.columns.iter().enumerate() {
            if matches!(col.components.as_slice(), [FittedComponent::Constant]) {
                continue;
            }
            let key = canonical_term_key(col);
            out_terms.insert(key.clone());
            if seen_out_terms.insert(key) && !col.is_omitted && kept_x.contains(&c) {
                test_idx.push(c);
            }
        }
        let mut seen_trt_terms: BTreeSet<String> = BTreeSet::new();
        for (cz, col) in z_exp.spec.columns.iter().enumerate() {
            if matches!(col.components.as_slice(), [FittedComponent::Constant]) {
                continue;
            }
            let key = canonical_term_key(col);
            if seen_trt_terms.insert(key.clone())
                && !col.is_omitted
                && kept_z.contains(&cz)
                && out_terms.contains(&key)
            {
                test_idx.push(kx + cz);
            }
        }
        let (chi2, df_m) = wald(&b_full, &v_full, k_total, &test_idx);
        let selambda = v_wl[px * p_w + px].max(0.0).sqrt();

        let mut scalars = BTreeMap::new();
        put(&mut scalars, "N", n_eff);
        put(&mut scalars, "df_m", df_m as f64);
        put(&mut scalars, "chi2", chi2);
        put(&mut scalars, "p", chi2_tail(df_m as f64, chi2));
        put(&mut scalars, "rho", rho_2s);
        put(&mut scalars, "sigma", sigma_2s);
        put(&mut scalars, "lambda", beta_lam);
        put(&mut scalars, "selambda", selambda);
        put(&mut scalars, "rank", rank_act as f64);

        let mut macros = BTreeMap::new();
        put_macros(
            &mut macros,
            &[
                ("cmd", "etregress"),
                ("cmdline", &format!("etregress {}", rest.trim())),
                ("depvar", &dep_macro),
                ("predict", "treatr_p"),
                ("title", "Linear regression with endogenous treatment"),
                ("title2", "Estimator: Two step"),
                ("method", "twostep"),
                ("vce", "conventional"),
                ("chi2type", "Wald"),
                ("properties", "b V"),
            ],
        );

        let res = EstimationResult {
            cmd: "etregress".to_string(),
            depvar: dep_macro,
            title: "Linear regression with endogenous treatment".to_string(),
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
        if let Some(ref hvar) = hazard_var {
            let mut full_h = vec![None; session.dataset().n_obs()];
            for (ki, &orig_row) in sample.kept_rows().iter().enumerate() {
                full_h[orig_row] = Some(haz_all[ki]);
            }
            add_generated_var(session, hvar, &full_h, "hazard from treatment equation")?;
        }
        return res.publish_owned_with_display(session, level, display);
    }

    // Full ML starting from two-step estimates
    let n_aux = if poutcomes { 4 } else { 2 };
    let mut b0 = Vec::with_capacity(px + pz + n_aux);
    b0.extend_from_slice(beta_2s);
    b0.extend_from_slice(&gamma_hat);
    let init_athrho = rho_2s.clamp(-0.85, 0.85).atanh();
    let init_lnsig = sigma_2s.ln();
    b0.push(init_athrho);
    b0.push(init_lnsig);
    if poutcomes {
        b0.push(init_athrho);
        b0.push(init_lnsig);
    }

    let prob = EtregressMl {
        x: DesignRows::of(&x_mat, n, px, threads),
        z: DesignRows::of(&z_mat, n, pz, threads),
        y: &y,
        t: &t_bool,
        w: &w,
        off_x: &off_x,
        off_z: &off_z,
        n,
        px,
        pz,
        poutcomes,
    };
    let fit = maximize_damped(&prob, b0, max_iter, &cancel)?;

    // Independent equations comparison LL (rho = 0): Probit LL + OLS LL
    let b_ols_ind = weighted_ols(&x_mat, &y, &w, n, px).unwrap_or_else(|| vec![0.0; px]);
    let mut rss_ind = 0.0;
    let mut wsum = 0.0;
    for i in 0..n {
        let mut pr = 0.0;
        for j in 0..px {
            pr += x_mat[i * px + j] * b_ols_ind[j];
        }
        rss_ind += w[i] * (y[i] - pr).powi(2);
        wsum += w[i];
    }
    let sig2_ind = (rss_ind / wsum.max(1.0)).max(1e-30);
    let aw_log_adj = if w_kind == Some(WeightKind::Analytic) {
        0.5 * w.iter().map(|&wi| wi.max(1e-300).ln()).sum::<f64>()
    } else {
        0.0
    };
    let ll_ind =
        ll_probit - 0.5 * wsum * (1.0 + (2.0 * std::f64::consts::PI * sig2_ind).ln()) + aw_log_adj;

    let p = px + pz + n_aux;
    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &sample, &all_rows)?),
        _ => None,
    };
    let vce_w_kind = if w_kind == Some(WeightKind::Analytic) {
        Some(WeightKind::Importance)
    } else {
        w_kind
    };
    let scores = if needs_scores(&vce) {
        prob.scores(&fit.b)
    } else {
        Vec::new()
    };
    let (v_act, rank_act) = compute_vce_generic(
        &fit.derivs.neg_h,
        &scores,
        &w,
        vce_w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    let kx = x_exp.spec.n_cols();
    let kz = z_exp.spec.n_cols();
    let k_total = kx + kz + n_aux;
    let mut act_cols = kept_x.clone();
    act_cols.extend(kept_z.iter().map(|&c| kx + c));
    for a in 0..n_aux {
        act_cols.push(kx + kz + a);
    }
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let aux_cols = if poutcomes {
        vec![
            aux_column_spec("/", "athrho0"),
            aux_column_spec("/", "lnsigma0"),
            aux_column_spec("/", "athrho1"),
            aux_column_spec("/", "lnsigma1"),
        ]
    } else {
        vec![
            aux_column_spec("/", "athrho"),
            aux_column_spec("/", "lnsigma"),
        ]
    };
    let design = combine_designs(&depvar, &[&x_exp.spec, &z_exp.spec], aux_cols);
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons_x: Vec<usize> = kept_x
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_m, p_val) = wald_model_test(
        &b_full,
        &v_full,
        k_total,
        &non_cons_x,
        p,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
    );

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);

    let delta_se_lambda = |idx_a: usize, idx_s: usize, rho_v: f64, sig_v: f64| -> f64 {
        let g_a = (1.0 - rho_v * rho_v) * sig_v;
        let g_s = rho_v * sig_v;
        let var_l = g_a * g_a * v_act[idx_a * p + idx_a]
            + 2.0 * g_a * g_s * v_act[idx_a * p + idx_s]
            + g_s * g_s * v_act[idx_s * p + idx_s];
        var_l.max(0.0).sqrt()
    };

    if poutcomes {
        let i_a0 = px + pz;
        let i_s0 = px + pz + 1;
        let i_a1 = px + pz + 2;
        let i_s1 = px + pz + 3;
        let rho0 = fit.b[i_a0].tanh();
        let sigma0 = fit.b[i_s0].exp();
        let lambda0 = rho0 * sigma0;
        let selambda0 = delta_se_lambda(i_a0, i_s0, rho0, sigma0);
        let rho1 = fit.b[i_a1].tanh();
        let sigma1 = fit.b[i_s1].exp();
        let lambda1 = rho1 * sigma1;
        let selambda1 = delta_se_lambda(i_a1, i_s1, rho1, sigma1);
        put(&mut scalars, "rho0", rho0);
        put(&mut scalars, "sigma0", sigma0);
        put(&mut scalars, "lambda0", lambda0);
        put(&mut scalars, "selambda0", selambda0);
        put(&mut scalars, "rho1", rho1);
        put(&mut scalars, "sigma1", sigma1);
        put(&mut scalars, "lambda1", lambda1);
        put(&mut scalars, "selambda1", selambda1);
        put(&mut scalars, "k_eq", 6.0);
        put(&mut scalars, "k_aux", 4.0);
    } else {
        let i_a = px + pz;
        let i_s = px + pz + 1;
        let rho = fit.b[i_a].tanh();
        let sigma = fit.b[i_s].exp();
        let lambda = rho * sigma;
        let selambda = delta_se_lambda(i_a, i_s, rho, sigma);
        put(&mut scalars, "rho", rho);
        put(&mut scalars, "sigma", sigma);
        put(&mut scalars, "lambda", lambda);
        put(&mut scalars, "selambda", selambda);
        put(&mut scalars, "k_eq", 4.0);
        put(&mut scalars, "k_aux", 2.0);
    }
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 2.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    let nonconv_err = !fit.converged && !explicit_iterate;
    put(&mut scalars, "rc", if nonconv_err { 430.0 } else { 0.0 });

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "etregress"),
            ("cmdline", &format!("etregress {}", rest.trim())),
            ("depvar", &dep_macro),
            ("predict", "etregress_p"),
            ("title", "Linear regression with endogenous treatment"),
            ("title2", "Estimator: Maximum likelihood"),
            ("method", "ml"),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if poutcomes {
        macros.insert("poutcomes".to_string(), "poutcomes".to_string());
    }
    if matches!(vce, VceSpec::Oim | VceSpec::Opg) && !has_treat_interaction {
        let df_c = if poutcomes { 2.0 } else { 1.0 };
        let chi2_c = (2.0 * (fit.derivs.ll - ll_ind)).max(0.0);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", chi2_tail(df_c, chi2_c));
        macros.insert("chi2_ct".to_string(), "LR".to_string());
    } else if poutcomes {
        let (w_c, df_c) = wald(&fit.b, &v_act, p, &[px + pz, px + pz + 2]);
        put(&mut scalars, "chi2_c", w_c);
        put(&mut scalars, "p_c", chi2_tail(df_c as f64, w_c));
        macros.insert("chi2_ct".to_string(), "Wald".to_string());
    } else {
        let i_a = px + pz;
        let athrho = fit.b[i_a];
        let chi2_c = (athrho * athrho) / v_act[i_a * p + i_a].max(1e-30);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", chi2_tail(1.0, chi2_c));
        macros.insert("chi2_ct".to_string(), "Wald".to_string());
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
        cmd: "etregress".to_string(),
        depvar: dep_macro,
        title: "Linear regression with endogenous treatment".to_string(),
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
    if let Some(ref hvar) = hazard_var {
        // Black-box Stata 19.5: `etregress, hazard(newvar)` always publishes the first-stage
        // probit treatment hazard (even on r(430) nonconvergence, identical across ML/poutcomes/twostep).
        let mut full_h = vec![None; session.dataset().n_obs()];
        for (ki, &orig_row) in sample.kept_rows().iter().enumerate() {
            full_h[orig_row] = Some(haz_all[ki]);
        }
        add_generated_var(session, hvar, &full_h, "hazard from treatment equation")?;
    }
    res.publish_owned_with_display(session, level, display)?;
    if nonconv_err {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 4. biprobit — Bivariate probit regression
// ---------------------------------------------------------------------------------------------

struct BiprobitMl<'a> {
    x1: &'a [f64],
    x2: &'a [f64],
    y1: &'a [bool],
    y2: &'a [bool],
    w: &'a [f64],
    off1: &'a [f64],
    off2: &'a [f64],
    n: usize,
    p1: usize,
    p2: usize,
    /// `x1` and `x2` without their zeros, if most entries are zero.
    nonzero: Option<[DesignRows<'static>; 2]>,
    /// For the numbers of the rows.
    threads: usize,
}

impl BiprobitMl<'_> {
    /// Signs `q = 2y - 1` of row `i`'s outcomes.
    fn signs(&self, i: usize) -> [f64; 2] {
        [self.y1[i], self.y2[i]].map(|y| if y { 1.0 } else { -1.0 })
    }

    /// Regressors of row `i` in the two equations.
    fn regressors(&self, i: usize) -> [&[f64]; 2] {
        let (p1, p2) = (self.p1, self.p2);
        [
            &self.x1[i * p1..(i + 1) * p1],
            &self.x2[i * p2..(i + 1) * p2],
        ]
    }

    /// Linear indexes of row `i` in the two equations.
    fn indexes(&self, i: usize, b: &[f64]) -> [f64; 2] {
        let [r1, r2] = self.regressors(i);
        let index = |off: f64, row: &[f64], b: &[f64]| {
            row.iter().zip(b).fold(off, |sum, (x, b)| sum + x * b)
        };
        [
            index(self.off1[i], r1, b),
            index(self.off2[i], r2, &b[self.p1..]),
        ]
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let p = self.dim();
        let at = BiprobitAt::new(b[p - 1]);
        // Rows without a probability have no scores.
        let compute = |rows: Range<usize>, terms: &mut row_blocks::Block<4>| {
            for (k, i) in rows.clone().enumerate() {
                let row = at.derivs(self.signs(i), self.indexes(i, b));
                let [d1, d2, d3] = row.unwrap_or_default();
                let known = f64::from(row.is_some());
                let row = [d1, d2, d3, known];
                terms.iter_mut().zip(row).for_each(|(term, v)| term[k] = v);
            }
            rows.len()
        };
        let mut sc = vec![0.0; self.n * p];
        in_row_order(self.n, self.threads, compute, |rows, terms| {
            for (k, i) in rows.enumerate() {
                let d = terms.each_ref().map(|term| term[k]);
                if d[3] == 0.0 {
                    continue;
                }
                let [r1, r2] = self.regressors(i);
                let own = r1.iter().map(|x| d[0] * x);
                let own = own.chain(r2.iter().map(|x| d[1] * x)).chain([d[2]]);
                let g = &mut sc[i * p..(i + 1) * p];
                g.iter_mut().zip(own).for_each(|(g, term)| *g = term);
            }
        });
        sc
    }

    /// The numbers of [`BiprobitAt::rows`] for the `rows`.
    fn rows<const K: usize>(
        &self,
        at: &BiprobitAt,
        b: &[f64],
        rows: Range<usize>,
        terms: &mut row_blocks::Block<K>,
    ) -> usize {
        let n = rows.len();
        let all = [
            DesignRows::all(self.x1, self.n, self.p1),
            DesignRows::all(self.x2, self.n, self.p2),
        ];
        let [x1, x2] = self.nonzero.as_ref().unwrap_or(&all);
        let e1 = index_of(x1, b, self.off1, &rows);
        let e2 = index_of(x2, &b[self.p1..], self.off2, &rows);
        let [mut q1, mut q2] = [[0.0; ROWS]; 2];
        for (q, y) in [(&mut q1, self.y1), (&mut q2, self.y2)] {
            for (q, y) in q.iter_mut().zip(&y[rows.clone()]) {
                *q = if *y { 1.0 } else { -1.0 };
            }
        }
        at.rows(&self.w[rows], [&q1[..n], &q2[..n]], [&e1, &e2], terms)
    }
}

impl MlProblem for BiprobitMl<'_> {
    fn dim(&self) -> usize {
        self.p1 + self.p2 + 1
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let athrho = b[self.p1 + self.p2];
        if !athrho.is_finite() {
            return f64::NEG_INFINITY;
        }
        let at = BiprobitAt::new(athrho);
        sum_in_order(self.n, self.threads, |rows, terms| {
            self.rows(&at, b, rows, terms)
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        let athrho = b[p - 1];
        if !athrho.is_finite() {
            return no_derivs(p);
        }
        let at = BiprobitAt::new(athrho);
        let mut sums = MlDerivs {
            ll: 0.0,
            ..no_derivs(p)
        };
        let compute = |rows: Range<usize>, terms: &mut _| self.rows(&at, b, rows, terms);
        let all = in_row_order::<TERMS>(self.n, self.threads, compute, |rows, terms| {
            for (k, i) in rows.enumerate() {
                let t = BivariateTerms::of(terms, k);
                if let Some([x1, x2]) = &self.nonzero {
                    let f = t.h11.abs() + t.h12.abs() + t.h22.abs();
                    if let (Some(r1), Some(r2)) = (x1.nonzero_row(i, f), x2.nonzero_row(i, f)) {
                        add_bivariate_nonzeros(&mut sums, [r1, r2], self.p1, &t);
                        continue;
                    }
                }
                add_bivariate_terms(&mut sums, self.regressors(i), &t);
            }
        });
        if !all {
            return no_derivs(p);
        }
        mirror_upper(&mut sums.neg_h, p);
        sums
    }
}

/// Execute `biprobit depvar1 depvar2 [indepvars]` or `biprobit (eq1) (eq2) [if] [in] [weight] [, options]`.
pub fn exec_biprobit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_biprobit_inner(session, rest))
}

fn exec_biprobit_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut noconstant_global = false;
    let mut offset1: Option<String> = None;
    let mut offset2: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            noconstant_global = true;
        } else if lower == "offset1" {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset1() requires a variable"))?;
            offset1 = Some(resolve_single_var(session, v));
        } else if lower == "offset2" {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset2() requires a variable"))?;
            offset2 = Some(resolve_single_var(session, v));
        } else if lower == "vce" {
            vce_builder.set_vce(parse_twostep_capable_vce(arg.as_deref().unwrap_or(""))?)?;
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
        } else if is_ignorable_ml_option(&lower)
            || lower == "collinear"
            || lower == "from"
            || lower == "noskip"
        {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    let tolerances = MlTolerances::from_command(rest)?;
    if try_replay_multi(session, "biprobit", main_raw, level, display)? {
        return Ok(());
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }

    let (
        eq1_name,
        dep1,
        rhs1_raw,
        nocons1,
        eq2_name,
        dep2,
        rhs2_raw,
        nocons2,
        if_expr,
        in_range,
        weight,
    ) = if main_raw.trim_start().starts_with('(') {
        let (groups, tail) = extract_paren_groups(main_raw)?;
        if groups.len() != 2 {
            return Err(SessionError::runtime(
                198,
                "biprobit equation form requires exactly two equations",
            ));
        }
        let e1 = parse_single_paren_eq(session, &groups[0])?;
        let e2 = parse_single_paren_eq(session, &groups[1])?;
        if let Some(o) = e1.offset_var {
            offset1 = Some(resolve_single_var(session, &o));
        }
        if let Some(o) = e2.offset_var {
            offset2 = Some(resolve_single_var(session, &o));
        }
        let (tail_body, wt) = extract_weight_clause_with_default(&tail, WeightKind::Frequency)?;
        let (rem_tail, if_e, in_r) = extract_if_in(&tail_body)?;
        if !rem_tail.trim().is_empty() {
            return Err(SessionError::runtime(
                198,
                format!("unexpected syntax `{}`", rem_tail.trim()),
            ));
        }
        (
            e1.eq_name,
            e1.depvar,
            e1.rhs_raw,
            e1.noconstant || noconstant_global,
            e2.eq_name,
            e2.depvar,
            e2.rhs_raw,
            e2.noconstant || noconstant_global,
            if_e,
            in_r,
            wt,
        )
    } else {
        let (body, wt) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
        let (vl_raw, if_e, in_r) = extract_if_in(&body)?;
        let (lead, rhs_tail) = split_leading_tokens(vl_raw.trim(), 2);
        let d1 = *lead
            .first()
            .ok_or_else(|| SessionError::runtime(100, "varlist required"))?;
        let d2 = *lead
            .get(1)
            .ok_or_else(|| SessionError::runtime(102, "too few variables specified"))?;
        let rhs = rhs_tail.to_string();
        let dep1 = resolve_single_var(session, d1);
        let dep2 = resolve_single_var(session, d2);
        (
            dep1.clone(),
            dep1,
            rhs.clone(),
            noconstant_global,
            dep2.clone(),
            dep2,
            rhs,
            noconstant_global,
            if_e,
            in_r,
            wt,
        )
    };
    if weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Analytic)
    {
        return Err(SessionError::runtime(101, "aweight not allowed"));
    }
    let weight_kind = weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, weight_kind), weight_kind)?;

    let rhs1_exp = expand_plain_wildcards(session.dataset(), &rhs1_raw)?;
    let rhs2_exp = expand_plain_wildcards(session.dataset(), &rhs2_raw)?;
    let parsed1 = parse_factor_varlist(&rhs1_exp)?;
    let parsed2 = parse_factor_varlist(&rhs2_exp)?;

    let mut ts_terms = vec![dep1.clone(), dep2.clone()];
    ts_terms.extend(parsed1.referenced_variables());
    ts_terms.extend(parsed2.referenced_variables());
    materialize_ts_columns(session, &ts_terms)?;

    let mut req_num = vec![dep1.clone(), dep2.clone()];
    req_num.extend(parsed1.referenced_variables());
    req_num.extend(parsed2.referenced_variables());
    if let Some(ref v) = offset1 {
        req_num.push(v.clone());
    }
    if let Some(ref v) = offset2 {
        req_num.push(v.clone());
    }
    let mut req_any = Vec::new();
    if let VceSpec::Cluster(ref c) = vce {
        req_any.push(c.clone());
    }

    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: req_num,
            required_any_type_vars: req_any,
            weight: weight.clone(),
        },
    )?;
    let n = sample.n_kept();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let w_kind = weight.as_ref().map(|w| w.kind);
    let w = sample
        .weights()
        .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);

    let y1: Vec<bool> = extract_numeric_vec(session.dataset(), &dep1, sample.kept_rows())?
        .into_iter()
        .map(|v| v != 0.0)
        .collect();
    let y2: Vec<bool> = extract_numeric_vec(session.dataset(), &dep2, sample.kept_rows())?
        .into_iter()
        .map(|v| v != 0.0)
        .collect();

    let mut exp1 = expand_design_matrix(session.dataset(), &sample, &parsed1, &eq1_name, !nocons1)?;
    let mut exp2 = expand_design_matrix(session.dataset(), &sample, &parsed2, &eq2_name, !nocons2)?;
    let all_rows: Vec<usize> = (0..n).collect();
    let kept1 = screen_collinear(&mut exp1, &all_rows, &w, false);
    let kept2 = screen_collinear(&mut exp2, &all_rows, &w, false);
    let x1 = gather_x(&exp1, &all_rows, &kept1);
    let x2 = gather_x(&exp2, &all_rows, &kept2);
    let p1 = kept1.len();
    let p2 = kept2.len();

    let off1 = match &offset1 {
        Some(v) => kept_values(session, v, &sample)?,
        None => vec![0.0; n],
    };
    let off2 = match &offset2 {
        Some(v) => kept_values(session, v, &sample)?,
        None => vec![0.0; n],
    };
    let cancel = session.cancel_token().clone();

    // Black-box Stata 19.5 (`iterate(0)`): the estimates of `probit, asis`.
    let start = |exp: &ExpandedDesignMatrix, kept: &[usize], constant, y: &[bool], off: &[f64]| {
        let columns: Vec<&[f64]> = kept.iter().map(|&c| &exp.full_columns[c][..]).collect();
        probit_as_is(&columns, constant, [&w, off], y, &tolerances, &cancel)
    };
    let (b1_init, ll1) = start(&exp1, &kept1, !nocons1, &y1, &off1)?;
    let (b2_init, ll2) = start(&exp2, &kept2, !nocons2, &y2, &off2)?;
    let threads = likelihood_threads(n, session);
    let ll_c = ll1 + ll2;

    let mut b0 = Vec::with_capacity(p1 + p2 + 1);
    b0.extend_from_slice(&b1_init);
    b0.extend_from_slice(&b2_init);
    b0.push(0.0);

    let prob = BiprobitMl {
        x1: &x1,
        x2: &x2,
        y1: &y1,
        y2: &y2,
        w: &w,
        off1: &off1,
        off2: &off2,
        n,
        p1,
        p2,
        nonzero: DesignRows::mostly_zeros(&[&x1, &x2], p1 + p2).then(|| {
            [
                DesignRows::nonzero_of(&x1, n, p1),
                DesignRows::nonzero_of(&x2, n, p2),
            ]
        }),
        threads,
    };
    let fit = maximize_along_ml(&prob, b0, max_iter, &tolerances, false, &cancel)?;
    let failed = !fit.converged && !explicit_iterate;

    let p = p1 + p2 + 1;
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
    let (v_act, rank_act) = compute_vce_generic(
        &fit.derivs.neg_h,
        &scores,
        &w,
        w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p,
    )?;

    let athrho = fit.b[p1 + p2];
    let rho = athrho.tanh();

    let k1 = exp1.spec.n_cols();
    let k2 = exp2.spec.n_cols();
    let k_total = k1 + k2 + 1;
    let mut act_cols = kept1.clone();
    act_cols.extend(kept2.iter().map(|&c| k1 + c));
    act_cols.push(k1 + k2);
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);

    let design = combine_designs(
        &eq1_name,
        &[&exp1.spec, &exp2.spec],
        vec![aux_column_spec("/", "athrho")],
    );
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    // Model Wald test across all non-constant parameters of both equations
    let test_idx: Vec<usize> = act_cols[..(p1 + p2)]
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_m, p_val) = wald_model_test(
        &b_full,
        &v_full,
        k_total,
        &test_idx,
        p,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
    );

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "rho", rho);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 3.0);
    put(&mut scalars, "k_eq_model", 2.0);
    put(&mut scalars, "k_dv", 2.0);
    put(&mut scalars, "k_aux", 1.0);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", if failed { 430.0 } else { 0.0 });

    let dep_str = format!("{dep1} {dep2}");
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "biprobit"),
            ("cmdline", &format!("biprobit {}", rest.trim())),
            ("depvar", &dep_str),
            ("predict", "bipr_p"),
            ("title", "Bivariate probit regression"),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if matches!(vce, VceSpec::Oim | VceSpec::Opg) {
        let chi2_c = (2.0 * (fit.derivs.ll - ll_c)).max(0.0);
        put(&mut scalars, "ll_c", ll_c);
        put(&mut scalars, "chi2_c", chi2_c);
        macros.insert("chi2_ct".to_string(), "LR".to_string());
    } else {
        let i_a = p1 + p2;
        let chi2_c = (athrho * athrho) / v_act[i_a * p + i_a].max(1e-30);
        put(&mut scalars, "chi2_c", chi2_c);
        macros.insert("chi2_ct".to_string(), "Wald".to_string());
    }
    if let Some(ref o) = offset1 {
        macros.insert("offset1".to_string(), o.clone());
    }
    if let Some(ref o) = offset2 {
        macros.insert("offset2".to_string(), o.clone());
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
        cmd: "biprobit".to_string(),
        depvar: dep_str,
        title: "Bivariate probit regression".to_string(),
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
        prediction_link: PredictionLink::Unsupported,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)?;
    not_converged(failed)
}

// ---------------------------------------------------------------------------------------------
// 5. mprobit — Multinomial probit regression (independent errors, Gauss-Hermite quadrature)
// ---------------------------------------------------------------------------------------------

/// Compute multinomial probit probability `P(y = k | eta)` using Gauss-Hermite quadrature.
pub(crate) fn mprobit_prob(eta: &[f64], k: usize, scale: f64, gh_z: &[f64], gh_w: &[f64]) -> f64 {
    let ek = eta[k];
    let mut prob = 0.0;
    for (&z, &wq) in gh_z.iter().zip(gh_w.iter()) {
        let mut prod = wq;
        for (j, &ej) in eta.iter().enumerate() {
            if j != k {
                prod *= norm_cdf(z + scale * (ek - ej));
            }
        }
        prob += prod;
    }
    prob
}

/// Rows of [`MprobitMl`] whose products with the regressors are added together.
const MPROBIT_ROWS: usize = 1_024;

struct MprobitMl<'a> {
    x: DesignRows<'a>,
    yidx: &'a [usize],
    w: &'a [f64],
    n: usize,
    px: usize,
    n_out: usize,
    base_idx: usize,
    scale: f64, // 1.0 (default) or sqrt(2) (probitparam)
    gh_z: Vec<f64>,
    gh_w: Vec<f64>,
}

impl MprobitMl<'_> {
    fn eq_slot(&self, j: usize) -> Option<usize> {
        if j == self.base_idx {
            None
        } else if j < self.base_idx {
            Some(j)
        } else {
            Some(j - 1)
        }
    }

    /// Index-space gradient `d(ln P_i)/d(eta_0 .. eta_{J-1})` for observation `i` (length `n_out`).
    fn obs_ll_and_deta_from_eta(&self, k: usize, eta: &[f64], deta: &mut [f64]) -> f64 {
        for v in deta.iter_mut() {
            *v = 0.0;
        }
        let ek = eta[k];
        let mut prob = 0.0;
        let mut dp_dj = vec![0.0; self.n_out];
        let mut u = vec![0.0; self.n_out];
        let mut phi_u = vec![0.0; self.n_out];
        for (&z, &wq) in self.gh_z.iter().zip(self.gh_w.iter()) {
            let mut prod = wq;
            for (j, &ej) in eta.iter().enumerate() {
                if j != k {
                    let uj = z + self.scale * (ek - ej);
                    u[j] = uj;
                    let c = norm_cdf(uj);
                    phi_u[j] = c;
                    prod *= c;
                }
            }
            prob += prod;
            if prod > 0.0 {
                for j in 0..self.n_out {
                    if j != k {
                        let ratio = if phi_u[j] > 1e-300 {
                            norm_pdf(u[j]) / phi_u[j]
                        } else {
                            inv_mills(u[j])
                        };
                        let term = -self.scale * prod * ratio;
                        dp_dj[j] += term;
                        dp_dj[k] -= term;
                    }
                }
            }
        }
        if !(prob > 1e-300 && prob.is_finite()) {
            return f64::NEG_INFINITY;
        }
        for (dj, &dp) in deta.iter_mut().zip(&dp_dj) {
            *dj = dp / prob;
        }
        prob.ln()
    }

    /// The linear index of each equation.
    fn indexes<'s>(&'s self, b: &'s [f64]) -> Vec<Index<'s>> {
        let equations = 0..self.n_out - 1;
        equations
            .map(|slot| self.x.index(&b[slot * self.px..][..self.px]))
            .collect()
    }

    /// Writes the indexes of row `i` to `eta`, zero for the base outcome.
    fn write_eta(&self, i: usize, indexes: &[Index<'_>], eta: &mut [f64]) {
        for (j, ej) in eta.iter_mut().enumerate() {
            *ej = self.eq_slot(j).map_or(0.0, |slot| indexes[slot].at(i, 0.0));
        }
    }

    /// Adds `(f_i x_ir) x_ic` for the rows from `first` on to the cells of each pair of equations,
    /// and empties `factors`, which holds the `f_i` of the pairs in turn.
    fn add_products(&self, first: usize, factors: &mut [Vec<f64>], neg_h: &mut [f64]) {
        let m = self.n_out - 1;
        let p = m * self.px;
        let pairs = (0..m).flat_map(|a| (a..m).map(move |b| (a, b)));
        for ((a, b), f) in pairs.zip(factors) {
            let cells = if a == b { Cells::Upper } else { Cells::All };
            let out = &mut neg_h[a * self.px * p + b * self.px..];
            self.x.add_products_from(first, f, &self.x, cells, out, p);
            f.clear();
        }
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let p = (self.n_out - 1) * self.px;
        let mut sc = vec![0.0; self.n * p];
        let mut eta = vec![0.0; self.n_out];
        let mut deta = vec![0.0; self.n_out];
        let indexes = self.indexes(b);
        for i in 0..self.n {
            self.write_eta(i, &indexes, &mut eta);
            let _ = self.obs_ll_and_deta_from_eta(self.yidx[i], &eta, &mut deta);
            let row = self.x.row(i);
            for (j, &dj) in deta.iter().enumerate() {
                if let Some(slot) = self.eq_slot(j) {
                    let f = dj;
                    for c in 0..self.px {
                        sc[i * p + slot * self.px + c] = f * row[c];
                    }
                }
            }
        }
        sc
    }
}

impl MlProblem for MprobitMl<'_> {
    fn dim(&self) -> usize {
        (self.n_out - 1) * self.px
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let mut ll = 0.0;
        let mut eta = vec![0.0; self.n_out];
        let indexes = self.indexes(b);
        for i in 0..self.n {
            self.write_eta(i, &indexes, &mut eta);
            let prob = mprobit_prob(&eta, self.yidx[i], self.scale, &self.gh_z, &self.gh_w);
            if !(prob > 1e-300 && prob.is_finite()) {
                return f64::NEG_INFINITY;
            }
            ll += self.w[i] * prob.ln();
        }
        ll
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        // Index-space Hessian: differentiate analytic gradient w.r.t. the (J-1) scalar indices
        // eta_j instead of all (J-1)*px parameters -> O(px) speedup on high-dimensional designs!
        let m = self.n_out - 1;
        let p = m * self.px;
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let mut eta = vec![0.0; self.n_out];
        let mut deta = vec![0.0; self.n_out];
        let mut deta_p = vec![0.0; self.n_out];
        let mut deta_m = vec![0.0; self.n_out];
        let mut h_eta = vec![0.0; m * m];
        let non_base: Vec<usize> = (0..self.n_out).filter(|&j| j != self.base_idx).collect();
        let step = 1e-6;
        let inv2h = 0.5 / step;
        let indexes = self.indexes(b);
        // For each pair of equations, the factors of the rows that are not in `neg_h` yet.
        let mut factors = vec![Vec::with_capacity(MPROBIT_ROWS.min(self.n)); m * (m + 1) / 2];

        for i in 0..self.n {
            self.write_eta(i, &indexes, &mut eta);
            let li = self.obs_ll_and_deta_from_eta(self.yidx[i], &eta, &mut deta);
            if !li.is_finite() {
                self.add_products(i - factors[0].len(), &mut factors, &mut neg_h);
                return MlDerivs {
                    ll: f64::NEG_INFINITY,
                    grad,
                    neg_h,
                };
            }
            let wi = self.w[i];
            ll += wi * li;
            for (sa, &ja) in non_base.iter().enumerate() {
                let fa = wi * deta[ja];
                let out = &mut grad[sa * self.px..][..self.px];
                self.x.add_row(i, fa, 1.0, out);
                let orig = eta[ja];
                eta[ja] = orig + step;
                let _ = self.obs_ll_and_deta_from_eta(self.yidx[i], &eta, &mut deta_p);
                eta[ja] = orig - step;
                let _ = self.obs_ll_and_deta_from_eta(self.yidx[i], &eta, &mut deta_m);
                eta[ja] = orig;
                for (sb, &jb) in non_base.iter().enumerate() {
                    h_eta[sb * m + sa] = -(deta_p[jb] - deta_m[jb]) * inv2h;
                }
            }
            let mut pairs = factors.iter_mut();
            for sa in 0..m {
                for (sb, f) in (sa..m).zip(&mut pairs) {
                    f.push(wi * 0.5 * (h_eta[sa * m + sb] + h_eta[sb * m + sa]));
                }
            }
            if factors[0].len() == MPROBIT_ROWS {
                self.add_products(i + 1 - MPROBIT_ROWS, &mut factors, &mut neg_h);
            }
        }
        self.add_products(self.n - factors[0].len(), &mut factors, &mut neg_h);
        for a in 0..p {
            for c in (a + 1)..p {
                neg_h[c * p + a] = neg_h[a * p + c];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Execute `mprobit depvar [indepvars] [if] [in] [weight] [, baseoutcome(#) probitparam intpoints(#) options]`.
pub fn exec_mprobit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_mprobit_inner(session, rest))
}

fn exec_mprobit_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut base_req: Option<f64> = None;
    let mut probitparam = false;
    let mut intpoints = 15usize;
    let mut include_constant = true;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "baseoutcome", 1) {
            let raw = arg.as_deref().unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("baseoutcome({raw}) invalid")))?;
            base_req = Some(v);
        } else if abbrev(&lower, "probitparam", 6) && arg.is_none() {
            probitparam = true;
        } else if abbrev(&lower, "intpoints", 4) {
            let raw = arg.as_deref().unwrap_or("").trim();
            let v: usize = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("intpoints({raw}) invalid")))?;
            if !(2..=64).contains(&v) {
                return Err(SessionError::runtime(
                    198,
                    "intpoints() must be between 2 and 64",
                ));
            }
            intpoints = v;
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if lower == "vce" {
            vce_builder.set_vce(parse_twostep_capable_vce(arg.as_deref().unwrap_or(""))?)?;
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

    MlTolerances::from_command(rest)?;
    if try_replay_multi(session, "mprobit", main_raw, level, display)? {
        return Ok(());
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(ref c)) = vce_opt {
        extra_any.push(c.clone());
    }

    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant,
            extra_numeric: &[],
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

    let w_kind = data.weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(technique.vce(vce_opt, w_kind), w_kind)?;

    // Determine sorted unique outcomes and base outcome (most frequent by default)
    let n = data.sample.n_kept();
    #[derive(Clone, Copy)]
    struct OrdOutcome(f64);
    impl PartialEq for OrdOutcome {
        fn eq(&self, other: &Self) -> bool {
            self.0.total_cmp(&other.0).is_eq()
        }
    }
    impl Eq for OrdOutcome {}
    impl PartialOrd for OrdOutcome {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for OrdOutcome {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&other.0)
        }
    }

    let mut counts: BTreeMap<OrdOutcome, f64> = BTreeMap::new();
    for i in 0..n {
        let yv = data.y[i];
        if !yv.is_finite() || yv.fract() != 0.0 {
            return Err(SessionError::runtime(
                459,
                "mprobit requires integer outcome values",
            ));
        }
        let canon = if yv == 0.0 { 0.0 } else { yv };
        let wi = if w_kind == Some(WeightKind::Frequency) {
            data.w[i]
        } else {
            1.0
        };
        *counts.entry(OrdOutcome(canon)).or_insert(0.0) += wi;
    }
    if counts.len() < 2 {
        return Err(SessionError::runtime(148, "outcome does not vary"));
    }
    let outcomes: Vec<f64> = counts.keys().map(|k| k.0).collect();
    let n_out = outcomes.len();
    let base_idx = if let Some(req) = base_req {
        let req_c = if req == 0.0 { 0.0 } else { req };
        outcomes
            .iter()
            .position(|&v| v.total_cmp(&req_c).is_eq() || (v - req_c).abs() < 1e-12)
            .ok_or_else(|| SessionError::runtime(459, format!("baseoutcome({req}) not found")))?
    } else {
        // Most frequent outcome; tie-break smallest value (BTreeMap order)
        let mut best_i = 0usize;
        let mut best_c = -1.0;
        for (idx, (_, &c)) in counts.iter().enumerate() {
            if c > best_c {
                best_c = c;
                best_i = idx;
            }
        }
        best_i
    };

    let mut yidx = Vec::with_capacity(n);
    for &v in &data.y {
        let vc = if v == 0.0 { 0.0 } else { v };
        let pos = outcomes
            .iter()
            .position(|&o| o.total_cmp(&vc).is_eq())
            .ok_or_else(|| SessionError::runtime(459, "mprobit outcome lookup failed"))?;
        yidx.push(pos);
    }

    let all_rows: Vec<usize> = (0..n).collect();
    let kept_x = screen_collinear(&mut data.expanded, &all_rows, &data.w, false);
    let threads = likelihood_threads(n, session);
    let x = DesignRows::gather_with_threads(&data.expanded, &all_rows, &kept_x, threads);
    let px = kept_x.len();
    let (gh_z, gh_w) = gauss_hermite_normal(intpoints);
    let scale = if probitparam {
        std::f64::consts::SQRT_2
    } else {
        1.0
    };
    let cancel = session.cancel_token().clone();

    let prob = MprobitMl {
        x,
        yidx: &yidx,
        w: &data.w,
        n,
        px,
        n_out,
        base_idx,
        scale,
        gh_z,
        gh_w,
    };
    let p_act = (n_out - 1) * px;
    let fit = maximize_damped(&prob, vec![0.0; p_act], max_iter, &cancel)?;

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
    let (mut v_act, rank_act) = compute_vce_generic(
        &fit.derivs.neg_h,
        &scores,
        &data.w,
        w_kind,
        &vce,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
        n_eff,
        p_act,
    )?;
    // Black-box Stata 19.5: `mprobit, probitparam` scales `e(b)` by `1/sqrt(2)`, while the
    // covariance scaling relative to the direct `ll(sqrt(2) * b)` derivatives is VCE-specific:
    // - `oim`: `V_def / sqrt(2)` -> multiply `V_direct (= V_def / 2)` by `sqrt(2)`
    // - `opg`: `V_def` -> multiply `V_direct (= V_def / 2)` by `2`
    // - `robust` / `cluster`: `V_def / 2` -> already equals `V_direct` (factor `1`)
    if probitparam {
        let v_mult = match &vce {
            VceSpec::Oim | VceSpec::Unadjusted => std::f64::consts::SQRT_2,
            VceSpec::Opg => 2.0,
            VceSpec::Robust | VceSpec::Cluster(_) => 1.0,
            _ => std::f64::consts::SQRT_2,
        };
        if v_mult != 1.0 {
            for v in &mut v_act {
                *v *= v_mult;
            }
        }
    }

    // Build equation names & full stripes (all J equations; base equation columns marked omitted `o.`)
    let eq_names: Vec<String> = outcomes.iter().map(|&v| fmt_value(v)).collect();
    let kx = data.expanded.spec.n_cols();
    let k_total = n_out * kx;
    let mut columns = Vec::with_capacity(k_total);
    let mut act_cols = Vec::with_capacity(p_act);

    for (j, eq) in eq_names.iter().enumerate() {
        let is_base = j == base_idx;
        for (c_idx, col) in data.expanded.spec.columns.iter().enumerate() {
            let mut c = col.clone();
            c.stripe.0 = eq.clone();
            if is_base {
                c.is_omitted = true;
                c.stripe.1 = FittedColumnSpec::format_stripe_term(&c.components, true);
            }
            columns.push(c);
            if !is_base && kept_x.contains(&c_idx) {
                act_cols.push(j * kx + c_idx);
            }
        }
    }
    let (b_full, v_full) = embed(&fit.b, &v_act, &act_cols, k_total);
    let design = crate::estimation::factor::FittedDesignSpec {
        equation: eq_names.first().cloned().unwrap_or_default(),
        columns,
        factor_levels: data.expanded.spec.factor_levels.clone(),
        include_constant,
        aliases: None,
        alias_snapshot: None,
    };
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons_idx: Vec<usize> = act_cols
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_m, p_val) = wald_model_test(
        &b_full,
        &v_full,
        k_total,
        &non_cons_idx,
        p_act,
        clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g)),
    );
    let k_indvars = kept_x
        .iter()
        .filter(|&&c| {
            !matches!(
                data.expanded.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .count();

    let out_mat = StataMatrix::new(
        n_out,
        1,
        (1..=n_out)
            .map(|r| (String::new(), format!("r{r}")))
            .collect(),
        vec![(String::new(), "c1".to_string())],
        outcomes.iter().map(|&v| MatrixCell::Finite(v)).collect(),
    );
    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert("outcomes".to_string(), out_mat);

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "i_base", (base_idx + 1) as f64);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k", p_act as f64);
    put(&mut scalars, "k_out", n_out as f64);
    put(&mut scalars, "k_eq", n_out as f64);
    put(&mut scalars, "k_eq_model", n_out as f64);
    put(&mut scalars, "k_eq_base", (base_idx + 1) as f64);
    put(&mut scalars, "k_dv", 1.0);
    put(&mut scalars, "k_indvars", k_indvars as f64);
    put(&mut scalars, "k_points", intpoints as f64);
    put(
        &mut scalars,
        "probitparam",
        if probitparam { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "baseout", outcomes[base_idx]);
    put(&mut scalars, "ibaseout", (base_idx + 1) as f64);
    put(
        &mut scalars,
        "const",
        if include_constant { 1.0 } else { 0.0 },
    );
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
            ("cmd", "mprobit"),
            ("cmdline", &format!("mprobit {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "mprobit_p"),
            ("title", "Multinomial probit regression"),
            ("outeqs", &eq_names.join(" ")),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            ("opt", "moptimize"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    for (j, eq) in eq_names.iter().enumerate() {
        macros.insert(format!("out{}", j + 1), eq.clone());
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
        cmd: "mprobit".to_string(),
        depvar: data.depvar,
        title: "Multinomial probit regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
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
    res.publish_owned_with_display(session, level, display)
}

// ---------------------------------------------------------------------------------------------
// 6. clogit — Conditional fixed-effects logistic regression (exact Krailo-Pike / Howard DP)
// ---------------------------------------------------------------------------------------------

/// One informative stratum/group for conditional logit (`0 < d_g < n_g`).
pub(crate) struct ClogitGroup {
    pub rows: Vec<usize>,
    pub d: usize,
    pub weight: f64,
}

/// Where Stata starts `clogit` and `xtlogit, fe`: the coefficients of a logistic regression of `y`
/// on the `fitted` ones of `columns` and a constant that ignores the groups. As in `logit`, a column
/// that predicts the outcome perfectly is left out together with the rows it predicts, even if it is
/// not fitted, like the base level of a factor. Then columns may be collinear in the other rows. The
/// ones left out get a zero, and so do all of them if there is nothing to fit.
///
/// The iterations are not those of `logit`. Observed black-box (`iterate(0)` shows the start): Newton
/// steps from the constant alone, halved while they lose likelihood, with every index held within
/// 18 of zero and the rows whose outcome is then certain left out. They stop once every coefficient
/// moves by less than `1e-4 (|b| + 1e-3)`, after 20, or where no part of a step gains.
fn pooled_logit(
    columns: &[&[f64]],
    fitted: &[usize],
    y: &[bool],
    w: &[f64],
    off: &[f64],
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Vec<f64>, SessionError> {
    let mut start = vec![0.0; fitted.len()];
    let mut alive: Vec<bool> = w.iter().map(|w| *w != 0.0).collect();
    let mut screened: Vec<usize> = (0..columns.len()).collect();
    loop {
        let before = screened.len();
        let mut failed = false;
        screened.retain(|&j| match screen_column_float32(columns[j], y, &alive) {
            Ok(None) => true,
            Ok(Some((value, _))) => {
                for (alive, x) in alive.iter_mut().zip(columns[j]) {
                    *alive &= f64::from(*x as f32) == value;
                }
                false
            }
            Err(_) => {
                failed = true;
                true
            }
        });
        if failed {
            return Ok(start);
        }
        if screened.len() == before {
            break;
        }
    }

    let rows: Vec<usize> = (0..y.len()).filter(|&i| alive[i]).collect();
    // The positions in `fitted` of the coefficients to estimate, and their columns
    let mut slots: Vec<usize> = (0..fitted.len())
        .filter(|&slot| screened.binary_search(&fitted[slot]).is_ok())
        .collect();
    if screened.len() < columns.len() {
        let left: Vec<&[f64]> = slots.iter().map(|&slot| columns[fitted[slot]]).collect();
        let (n, tol) = (rows.len(), COLLINEAR_TOL);
        let (rows, w) = (Some(&rows[..]), Some(w));
        let independent =
            screen_collinear_sequential(&left, n, rows, w, true, false, tol, threads, cancel)?;
        slots = independent.kept_slots.iter().map(|&j| slots[j]).collect();
    }
    let (mut total, mut ones, mut offsets) = (0.0, 0.0, 0.0);
    for &i in &rows {
        total += w[i];
        ones += if y[i] { w[i] } else { 0.0 };
        offsets += w[i] * off[i];
    }
    let q = slots.len() + 1;
    let mut b = vec![0.0; q];
    // The constant is the last coefficient.
    b[q - 1] = f64::ln(ones / (total - ones)) - offsets / total;
    if !b[q - 1].is_finite() {
        return Ok(start);
    }
    let data = PooledRows {
        columns: slots.iter().map(|&slot| columns[fitted[slot]]).collect(),
        rows: &rows,
        y,
        w,
        off,
        threads,
    };
    let dense = data.is_dense();
    let mut parts = vec![0.0; rows.len()];
    let (mut etas, mut next_etas) = (parts.clone(), parts.clone());
    let mut ll = data.evaluate(&b, &mut etas, &mut parts);
    for _ in 0..20 {
        cancel.check()?;
        let (score, information) = if dense {
            data.derivatives(&etas, &mut parts)
        } else {
            data.plain_derivatives(&etas)
        };
        let information = unpack_upper(&information, q);
        let inverse =
            invert_sym(&information, q).unwrap_or_else(|| sym_invsym_pivoted(&information, q).0);
        let step = mat_vec(&inverse, &score, q);
        let along =
            |scale: f64| -> Vec<f64> { b.iter().zip(&step).map(|(b, s)| b + scale * s).collect() };
        let mut moves = step.iter().zip(&b);
        if moves.all(|(s, b)| s.abs() < 1e-4 * (b.abs() + 1e-3)) {
            b = along(1.0);
            break;
        }
        let gains = (0..60).find_map(|halvings| {
            let next = along(0.5f64.powi(halvings));
            let next_ll = data.evaluate(&next, &mut next_etas, &mut parts);
            (next_ll >= ll).then_some((next, next_ll))
        });
        match gains {
            Some(next) => (b, ll) = next,
            None => break,
        }
        std::mem::swap(&mut etas, &mut next_etas);
    }
    slots.iter().zip(b).for_each(|(&slot, v)| start[slot] = v);
    Ok(start)
}

/// The indexes of [`pooled_logit`] are held within this distance of zero.
const POOLED_LIMIT: f64 = 18.0;

/// Rows that one task of [`PooledRows`] takes.
const POOLED_TASK: usize = 4_096;

/// The data of [`pooled_logit`], and the threads that may work on it. The numbers of each row are
/// computed in any order. Every sum adds them in the order of the rows.
struct PooledRows<'a> {
    columns: Vec<&'a [f64]>,
    rows: &'a [usize],
    y: &'a [bool],
    w: &'a [f64],
    off: &'a [f64],
    threads: usize,
}

impl PooledRows<'_> {
    /// Few rows are not worth the start of the threads.
    fn threads(&self) -> usize {
        if self.rows.len() < 4 * POOLED_TASK {
            1
        } else {
            self.threads
        }
    }

    /// Whether [`Self::derivatives`] is faster than [`Self::plain_derivatives`], which leaves out
    /// the products of zeros. With many dummies, that is nearly all of them.
    fn is_dense(&self) -> bool {
        const SAMPLE: usize = 4_096;
        let q = self.columns.len() + 1;
        let step = self.rows.len().div_ceil(SAMPLE).max(1);
        let sample = || self.rows.iter().step_by(step);
        let (mut all, mut filled) = (0, 0);
        for (a, column) in self.columns.iter().enumerate() {
            // Row `a` of the triangle has so many cells.
            let cells = (q - a) as u64;
            all += cells * sample().len() as u64;
            filled += cells * sample().filter(|&&i| column[i] != 0.0).count() as u64;
        }
        2 * filled >= all || filled * self.threads() as u64 >= 2 * all
    }

    /// The log likelihood at `b`. Writes the index of each row, and its part of the sum.
    fn evaluate(&self, b: &[f64], etas: &mut [f64], parts: &mut [f64]) -> f64 {
        const BLOCK: usize = 256;
        let (b, constant) = b.split_at(self.columns.len());
        let tasks = self.rows.chunks(POOLED_TASK);
        let tasks = tasks.zip(
            etas.chunks_mut(POOLED_TASK)
                .zip(parts.chunks_mut(POOLED_TASK)),
        );
        for_each_task(self.threads(), tasks.collect(), |(rows, (etas, parts))| {
            let blocks = etas.chunks_mut(BLOCK).zip(parts.chunks_mut(BLOCK));
            for (rows, (etas, parts)) in rows.chunks(BLOCK).zip(blocks) {
                for (eta, &i) in etas.iter_mut().zip(rows) {
                    *eta = self.off[i] + constant[0];
                }
                for (x, b) in self.columns.iter().zip(b) {
                    for (eta, &i) in etas.iter_mut().zip(rows) {
                        *eta += x[i] * b;
                    }
                }
                for eta in &mut *etas {
                    *eta = eta.clamp(-POOLED_LIMIT, POOLED_LIMIT);
                }
                parts.copy_from_slice(etas);
                vmath::exp(parts);
                vmath::ln_1p(parts);
                for ((part, eta), &i) in parts.iter_mut().zip(&*etas).zip(rows) {
                    let chosen = if self.y[i] { *eta } else { 0.0 };
                    *part = self.w[i] * (chosen - *part);
                }
            }
        });
        parts.iter().fold(0.0, |ll, part| ll + part)
    }

    /// The score and the upper triangle of the information by rows, where the rows have the indexes
    /// `etas`. `residuals` is room for a number per row.
    fn derivatives(&self, etas: &[f64], residuals: &mut [f64]) -> (Vec<f64>, Vec<f64>) {
        const BLOCK: usize = 64;
        let n = self.rows.len();
        let mut weights = vec![0.0; n];
        let tasks = residuals.chunks_mut(POOLED_TASK);
        let tasks = tasks.zip(weights.chunks_mut(POOLED_TASK)).enumerate();
        for_each_task(
            self.threads(),
            tasks.collect(),
            |(at, (residuals, weights))| {
                let first = at * POOLED_TASK;
                let etas = &etas[first..][..weights.len()];
                // A row whose outcome is certain counts nothing.
                let certain = |i: usize, eta: f64| {
                    eta == if self.y[i] {
                        POOLED_LIMIT
                    } else {
                        -POOLED_LIMIT
                    }
                };
                weights.iter_mut().zip(etas).for_each(|(e, eta)| *e = -eta);
                vmath::exp(weights);
                let cells = residuals.iter_mut().zip(weights).zip(etas);
                for (((residual, weight), &eta), &i) in cells.zip(&self.rows[first..]) {
                    let mu = 1.0 / (1.0 + *weight);
                    (*residual, *weight) = if certain(i, eta) {
                        (0.0, 0.0)
                    } else {
                        let w = self.w[i];
                        (w * (f64::from(self.y[i]) - mu), w * mu * (1.0 - mu))
                    };
                }
            },
        );

        // The last column is the constant. It makes the score a row of cells like the others.
        let q = self.columns.len() + 1;
        let width = q.div_ceil(SIDE);
        let mut cells = Vec::new();
        for tile in 0..width {
            let rows = (0..q.min(SIDE * (tile + 1))).map(|a| (1, a));
            cells.extend(rows.chain([(0, q - 1)]).map(|(f, a)| CrossCells {
                f,
                a,
                tile,
                sums: [0.0; SIDE],
            }));
        }
        let per_task = cells.len().div_ceil(self.threads()).next_multiple_of(4);
        for_each_task(
            self.threads(),
            cells.chunks_mut(per_task).collect(),
            |cells| {
                let needed = |tile: usize| {
                    let own = |cell: &CrossCells| cell.tile == tile || cell.a / SIDE == tile;
                    cells.iter().any(own)
                };
                let needed: Vec<usize> = (0..width).filter(|&tile| needed(tile)).collect();
                let mut x = vec![[0.0; SIDE]; BLOCK * width];
                for (at, rows) in self.rows.chunks(BLOCK).enumerate() {
                    for &tile in &needed {
                        for c in SIDE * tile..q.min(SIDE * (tile + 1)) {
                            let to = x[tile..]
                                .iter_mut()
                                .step_by(width)
                                .map(|x| &mut x[c % SIDE]);
                            match self.columns.get(c) {
                                Some(column) => to.zip(rows).for_each(|(to, &i)| *to = column[i]),
                                None => to.for_each(|to| *to = 1.0),
                            }
                        }
                    }
                    let here = at * BLOCK..at * BLOCK + rows.len();
                    let f = [&residuals[here.clone()], &weights[here]];
                    add_cross_products(cells, &x[..rows.len() * width], width, &f);
                }
            },
        );
        if cells
            .iter()
            .any(|cell| cell.sums.iter().any(|v| !v.is_finite()))
        {
            return self.plain_derivatives(etas);
        }
        let mut score = vec![0.0; q];
        let mut information = vec![0.0; q * (q + 1) / 2];
        for CrossCells { f, a, tile, sums } in cells {
            for (c, sum) in (SIDE * tile..q).zip(sums) {
                if f == 0 {
                    score[c] = sum;
                } else if c >= a {
                    information[a * (2 * q - a + 1) / 2 + c - a] = sum;
                }
            }
        }
        (score, information)
    }

    /// [`Self::derivatives`], one row after the other. Zeros are left out here, which is faster if
    /// there are many, and matters if a product of regressors is not finite.
    fn plain_derivatives(&self, etas: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let q = self.columns.len() + 1;
        let mut z = vec![1.0; q];
        let mut score = vec![0.0; q];
        let mut information = vec![0.0; q * (q + 1) / 2];
        for (&i, &eta) in self.rows.iter().zip(etas) {
            if eta
                == if self.y[i] {
                    POOLED_LIMIT
                } else {
                    -POOLED_LIMIT
                }
            {
                continue;
            }
            let mu = 1.0 / (1.0 + (-eta).exp());
            let residual = self.w[i] * (f64::from(self.y[i]) - mu);
            let values = self.columns.iter().map(|column| column[i]);
            z.iter_mut().zip(values).for_each(|(z, x)| *z = x);
            let cells = score.iter_mut().zip(&z);
            cells.for_each(|(s, z)| *s += residual * z);
            add_outer_product(&mut information, &z, self.w[i] * mu * (1.0 - mu));
        }
        (score, information)
    }
}

/// What `ml` returns for a fit that `failed` without `iterate()`. Its results stay behind.
pub(crate) fn not_converged(failed: bool) -> Result<(), SessionError> {
    if failed {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(())
}

/// When `ml` stops (`help maximize`): the relative change in the coefficients or in the log
/// likelihood is small, and so is the gradient scaled by the information, `g I^-1 g'`.
pub(crate) struct MlTolerances {
    pub(crate) coefficients: f64,
    pub(crate) likelihood: f64,
    pub(crate) scaled_gradient: f64,
}

impl MlTolerances {
    pub(crate) const DEFAULT: Self = Self {
        coefficients: 1e-6,
        likelihood: 1e-7,
        scaled_gradient: 1e-5,
    };

    pub(crate) fn from_command(rest: &str) -> Result<Self, SessionError> {
        Self::from_options(split_options(rest).1)
    }

    /// With tolerances close to rounding the last digits of a fit decide on its number of steps, so
    /// these have to be the ones of all cells.
    pub(crate) fn reject_blocks_if_tight(&self) {
        let of_default = [
            (self.coefficients, Self::DEFAULT.coefficients),
            (self.likelihood, Self::DEFAULT.likelihood),
            (self.scaled_gradient, Self::DEFAULT.scaled_gradient),
        ];
        if of_default
            .iter()
            .any(|(own, default)| *own < 1e-2 * default)
        {
            reject_blocks();
        }
    }

    /// `tolerance()`, `ltolerance()`, and `nrtolerance()`. `-1` asks for the default, and no other
    /// negative number is valid (black-box Stata 19.5).
    pub(crate) fn from_options(options: &str) -> Result<Self, SessionError> {
        Self::read(options, false)
    }

    /// [`Self::from_options`] for `ologit`, `oprobit` and `mlogit`, where Stata ignores `tolerance()`
    /// and `ltolerance()` without a number.
    pub(crate) fn from_options_or_empty(options: &str) -> Result<Self, SessionError> {
        Self::read(options, true)
    }

    fn read(options: &str, may_be_empty: bool) -> Result<Self, SessionError> {
        let Self {
            coefficients,
            likelihood,
            scaled_gradient,
        } = Self::DEFAULT;
        let mut values = [coefficients, likelihood, scaled_gradient];
        let mut seen = [false; 3];
        for OptionToken { name, arg, .. } in split_option_tokens(options) {
            let lower = name.to_ascii_lowercase();
            let names = [("tolerance", 3), ("ltolerance", 4), ("nrtolerance", 5)];
            let Some(which) = names.iter().position(|(n, min)| abbrev(&lower, n, *min)) else {
                continue;
            };
            let empty = arg.as_deref().is_some_and(|a| a.trim().is_empty());
            if may_be_empty && empty && which < 2 {
                continue;
            }
            let value = arg
                .and_then(|a| parse_stata_float(&a))
                .filter(|_| !std::mem::replace(&mut seen[which], true))
                .ok_or_else(|| {
                    SessionError::syntax(format!("{name}() requires one number, given only once"))
                })?;
            if value >= 0.0 {
                values[which] = value;
            } else if value != -1.0 {
                let message = "invalid numlist has elements outside of allowed range";
                return Err(SessionError::runtime(125, message));
            }
        }
        let [coefficients, likelihood, scaled_gradient] = values;
        Ok(Self {
            coefficients,
            likelihood,
            scaled_gradient,
        })
    }
}

/// Maximizes the log likelihood from `b` along the path of Stata's `ml`, observed black-box
/// with `iterate()`. The result is the first iterate that meets `tolerances`, so a coefficient
/// without a finite maximum also stops where Stata's does.
///
/// `rounds_flat`: Stata's score is zero where the likelihood is flat to all digits.
pub(crate) fn maximize_along_ml(
    problem: &dyn MlProblem,
    mut b: Vec<f64>,
    max_iter: usize,
    tolerances: &MlTolerances,
    rounds_flat: bool,
    cancel: &crate::session::CancelToken,
) -> Result<MlFit, SessionError> {
    let p = problem.dim();
    let mut derivs = problem.derivs(&b);
    if p > 0 && !derivs.ll.is_finite() {
        return Err(SessionError::runtime(1400, "initial values not feasible"));
    }
    let mut direction = ml_direction(&derivs, p);
    // The relative gain that a step aims at where the likelihood is not concave
    let mut aim = 0.01;
    let mut iterations = 0;
    let mut converged = p == 0;
    while !converged && iterations < max_iter {
        cancel.check()?;
        let (length, increment) = if direction.concave {
            (1.0, 0.125)
        } else {
            let length = aim * derivs.ll.abs() / direction.slope;
            (length, length)
        };
        let search = line_search(problem, &b, &direction.step, derivs.ll, length, increment);
        let Some((next, halved)) = search else {
            iterations = max_iter;
            break;
        };
        let previous = std::mem::replace(&mut derivs, problem.derivs(&next));
        let gained = derivs.ll - previous.ll;
        if rounds_flat && !direction.concave && gained <= 1e-12 * previous.ll.abs().max(1.0) {
            // The likelihood is flat to all digits. In sums over several choices, Stata's score
            // rounds to zero there, and nothing moves until `iterate()`.
            (derivs, iterations) = (previous, max_iter);
            break;
        }
        direction = ml_direction(&derivs, p);
        iterations += 1;
        let moved = next
            .iter()
            .zip(&b)
            .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
            .fold(0.0, f64::max);
        if iterations > 1 && gained > 0.0 {
            aim = (0.1 * gained / previous.ll.abs()).min(0.01);
        }
        converged = direction.concave
            && direction.slope < tolerances.scaled_gradient
            && (moved <= tolerances.coefficients
                || gained.max(0.0) / (previous.ll.abs() + 1.0) <= tolerances.likelihood);
        if !converged && gained <= 0.0 && (halved || moved == 0.0) {
            // No part of the step gains, and Stata repeats it until `iterate()`.
            iterations = max_iter;
        }
        b = next;
    }
    Ok(MlFit {
        b,
        derivs,
        converged,
        iterations,
    })
}

/// The iterations that `ml` makes without `iterate()`.
const ML_ITERATIONS: usize = 300;

/// Those of `wanted` with a positive pivot, in ascending order, when the symmetric matrix `v` is swept
/// by `others` and then by the largest pivot left among `wanted`.
fn pivots_after(v: &[f64], p: usize, others: &[usize], mut wanted: Vec<usize>) -> Vec<usize> {
    let mut left = v.to_vec();
    let mut kept = Vec::new();
    for at in 0..p {
        let k = others.get(at).copied().unwrap_or_else(|| {
            let size = |&a: &usize| left[a * p + a];
            let largest = (1..wanted.len()).fold(0, |best, a| {
                if size(&wanted[a]) > size(&wanted[best]) {
                    a
                } else {
                    best
                }
            });
            wanted.remove(largest)
        });
        let pivot = left[k * p + k];
        if pivot.is_nan() || pivot <= 1e-19_f64.max(1e-9 * v[k * p + k]) {
            continue;
        }
        if at >= others.len() {
            kept.push(k);
        }
        let row = left[k * p..(k + 1) * p].to_vec();
        for a in 0..p {
            let share = row[a] / pivot;
            for (cell, by) in left[a * p..(a + 1) * p].iter_mut().zip(&row) {
                *cell -= share * by;
            }
        }
    }
    kept.sort_unstable();
    kept
}

/// How far a step of the coefficients moves the linear predictor of any row.
type Reach<'a> = dyn Fn(&[f64]) -> f64 + 'a;

/// How `ml` was called, for [`or_from_elsewhere`].
pub(crate) struct MlCall<'a> {
    pub(crate) max_iter: usize,
    pub(crate) tolerances: &'a MlTolerances,
    pub(crate) cancel: &'a crate::session::CancelToken,
    /// With it, a maximum is taken below a likelihood that rises without an end elsewhere.
    pub(crate) reach: Option<&'a Reach<'a>>,
}

/// `fit`, or a higher maximum that the damped optimizer leads to from `start`.
///
/// Stata's path can run away to a correlation of 1, or stop where the likelihood is as good as flat.
/// So a fit is only taken as it is if it converged where the information is positive definite, more
/// than a bit above `simpler`, the likelihood of a model that it contains, and not `far` out. The
/// damped optimizer only gives another start: `ml` goes on from there with its own test of concavity
/// and the tolerances of the command. A fit with a higher likelihood elsewhere is no maximum, so it
/// is not returned, even if `ml` does not converge from there.
///
/// Where the likelihood rises towards a limit without an end, it becomes so flat that the tolerances
/// are met, but there the next step is as long as the one before. At a maximum it is tiny. With
/// `reach`, such a point gives way to any maximum that the damped optimizer finds.
pub(crate) fn or_from_elsewhere(
    problem: &dyn MlProblem,
    fit: MlFit,
    simpler: f64,
    far: bool,
    start: impl FnOnce() -> Vec<f64>,
    call: &MlCall,
) -> Result<MlFit, SessionError> {
    let MlCall {
        max_iter,
        tolerances,
        cancel,
        reach,
    } = *call;
    let is_settled = |MlFit { derivs, b, .. }: &MlFit| {
        reach.is_none_or(|reach| {
            let inverse = invert_sym(&derivs.neg_h, b.len());
            inverse.is_some_and(|inverse| reach(&mat_vec(&inverse, &derivs.grad, b.len())) < 0.5)
        })
    };
    let enough = simpler + 1e-3 * simpler.abs().min(1.0);
    let is_inner = |fit: &MlFit| {
        let is_sound = fit.converged && lowest_curvature(&fit.derivs.neg_h) > 1e-9;
        is_sound && fit.derivs.ll > enough && is_settled(fit)
    };
    let stopped = !fit.converged && max_iter < ML_ITERATIONS;
    if stopped || !far && is_inner(&fit) {
        return Ok(fit);
    }
    let start = start();
    if !problem.loglik(&start).is_finite() {
        return Ok(fit);
    }
    let near = maximize_damped(problem, start, ML_ITERATIONS, cancel)?;
    let rounding = 1e-9 * fit.derivs.ll.abs().max(1.0);
    let higher = near.derivs.ll > fit.derivs.ll + 1e3 * rounding;
    let is_lower = near.derivs.ll < fit.derivs.ll - rounding;
    if reach.is_some() && is_inner(&fit) && !is_inner(&near) {
        return Ok(fit);
    }
    let is_endless = reach.is_some() && !(fit.converged && is_settled(&fit));
    let takes_near = is_endless && is_inner(&near);
    if !takes_near && (fit.converged && !higher || is_lower) {
        return Ok(fit);
    }
    let on = maximize_along_ml(problem, near.b.clone(), max_iter, tolerances, false, cancel)?;
    if on.converged && on.derivs.ll >= near.derivs.ll - rounding {
        return Ok(on);
    }
    // At the end of a flat ridge the information is singular to all digits, but not indefinite.
    let default = MlTolerances::DEFAULT;
    let as_strict = tolerances.coefficients < default.coefficients
        || tolerances.likelihood < default.likelihood
        || tolerances.scaled_gradient < default.scaled_gradient;
    let at_edge = near.converged && lowest_curvature(&near.derivs.neg_h) > -1e-9;
    Ok(if at_edge && !as_strict {
        near
    } else if higher {
        on
    } else {
        fit
    })
}

/// The smallest eigenvalue of the information after scaling its diagonal to 1.
fn lowest_curvature(information: &[f64]) -> f64 {
    let p = information.len().isqrt();
    let scale: Vec<f64> = (0..p).map(|a| information[a * (p + 1)].sqrt()).collect();
    if !scale.iter().all(|s| s.is_finite() && *s > 0.0) {
        return f64::NEG_INFINITY;
    }
    let scaled: Vec<f64> = (0..p * p)
        .map(|at| information[at] / scale[at / p] / scale[at % p])
        .collect();
    sym_eigen(&scaled, p).0.into_iter().fold(1.0, f64::min)
}

/// The next iterate from `b`, where the log likelihood is `ll`: `length` times `step`. If that
/// loses likelihood, it is halved until it gains, which the second value reports. If it does not
/// lose, it grows by `increment`, by twice that, and so on, while the likelihood increases.
fn line_search(
    problem: &dyn MlProblem,
    b: &[f64],
    step: &[f64],
    ll: f64,
    mut length: f64,
    mut increment: f64,
) -> Option<(Vec<f64>, bool)> {
    let along = |length: f64| {
        let b: Vec<f64> = b.iter().zip(step).map(|(b, s)| b + length * s).collect();
        let ll = problem.loglik(&b);
        (b, ll)
    };
    let floor = ll - 1e-12 * ll.abs().max(1.0);
    let (halvings, (mut next, mut best)) = (0..=60).find_map(|halvings| {
        let (next, next_ll) = along(length * 0.5f64.powi(halvings));
        // A part of the step that ends as high as `b`, but behind the maximum, is still too long.
        let gains = if halvings == 0 {
            next_ll >= floor
        } else {
            next_ll > ll
        };
        (next_ll.is_finite() && gains).then_some((halvings, (next, next_ll)))
    })?;
    if halvings > 0 {
        return Some((next, true));
    }
    // Next to the maximum the sums differ by rounding only, which is no reason to go on.
    let rounding = 1e-14 * ll.abs();
    loop {
        length += increment;
        let (b, ll) = along(length);
        if !(ll.is_finite() && ll > best + rounding) {
            break;
        }
        (next, best) = (b, ll);
        increment *= 2.0;
    }
    Some((next, false))
}

/// A step of Stata's `ml`.
struct MlDirection {
    step: Vec<f64>,
    /// The product of the step and the gradient
    slope: f64,
    /// Whether the likelihood is concave, which makes this the Newton step
    concave: bool,
}

/// The direction in which `ml` goes on from `derivs`. Where `invsym()` does not find the information
/// positive definite, its diagonal grows by `1.1 |d|`, then `2.2 |d|`, `4.4 |d|`, ... until it does
/// (black-box Stata 19.5, `m-marquardt`). A coefficient without any information stays where it is.
fn ml_direction(derivs: &MlDerivs, p: usize) -> MlDirection {
    let mut information = derivs.neg_h.clone();
    let informed = (0..p).filter(|a| information[a * (p + 1)] != 0.0).count();
    let (mut inverse, mut rank) = sym_invsym_pivoted(&information, p);
    let concave = rank >= informed;
    let mut growth = 1.1;
    while rank < informed && growth < 1e12 {
        for a in 0..p {
            let d = &mut information[a * (p + 1)];
            *d += growth * d.abs();
        }
        growth *= 2.0;
        (inverse, rank) = sym_invsym_pivoted(&information, p);
    }
    let step = mat_vec(&inverse, &derivs.grad, p);
    let slope = step.iter().zip(&derivs.grad).map(|(s, g)| s * g).sum();
    MlDirection {
        step,
        slope,
        concave,
    }
}

pub(crate) struct ClogitMl<'a> {
    pub x: &'a [f64],
    pub y: &'a [bool],
    pub off: &'a [f64],
    pub groups: &'a [ClogitGroup],
    pub p: usize,
    /// The columns of `x` that matter in each group, if they are few
    pub columns: Option<PanelColumns>,
    weights: Vec<f64>,
    threads: usize,
    /// All groups, in blocks, and how those of a block are computed side by side
    blocks: Vec<ClogitBlock>,
    batches: Vec<ClogitBatch>,
    /// The most numbers that the parts of a block have
    numbers: usize,
    /// About how long the rows, the values, and the derivatives of all groups take: a unit is one
    /// step of the recursion for one number
    cost: [u64; 3],
}

/// About as many numbers as a block has at most, half a megabyte.
const BLOCK_NUMBERS: usize = 1 << 16;

/// Consecutive groups that one thread computes.
struct ClogitBlock {
    groups: Range<usize>,
    batches: Range<usize>,
}

/// The first `len` of these groups run side by side.
struct ClogitBatch {
    groups: [u32; LANES],
    len: usize,
    /// How many more times they run one after the other, because most of them had to be computed
    /// again on their own. The results are the same.
    apart: AtomicU8,
}

/// The parts of consecutive groups as [`Evaluation::write_parts`] writes them, and where each starts.
#[derive(Default)]
struct ClogitParts {
    groups: Range<usize>,
    at: Vec<usize>,
    values: Vec<f64>,
    work: Work,
}

impl ClogitParts {
    /// How many groups there are before the first one without a likelihood.
    fn feasible(&self) -> usize {
        let mut parts = self.at.iter().map(|&at| self.values[at]);
        let infeasible = parts.position(|part| part == f64::NEG_INFINITY);
        infeasible.unwrap_or(self.at.len())
    }
}

/// The shape of a group, or the one that all groups of a batch fit into.
#[derive(Clone, Copy, Default)]
struct BatchShape {
    p: usize,
    d: usize,
    others: usize,
    /// About how many columns of a row are not zero after the likeliest row is taken off, for one
    /// group with one choice. Only then, a group on its own leaves out the products of zeros.
    filled: usize,
}

impl BatchShape {
    fn with(self, group: &Member<'_>, p: usize) -> Self {
        Self {
            p: self.p.max(p),
            d: self.d.max(group.d),
            others: self.others.max(group.rows.len() - group.d),
            filled: self.filled,
        }
    }

    /// How many times the recursion goes from one sum over sets to the next.
    fn steps(self) -> u64 {
        let sizes = if self.d == 1 { 1 } else { self.d + 1 };
        sizes as u64 * (self.others + 1) as u64
    }

    fn width(self) -> u64 {
        part_width(self.p, DpOrder::Hessian) as u64
    }

    fn cost(self) -> u64 {
        self.steps() * self.width()
    }

    /// About how long one group takes on its own. This and the time of a batch have the same unit,
    /// and come from the test `times` of `choice_sets`: a batch takes as long as one group with few
    /// columns, and more than two with many, where one group fills the vectors as well.
    fn alone(self) -> u64 {
        let width = match self.d {
            1 => (1 + self.p + self.filled.min(self.p) * (self.p + 1) / 2) as u64,
            _ => self.width(),
        };
        self.steps() * (225 + 5 * width)
    }

    fn side_by_side(self) -> u64 {
        self.steps() * (200 + 12 * self.width())
    }

    /// Whether the sums of a batch stay in the cache of a processor. From about a megabyte on, a
    /// batch is much slower than its groups one after the other.
    fn fits(self) -> bool {
        const MOST_BYTES: u64 = 1 << 19;
        (self.d as u64 + 2) * self.width() * (LANES * size_of::<f64>()) as u64 <= MOST_BYTES
    }
}

impl<'a> ClogitMl<'a> {
    pub(crate) fn new(
        x: &'a [f64],
        y: &'a [bool],
        off: &'a [f64],
        groups: &'a [ClogitGroup],
        p: usize,
        threads: usize,
    ) -> Self {
        // Without such an offset no index is -0.0, whatever zeros are added to it. The order of
        // the indices tells the two zeros apart.
        let columns = if off.iter().any(|v| *v == 0.0 && v.is_sign_negative()) {
            None
        } else {
            let rows = groups.iter().map(|group| &group.rows[..]);
            PanelColumns::of(&DesignRows::of(x, y.len(), p, threads), p, rows)
        };
        let mut model = Self {
            x,
            y,
            off,
            groups,
            p,
            columns,
            weights: groups.iter().map(|group| group.weight).collect(),
            threads,
            blocks: Vec::new(),
            batches: Vec::new(),
            numbers: 0,
            cost: [0; 3],
        };
        model.plan();
        model
    }

    fn member<'b>(&'b self, g: usize, columns: Option<&'b PanelColumns>) -> Member<'b> {
        let ClogitGroup { rows, d, .. } = &self.groups[g];
        let own = columns.map(|columns| columns.panel(g));
        Member {
            rows,
            d: *d,
            cols: own.map(|(cols, _)| cols),
            x: own.map_or(self.x, |(_, x)| x),
        }
    }

    /// About how many of the `p` columns of a row of the group `g` are not zero after another row is
    /// taken off: twice as many as before, because the values that are not zero are in other places.
    fn filled_columns(&self, g: usize, columns: Option<&PanelColumns>, p: usize) -> usize {
        let Member { rows, cols, x, .. } = self.member(g, columns);
        let row = |at: usize| match cols {
            Some(_) => &x[at * p..][..p],
            None => &x[rows[at] * p..][..p],
        };
        let filled = |at: usize| row(at).iter().filter(|x| **x != 0.0).count();
        // Some of the rows are enough.
        let sample = || (0..rows.len()).step_by(rows.len().div_ceil(8));
        2 * sample().map(filled).sum::<usize>().div_ceil(sample().len())
    }

    /// Shares out the groups to blocks and batches. No result depends on how.
    fn plan(&mut self) {
        /// A task should take longer than the start of the threads, and a block should not hold up
        /// an interruption.
        const COSTS: (u64, u64) = (100_000, 8_000_000);
        let columns = self.columns.as_ref();
        let own = |g: usize| columns.map_or(self.p, |columns| columns.panel(g).0.len());
        let shape = |g: usize| BatchShape::default().with(&self.member(g, columns), own(g));
        // With few columns, it is not worth it to count.
        let filled = |g: usize| match own(g) {
            p if p >= 8 && self.groups[g].d == 1 => self.filled_columns(g, columns, p),
            p => p,
        };
        let row_cost = |g: usize| self.groups[g].rows.len() as u64 * (50 + 2 * own(g) as u64);
        let mut cost = [0; 3];
        for g in 0..self.groups.len() {
            cost[0] += row_cost(g);
            cost[1] += self.member(g, None).steps();
            cost[2] += shape(g).cost();
        }

        let target = (cost[0] + cost[2]) / (8 * self.threads.max(1) as u64);
        let target = target.clamp(COSTS.0, COSTS.1);
        let (mut blocks, mut batches) = (Vec::new(), Vec::new());
        let (mut start, mut block_cost, mut numbers) = (0, 0, 0);
        let mut order: Vec<u32> = Vec::new();
        let mut most_numbers = 0;
        for g in 0..self.groups.len() {
            block_cost += row_cost(g) + shape(g).cost();
            numbers += part_width(own(g), DpOrder::Hessian);
            let next = g + 1;
            let last = next == self.groups.len();
            // Whether the next group finds a place in a batch that is not full
            let beside = !last
                && !(next - start).is_multiple_of(LANES)
                && self.member(g, None).joins(&self.member(next, None));
            if !last && (beside || block_cost < target && numbers < BLOCK_NUMBERS) {
                continue;
            }
            let first_batch = batches.len();
            order.clear();
            order.extend(start as u32..next as u32);
            let key = |g: u32| {
                let group = &self.groups[g as usize];
                (own(g as usize), group.d, group.rows.len())
            };
            if !order.iter().all(|&g| key(g) == key(start as u32)) {
                order.sort_by_key(|&g| key(g));
            }
            let mut left = &order[..];
            while let Some((&first, _)) = left.split_first() {
                // As many groups as save the most time
                let (mut len, mut most_saved) = (1, 0);
                let mut together = shape(first as usize);
                let alone_with = |shape: BatchShape, g: usize| {
                    let filled = filled(g);
                    BatchShape { filled, ..shape }.alone()
                };
                let mut alone = alone_with(together, first as usize);
                for (at, &other) in left.iter().enumerate().take(LANES).skip(1) {
                    let other = other as usize;
                    let member = self.member(other, None);
                    if !self.member(first as usize, None).joins(&member) {
                        break;
                    }
                    together = together.with(&member, own(other));
                    alone += alone_with(shape(other), other);
                    let saved = alone.saturating_sub(together.side_by_side());
                    if saved > most_saved && together.fits() {
                        (len, most_saved) = (at + 1, saved);
                    }
                }
                batches.push(ClogitBatch {
                    groups: std::array::from_fn(|l| left[l.min(len - 1)]),
                    len,
                    apart: AtomicU8::new(0),
                });
                left = &left[len..];
            }
            blocks.push(ClogitBlock {
                groups: start..next,
                batches: first_batch..batches.len(),
            });
            most_numbers = most_numbers.max(numbers);
            (start, block_cost, numbers) = (next, 0, 0);
        }
        (self.blocks, self.batches, self.cost) = (blocks, batches, cost);
        self.numbers = most_numbers;
    }

    /// Calls `add` with the parts of all groups at `b`, in the order of the groups, until it returns
    /// `false`. It also gets the number of threads that are worth it.
    fn for_each_parts(
        &self,
        b: &[f64],
        order: DpOrder,
        mut add: impl FnMut(&[ClogitParts], Option<&PanelColumns>, usize) -> bool,
    ) {
        /// The least cost of all groups for several threads, and of a task.
        const WORTH: (u64, u64) = (1_000_000, 100_000);
        let columns = self.columns.as_ref().filter(|_| small(b));
        let cost = self.cost[0]
            + match order {
                DpOrder::Value => self.cost[1],
                DpOrder::Gradient => self.cost[1] * (1 + self.p as u64),
                DpOrder::Hessian => self.cost[2],
            };
        let threads = if cost < WORTH.0 { 1 } else { self.threads };
        // The threads fill so many parts before the next ones wait for the sums: all of them, unless
        // that takes more memory than four large blocks per thread.
        let (per_task, at_once) = if threads == 1 {
            (1, 1)
        } else {
            // Not more than there are blocks
            let per_task = (self.blocks.len() as u64 * WORTH.1).div_ceil(cost).max(1) as usize;
            let fit = 4 * threads * BLOCK_NUMBERS / (per_task * self.numbers).max(1);
            (per_task, fit.max(4 * threads))
        };
        let all = Evaluation {
            y: self.y,
            off: self.off,
            b,
            order,
        };
        let tasks = self.blocks.len().div_ceil(per_task).min(at_once);
        let mut parts: Vec<ClogitParts> = (0..tasks).map(|_| ClogitParts::default()).collect();
        for window in self.blocks.chunks(per_task * at_once) {
            let tasks: Vec<_> = window.chunks(per_task).zip(&mut parts).collect();
            let used = tasks.len();
            for_each_task(threads, tasks, |(blocks, parts)| {
                self.fill_parts(&all, blocks, columns, parts);
            });
            if !add(&parts[..used], columns, threads) {
                return;
            }
        }
    }

    fn fill_parts(
        &self,
        all: &Evaluation<'_>,
        blocks: &[ClogitBlock],
        columns: Option<&PanelColumns>,
        parts: &mut ClogitParts,
    ) {
        /// So many times, a batch that does not work side by side is not tried again.
        const PAUSE: u8 = 8;
        let (first, last) = (&blocks[0], &blocks[blocks.len() - 1]);
        parts.groups = first.groups.start..last.groups.end;
        parts.at.clear();
        let mut end = 0;
        parts.at.extend(parts.groups.clone().map(|g| {
            let p = columns.map_or(self.p, |columns| columns.panel(g).0.len());
            let start = end;
            end += part_width(p, all.order);
            start
        }));
        parts.values.resize(end, 0.0);
        for batch in &self.batches[first.batches.start..last.batches.end] {
            let ClogitBatch { groups, len, apart } = batch;
            let mut members = [self.member(groups[0] as usize, columns); LANES];
            let mut at = [0; LANES];
            for ((member, at), &g) in members.iter_mut().zip(&mut at).zip(&groups[..*len]) {
                *member = self.member(g as usize, columns);
                *at = parts.at[g as usize - parts.groups.start];
            }
            let (work, values) = (&mut parts.work, &mut parts.values);
            let (members, at) = (&members[..*len], &at[..*len]);
            let pause = apart.load(Relaxed);
            if pause > 0 {
                for (member, at) in members.chunks(1).zip(at.chunks(1)) {
                    all.write_parts(member, work, values, at);
                }
                apart.store(pause - 1, Relaxed);
            } else if 2 * all.write_parts(members, work, values, at) > *len {
                apart.store(PAUSE, Relaxed);
            }
        }
    }

    /// Adds the weighted parts, with all derivatives, to `sums`, up to the first group without a
    /// likelihood. Returns whether there is none.
    fn add_parts(
        &self,
        parts: &[ClogitParts],
        columns: Option<&PanelColumns>,
        threads: usize,
        sums: &mut [f64],
    ) -> bool {
        let counts: Vec<usize> = parts.iter().map(ClogitParts::feasible).collect();
        let whole = |(parts, count): (&ClogitParts, &usize)| *count == parts.at.len();
        let feasible = parts.iter().zip(&counts).all(whole);
        let used = parts.iter().zip(&counts).position(|at| !whole(at));
        let used = used.map_or(parts.len(), |last| last + 1);
        let parts = || parts[..used].iter().zip(&counts);
        let Some(columns) = columns else {
            // All groups for some of the sums, before the next of these
            let width = sums.len();
            let numbers = width * counts[..used].iter().sum::<usize>();
            let threads = if numbers < 1_000_000 { 1 } else { threads };
            let per_task = width.div_ceil(threads).next_multiple_of(8);
            let tasks = sums.chunks_mut(per_task).enumerate().collect();
            for_each_task(threads, tasks, |(task, sums): (usize, &mut [f64])| {
                for (parts, &count) in parts() {
                    let weights = &self.weights[parts.groups.start..][..count];
                    add_weighted_rows(sums, (&parts.values, width), task * per_task, weights);
                }
            });
            return feasible;
        };
        let (own, triangle) = sums.split_at_mut(1 + self.p);
        for (parts, &count) in parts() {
            for (g, &at) in parts.groups.clone().zip(&parts.at[..count]) {
                let (w, cols) = (self.weights[g], columns.panel(g).0);
                own[0] += w * parts.values[at];
                let (score, mut cov) = parts.values[at + 1..].split_at(cols.len());
                for (&c, score) in cols.iter().zip(score) {
                    own[1 + c as usize] += w * score;
                }
                for (k, &a) in cols.iter().enumerate() {
                    // Row `a` starts with its diagonal.
                    let a = a as usize;
                    let row = &mut triangle[a * (2 * self.p - a + 1) / 2..][..self.p - a];
                    let (values, rest) = cov.split_at(cols.len() - k);
                    for (&c, cov) in cols[k..].iter().zip(values) {
                        row[c as usize - a] += w * cov;
                    }
                    cov = rest;
                }
            }
        }
        feasible
    }

    /// [`Choices::sums`] of the `rows` of a group with `d` choices.
    fn group_dp(
        &self,
        rows: &[usize],
        d: usize,
        b: &[f64],
        order: DpOrder,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        self.choices(rows, d).sums(self.x, b, order).1
    }

    fn choices<'b>(&'b self, rows: &'b [usize], d: usize) -> Choices<'b> {
        Choices {
            rows,
            d,
            y: self.y,
            off: self.off,
        }
    }

    /// Per-group score vectors `s_g = sum_{i in g} y_i x_i - mu_g` (`G x p`).
    pub(crate) fn group_scores(&self, b: &[f64]) -> Vec<f64> {
        let mut scores = Vec::with_capacity(self.groups.len() * self.p);
        self.for_each_parts(b, DpOrder::Gradient, |parts, columns, _| {
            for parts in parts {
                for (g, at) in parts.groups.clone().zip(&parts.at) {
                    let score = &parts.values[at + 1..];
                    let Some(columns) = columns else {
                        scores.extend_from_slice(&score[..self.p]);
                        continue;
                    };
                    let start = scores.len();
                    scores.resize(start + self.p, 0.0);
                    for (&c, score) in columns.panel(g).0.iter().zip(score) {
                        scores[start + c as usize] = *score;
                    }
                }
            }
            true
        });
        scores
    }

    /// Per-observation score vectors `s_i = (y_i - P(Y_i = 1 | sum Y_g = d)) * x_i` (`N x p`),
    /// used when `clogit ..., vce(cluster c) nonest` has groups spanning multiple clusters.
    pub(crate) fn obs_scores(&self, b: &[f64]) -> Vec<f64> {
        let order = DpOrder::Value;
        let n = self.y.len();
        let mut sc = vec![0.0; n * self.p];
        for grp in self.groups {
            let (ln_b_full, _, _) = self.group_dp(&grp.rows, grp.d, b, order);
            if !ln_b_full.is_finite() {
                continue;
            }
            for (pos, &i) in grp.rows.iter().enumerate() {
                let mut eta_i = self.off[i];
                let xr = &self.x[i * self.p..(i + 1) * self.p];
                for a in 0..self.p {
                    eta_i += xr[a] * b[a];
                }
                let ln_b_minus = if grp.d <= 1 {
                    0.0
                } else {
                    let mut others = Vec::with_capacity(grp.rows.len() - 1);
                    for (k, &r) in grp.rows.iter().enumerate() {
                        if k != pos {
                            others.push(r);
                        }
                    }
                    self.group_dp(&others, grp.d - 1, b, order).0
                };
                let prob_i = (eta_i + ln_b_minus - ln_b_full).exp().clamp(0.0, 1.0);
                let resid = if self.y[i] { 1.0 - prob_i } else { -prob_i };
                for a in 0..self.p {
                    sc[i * self.p + a] = resid * xr[a];
                }
            }
        }
        sc
    }
}

impl MlProblem for ClogitMl<'_> {
    fn dim(&self) -> usize {
        self.p
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let mut ll = 0.0;
        self.for_each_parts(b, DpOrder::Value, |parts, _, _| {
            for parts in parts {
                for (w, part) in self.weights[parts.groups.clone()].iter().zip(&parts.values) {
                    if *part == f64::NEG_INFINITY {
                        ll = *part;
                        return false;
                    }
                    ll += w * part;
                }
            }
            true
        });
        ll
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.p;
        // The log likelihood, the gradient, and the upper triangle of the information by rows
        let mut sums = vec![0.0; part_width(p, DpOrder::Hessian)];
        let mut feasible = true;
        self.for_each_parts(b, DpOrder::Hessian, |parts, columns, threads| {
            feasible = self.add_parts(parts, columns, threads, &mut sums);
            feasible
        });
        let grad = sums[1..=p].to_vec();
        let mut neg_h = unpack_upper(&sums[1 + p..], p);
        if !feasible {
            let ll = f64::NEG_INFINITY;
            return MlDerivs { ll, grad, neg_h };
        }
        symmetrize(&mut neg_h, p);
        MlDerivs {
            ll: sums[0],
            grad,
            neg_h,
        }
    }
}

/// Core conditional-logit solver shared by `clogit` (M1) and `xtlogit, fe` (M2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_clogit_engine(
    session: &mut StataSession,
    cmd_name: &str,
    rest: &str,
    main_raw: &str,
    group_var: &str,
    offset: Option<&str>,
    vce_opt: Option<VceSpec>,
    nonest: bool,
    max_iter: usize,
    level: f64,
    display: DisplayOptions,
    title: &str,
    predict_prog: &str,
    post_ivar: bool,
) -> Result<(), SessionError> {
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
    }
    if post_ivar {
        // Black-box Stata 19.5: `xtlogit, fe` only permits `iweight` (rejecting `[aw]`/`[fw]`/`[pw]`
        // with r(101), even when placed after `if`/`in`, while bare `[w=...]` defaults to `iweight`)
        // and requires at least one RHS predictor (r(102) before r(2000) empty-sample).
        let (main_no_wt, weight_spec) =
            crate::estimation::sample::extract_weight_clause_with_default(
                main_raw.trim(),
                WeightKind::Importance,
            )?;
        let (varlist_no_wt, _, _) = crate::commands::extract_if_in(&main_no_wt)?;
        if let Some(ref w) = weight_spec
            && w.kind != WeightKind::Importance
        {
            return Err(SessionError::runtime(
                101,
                format!("{} not allowed", w.kind.stata_name()),
            ));
        }
        if varlist_no_wt.split_whitespace().count() < 2
            && let Ok(expanded_vars) =
                crate::commands::resolve_varlist(session.dataset(), &varlist_no_wt, false)
            && expanded_vars.len() < 2
        {
            return Err(SessionError::runtime(102, "too few variables specified"));
        }
    }
    let mut extra_num = Vec::new();
    if let Some(o) = offset {
        extra_num.push(o.to_string());
    }
    let mut extra_any = vec![group_var.to_string()];
    if let Some(VceSpec::Cluster(ref c)) = vce_opt {
        extra_any.push(c.clone());
    }

    let allowed_weights: &[WeightKind] = if post_ivar {
        &[WeightKind::Importance]
    } else {
        &[
            WeightKind::Frequency,
            WeightKind::Probability,
            WeightKind::Importance,
        ]
    };
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant: false, // Group FE absorbs constant
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights,
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    let w_kind = data.weight.as_ref().map(|w| w.kind);
    let vce = resolve_ml_vce(vce_opt, w_kind)?;
    if post_ivar && data.expanded.spec.n_cols() == 0 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }

    let threads = session.processors();
    let n_orig_kept = data.sample.n_kept();
    let y_bool: Vec<bool> = data.y.iter().map(|&v| v != 0.0).collect();

    // Partition kept rows by group_var
    let g_col = session.dataset().variable(group_var).unwrap().data();
    let groups = places_by_key(g_col, data.sample.kept_rows());

    // Drop groups with all-0 or all-1 outcomes (or size 1)
    let mut dropped_rows = Vec::new();
    let mut n_group_drop = 0.0_f64;
    let mut n_obs_drop = 0.0;
    let mut kept_groups_raw: Vec<(Vec<usize>, usize, f64)> = Vec::new();
    let is_fw = w_kind == Some(WeightKind::Frequency);

    for (_key, rows) in groups {
        // Validate weights are constant within every group (Stata r(407)).
        if w_kind.is_some() {
            let w0 = data.w[rows[0]];
            if rows
                .iter()
                .any(|&r| (data.w[r] - w0).abs() > 1e-12 * (1.0 + w0.abs()))
            {
                return Err(SessionError::runtime(
                    407,
                    format!("weights must be the same for all observations in a {group_var}"),
                ));
            }
        }
        let d = rows.iter().filter(|&&r| y_bool[r]).count();
        if d == 0 || d == rows.len() {
            n_group_drop += if is_fw { data.w[rows[0]] } else { 1.0 };
            for &r in &rows {
                n_obs_drop += if is_fw { data.w[r] } else { 1.0 };
                dropped_rows.push(r);
            }
        } else {
            let wg = data.w[rows[0]];
            kept_groups_raw.push((rows, d, wg));
        }
    }

    let solver_map = data.sample.project_solver_drops(&dropped_rows)?;
    let n = solver_map.n_solver();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let kept_sample_rows: Vec<usize> = solver_map.solver_to_kept().to_vec();
    // Remap group row indices from `0..n_orig_kept` into `0..n`
    let mut groups = Vec::with_capacity(kept_groups_raw.len());
    for (old_rows, d, wg) in kept_groups_raw {
        let new_rows: Vec<usize> = old_rows
            .into_iter()
            .map(|r| solver_map.kept_to_solver(r).unwrap())
            .collect();
        groups.push(ClogitGroup {
            rows: new_rows,
            d,
            weight: wg,
        });
    }

    // Demean covariates within groups before screening collinearity so time-invariant regressors
    // (collinear with group fixed effects) are dropped cleanly just like Stata!
    let mut spec = data.expanded.spec.clone();
    let k_cols = spec.n_cols();
    // Of each column the values, the deviations, and whether these are no more than rounding errors
    let mut prepared = vec![(Vec::new(), Vec::new(), false); k_cols];
    let column_threads = likelihood_threads(n, session);
    let tasks = prepared.iter_mut().enumerate().collect();
    for_each_task(
        column_threads,
        tasks,
        |(c, (values, deviations, constant))| {
            let source = &data.expanded.full_columns[c];
            *values = kept_sample_rows.iter().map(|&ki| source[ki]).collect();
            deviations.clone_from(values);
            if spec.columns[c].is_omitted {
                return;
            }
            let max_abs = values
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let tol = 1e-12 * max_abs;
            let mut max_dev = 0.0_f64;
            for grp in &groups {
                let inv_ng = 1.0 / (grp.rows.len() as f64);
                let mean: f64 = grp.rows.iter().map(|&r| deviations[r]).sum::<f64>() * inv_ng;
                for &r in &grp.rows {
                    let d = deviations[r] - mean;
                    deviations[r] = d;
                    if d.abs() > max_dev {
                        max_dev = d.abs();
                    }
                }
            }
            if max_dev <= tol {
                deviations.fill(0.0);
                *constant = true;
            }
        },
    );
    let (mut full_cols_solver, mut dm_cols) = (Vec::new(), Vec::new());
    for (c, (values, deviations, constant)) in prepared.into_iter().enumerate() {
        full_cols_solver.push(values);
        dm_cols.push(deviations);
        if constant {
            spec.mark_collinear_omitted(c);
        }
    }
    let mut demeaned_exp = ExpandedDesignMatrix {
        spec,
        n_rows: n,
        full_columns: dm_cols,
    };
    let solver_w: Vec<f64> = kept_sample_rows.iter().map(|&ki| data.w[ki]).collect();
    let solver_idx: Vec<usize> = (0..n).collect();
    let kept_cols =
        screen_collinear_with_threads(&mut demeaned_exp, &solver_idx, &solver_w, false, threads);

    // Sync omitted flags back onto data.expanded.spec
    for c in 0..k_cols {
        if demeaned_exp.spec.columns[c].is_omitted {
            data.expanded.spec.mark_collinear_omitted(c);
        }
    }

    let px = kept_cols.len();
    drop(demeaned_exp);
    let mut x_solver = vec![0.0; n * px];
    let tasks = x_solver.chunks_mut((POOLED_TASK * px).max(1)).enumerate();
    for_each_task(column_threads, tasks.collect(), |(at, x)| {
        for (k, &c) in kept_cols.iter().enumerate() {
            let values = &full_cols_solver[c][at * POOLED_TASK..];
            let cells = x[k..].iter_mut().step_by(px);
            cells.zip(values).for_each(|(x, v)| *x = *v);
        }
    });
    let y_solver: Vec<bool> = kept_sample_rows.iter().map(|&ki| y_bool[ki]).collect();
    let off_all = match offset {
        Some(v) => kept_values(session, v, &data.sample)?,
        None => vec![0.0; n_orig_kept],
    };
    let off_solver: Vec<f64> = kept_sample_rows.iter().map(|&ki| off_all[ki]).collect();

    let cancel = session.cancel_token().clone();
    validate_ml_vce(&vce)?;
    let tolerances = MlTolerances::from_command(rest)?;
    // Validate cluster nesting (Stata r(459)) BEFORE clearing prior `e()` so non-nested cluster
    // errors preserve prior `e()`, whereas post-maximization `r(504)` clears stale prior `e()`.
    let cluster_prep: Option<(Vec<usize>, Vec<usize>, usize, bool)> =
        if let VceSpec::Cluster(ref cv) = vce {
            let (all_c_ids, n_cl) = cluster_groups(session, cv, &data.sample, &kept_sample_rows)?;
            let mut c_ids = Vec::with_capacity(groups.len());
            let mut all_nested = true;
            for grp in &groups {
                let c0 = all_c_ids[grp.rows[0]];
                if grp.rows.iter().any(|&r| all_c_ids[r] != c0) {
                    if !nonest {
                        return Err(SessionError::runtime(
                            459,
                            format!(
                                "panels are not nested within clusters ({group_var} within {cv})"
                            ),
                        ));
                    }
                    all_nested = false;
                }
                c_ids.push(c0);
            }
            Some((all_c_ids, c_ids, n_cl, all_nested))
        } else {
            None
        };

    session.clear_estimation();
    let prob = ClogitMl::new(&x_solver, &y_solver, &off_solver, &groups, px, threads);
    let ll_0 = prob.loglik(&vec![0.0; px]);
    // Like Stata, start at the coefficients of a logistic regression that ignores the groups. From
    // zero, one step along heavy-tailed regressors can pass the maximum by so much that most
    // probabilities round to 0 or 1, where the likelihood has no curvature to return by.
    let screened: Vec<usize> = (0..k_cols)
        .filter(|&c| {
            let column = &data.expanded.spec.columns[c];
            !column.is_empty && !column.is_duplicate
        })
        .collect();
    // The design holds no values for base levels.
    for (c, values) in build_omitted_screen_cols(session, &data.sample, &data.expanded, &screened) {
        full_cols_solver[c] = kept_sample_rows.iter().map(|&ki| values[ki]).collect();
    }
    let columns: Vec<&[f64]> = screened.iter().map(|&c| &full_cols_solver[c][..]).collect();
    let fitted: Vec<usize> = (0..screened.len())
        .filter(|&j| kept_cols.binary_search(&screened[j]).is_ok())
        .collect();
    let mut start = pooled_logit(
        &columns,
        &fitted,
        &y_solver,
        &solver_w,
        &off_solver,
        threads,
        &cancel,
    )?;
    let rounds_flat = prob.groups.iter().any(|group| group.d > 1);
    if !prob.loglik(&start).is_finite() {
        start.fill(0.0);
    }
    let fit = maximize_along_ml(&prob, start, max_iter, &tolerances, rounds_flat, &cancel)?;

    let n_eff = effective_n(&solver_w, &solver_idx, w_kind);
    let g_cnt = groups.len();
    let group_w: Vec<f64> = groups.iter().map(|g| g.weight).collect();
    let group_scores = || prob.group_scores(&fit.b);

    let (bread, rank_h) = sym_invsym_pivoted(&fit.derivs.neg_h, px);
    let legacy_v10 = session.version_num() < 11.0;
    let k_total = if legacy_v10 {
        px
    } else {
        data.expanded.spec.n_cols()
    };
    let mut n_clust_out: Option<usize> = None;
    let (v_act, rank_v) = match &vce {
        VceSpec::Oim | VceSpec::Unadjusted => (bread.clone(), rank_h),
        VceSpec::Opg => {
            // Black-box Stata 19.5: `clogit [fw], vce(opg)` weights each group score by `w_g`
            // (so the OPG sum is `sum_g (w_g * s_g)(w_g * s_g)'`), matching `weight_kind = None`.
            // With <= 1 distinct group, the MLE group score is identically zero so OPG is zero
            // (rank 0) rather than inverting residual floating-point score noise.
            if g_cnt <= 1 {
                (vec![0.0; px * px], 0)
            } else {
                opg_variance_pivoted_multi(px, &group_scores(), &group_w, None)
            }
        }
        VceSpec::Robust => {
            // Black-box Stata 19.5: `clogit, vce(robust)` treats each group as a unit, and under
            // `[fw=f]` a group with weight `f` counts as `f` replicated groups (meat = sum f * s_g s_g',
            // multiplier = G_eff / (G_eff - 1)). Passing `clusters = None` to `sandwich` handles
            // both `fw` (`ci = w_g`) and non-`fw` (`ci = w_g^2`) identically to Stata.
            let g_eff = if is_fw {
                group_w.iter().sum::<f64>()
            } else {
                g_cnt as f64
            };
            if g_eff <= 1.0 && k_total > 0 {
                return Err(SessionError::runtime(504, "matrix has missing values"));
            }
            let v = if g_cnt <= 1 {
                vec![0.0; px * px]
            } else {
                sandwich(&bread, px, &group_scores(), &group_w, w_kind, None, g_eff)
            };
            let (_, rk) = sym_invsym_pivoted(&v, px);
            (v, rk)
        }
        VceSpec::Cluster(_) => {
            let (all_c_ids, c_ids, n_cl, all_nested) = cluster_prep.expect("cluster_prep set");
            if n_cl <= 1 && k_total > 0 {
                return Err(SessionError::runtime(504, "matrix has missing values"));
            }
            n_clust_out = Some(n_cl);
            let v = if all_nested {
                sandwich(
                    &bread,
                    px,
                    &group_scores(),
                    &group_w,
                    w_kind,
                    Some((&c_ids, n_cl)),
                    n_cl as f64,
                )
            } else {
                let o_scores = prob.obs_scores(&fit.b);
                sandwich(
                    &bread,
                    px,
                    &o_scores,
                    &solver_w,
                    w_kind,
                    Some((&all_c_ids, n_cl)),
                    n_cl as f64,
                )
            };
            let (_, rk) = sym_invsym_pivoted(&v, px);
            (v, rk)
        }
        VceSpec::Eim | VceSpec::Hac { .. } => unreachable!(),
    };

    let (embed_cols, design) = if legacy_v10 {
        let mut d = data.expanded.spec.clone();
        d.columns = kept_cols.iter().map(|&c| d.columns[c].clone()).collect();
        ((0..px).collect::<Vec<_>>(), d)
    } else {
        (kept_cols.clone(), data.expanded.spec.clone())
    };
    let (b_full, v_full) = embed(&fit.b, &v_act, &embed_cols, k_total);
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    // Black-box Stata 19.5: a Wald test if the offset leaves no likelihood at zero.
    let is_lr = k_total == 0 || matches!(vce, VceSpec::Oim | VceSpec::Opg) && ll_0.is_finite();
    let (chi2, df_m, p_val, chi2type) = if is_lr {
        let lr = (2.0 * (fit.derivs.ll - ll_0)).max(0.0);
        // Black-box Stata 19.5: `clogit, vce(opg)` uses `rank(e(V))` (`rank_v`) for both `e(rank)`
        // and `e(df_m)` (so rank-deficient OPG yields `df_m = rank_v`, `p = chi2tail(rank_v, lr)`).
        let lr_df = if matches!(vce, VceSpec::Opg) {
            rank_v as f64
        } else {
            px as f64
        };
        (lr, lr_df, chi2_tail(lr_df, lr), "LR")
    } else {
        // Black-box Stata 19.5: under `vce(robust)` each group acts as a cluster so
        // `rank(V) <= g_cnt - 1`, and whenever `e(V)` is rank-deficient relative to `px` under
        // Stata's `invsym` tolerances (`ABS_TOL = 1e-19, REL_TOL = 1e-9`) or the group/cluster
        // rank cap (`eff_df < px`), Wald `e(chi2)` and `e(p)` are `.` while `e(df_m) = eff_df`.
        let eff_clusters = n_clust_out.or(matches!(vce, VceSpec::Robust).then_some(g_cnt));
        let cap = eff_clusters
            .map(|g| px.min(g.saturating_sub(1)))
            .unwrap_or(px);
        let (w_stat, w_df) =
            crate::estimation::ml_common::wald_invsym(&b_full, &v_full, k_total, &embed_cols);
        let eff_df = w_df.min(cap).min(rank_v);
        if px == 0 || eff_df < px {
            (f64::NAN, eff_df as f64, f64::NAN, "Wald")
        } else {
            (
                w_stat,
                eff_df as f64,
                chi2_tail(eff_df as f64, w_stat),
                "Wald",
            )
        }
    };

    let has_multiple = groups.iter().any(|g| g.d > 1);
    let is_robust_vce = matches!(vce, VceSpec::Robust | VceSpec::Cluster(_));
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", fit.derivs.ll);
    put(&mut scalars, "ll_0", ll_0);
    if ll_0.is_finite() && ll_0 != 0.0 {
        put(&mut scalars, "r2_p", 1.0 - fit.derivs.ll / ll_0);
    }
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    if k_total > 0 {
        put(&mut scalars, "N_drop", n_obs_drop);
        put(&mut scalars, "N_group_drop", n_group_drop);
        put(&mut scalars, "p", p_val);
        // Black-box Stata 19.5: `clogit` / `xtlogit, fe` posts `e(rank) = rank_h` (model Hessian
        // rank) under OIM/robust/cluster and `rank_v` under OPG, plus `e(k) = k_total`,
        // `e(k_autoCns) = k_total - px`, `e(noconstant) = 1`, `e(consonly) = 0` (modern Stata 11+),
        // and `e(ic) = -1` when all parameters are omitted (`px == 0`).
        let posted_rank = if matches!(vce, VceSpec::Opg) {
            rank_v
        } else {
            rank_h
        };
        put(&mut scalars, "rank", posted_rank as f64);
        put(&mut scalars, "k", k_total as f64);
        put(&mut scalars, "k_eq", 1.0);
        put(&mut scalars, "k_eq_model", 1.0);
        put(&mut scalars, "k_dv", 1.0);
        if !legacy_v10 {
            put(&mut scalars, "k_autoCns", (k_total - px) as f64);
            put(&mut scalars, "noconstant", 1.0);
            put(&mut scalars, "consonly", 0.0);
        }
        put(
            &mut scalars,
            "ic",
            if px == 0 { -1.0 } else { fit.iterations as f64 },
        );
        put(
            &mut scalars,
            "converged",
            if fit.converged { 1.0 } else { 0.0 },
        );
        put(&mut scalars, "rc", 0.0);
    }

    if post_ivar {
        let g_min = groups.iter().map(|g| g.rows.len()).min().unwrap_or(0) as f64;
        let g_max = groups.iter().map(|g| g.rows.len()).max().unwrap_or(0) as f64;
        let g_avg = (n as f64) / (g_cnt.max(1) as f64);
        put(&mut scalars, "N_g", g_cnt as f64);
        put(&mut scalars, "g_min", g_min);
        put(&mut scalars, "g_avg", g_avg);
        put(&mut scalars, "g_max", g_max);
    }

    let crittype = if is_robust_vce || w_kind == Some(WeightKind::Probability) {
        "log pseudolikelihood"
    } else {
        "log likelihood"
    };
    let mut macros = BTreeMap::new();
    if k_total == 0 {
        // Black-box Stata 19.5: empty-RHS `clogit depvar, group(g)` posts a compact macro set
        // (omitting `multiple`, `opt`, `title`, `vce`, `vcetype`, `clustvar`, `which`) and records
        // `[pw]` as `e(wtype) = "iweight"`.
        put_macros(
            &mut macros,
            &[
                ("cmd", cmd_name),
                ("cmdline", &format!("{cmd_name} {}", rest.trim())),
                ("depvar", &data.depvar),
                ("predict", predict_prog),
                ("group", group_var),
                ("chi2type", chi2type),
                ("crittype", crittype),
                ("properties", "b V"),
            ],
        );
        if let Some(o) = offset {
            macros.insert("offset".to_string(), o.to_string());
        }
        if let Some(ref w) = data.weight {
            let wt = if w.kind == WeightKind::Probability {
                "iweight"
            } else {
                w.kind.stata_name()
            };
            macros.insert("wtype".to_string(), wt.to_string());
            macros.insert("wexp".to_string(), format!("= {}", w.expr));
        }
    } else {
        if has_multiple {
            macros.insert("multiple".to_string(), "multiple".to_string());
        }
        put_macros(
            &mut macros,
            &[
                ("cmd", cmd_name),
                ("cmdline", &format!("{cmd_name} {}", rest.trim())),
                ("depvar", &data.depvar),
                ("predict", predict_prog),
                ("title", title),
                ("group", group_var),
                ("vce", vce.stata_name()),
                ("chi2type", chi2type),
                ("crittype", crittype),
                ("ml_method", "e2"),
                ("opt", "moptimize"),
                ("which", "max"),
                ("properties", "b V"),
            ],
        );
        if post_ivar {
            macros.insert("cmd2".to_string(), "xtlogit".to_string());
            macros.insert("cmdline".to_string(), format!("xtlogit {}", rest.trim()));
            macros.insert("ivar".to_string(), group_var.to_string());
            macros.insert("model".to_string(), "fe".to_string());
        }
        if let Some(o) = offset {
            macros.insert("offset".to_string(), o.to_string());
        }
        match &vce {
            VceSpec::Robust => {
                macros.insert("vcetype".to_string(), "Robust".to_string());
            }
            VceSpec::Cluster(cv) => {
                macros.insert("vcetype".to_string(), "Robust".to_string());
                macros.insert("clustvar".to_string(), cv.clone());
                if let Some(g) = n_clust_out {
                    put(&mut scalars, "N_clust", g as f64);
                }
            }
            VceSpec::Opg => {
                macros.insert("vcetype".to_string(), "OPG".to_string());
            }
            _ => {}
        }
        put_weight_macros(&mut macros, data.weight.as_ref());
    }

    let mut extra_matrices = BTreeMap::new();
    if !legacy_v10 {
        let omitted_cols: Vec<usize> = (0..k_total).filter(|c| !embed_cols.contains(c)).collect();
        if !omitted_cols.is_empty() {
            let n_cns = omitted_cols.len();
            let cns_cols = k_total + 1;
            let mut cns_vals = vec![0.0; n_cns * cns_cols];
            for (r, &col_idx) in omitted_cols.iter().enumerate() {
                cns_vals[r * cns_cols + col_idx] = 1.0;
            }
            let mut cns_col_stripes = stripes.clone();
            cns_col_stripes.push(("_Cns".to_string(), "_r".to_string()));
            extra_matrices.insert(
                "Cns".to_string(),
                StataMatrix::new(
                    n_cns,
                    cns_cols,
                    (1..=n_cns)
                        .map(|i| (String::new(), format!("r{i}")))
                        .collect(),
                    cns_col_stripes,
                    cns_vals.into_iter().map(MatrixCell::Finite).collect(),
                ),
            );
        }
    }
    if is_robust_vce && k_total > 0 {
        let mut vmb = vec![0.0; k_total * k_total];
        for (a, &ca) in embed_cols.iter().enumerate() {
            for (c, &cc) in embed_cols.iter().enumerate() {
                vmb[ca * k_total + cc] = bread[a * px + c];
            }
        }
        extra_matrices.insert(
            "V_modelbased".to_string(),
            StataMatrix::new(
                k_total,
                k_total,
                stripes.clone(),
                stripes.clone(),
                vmb.into_iter().map(MatrixCell::Finite).collect(),
            ),
        );
    }

    let res = EstimationResult {
        cmd: cmd_name.to_string(),
        depvar: data.depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: solver_map.esample_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Logistic,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)
}

/// Execute `clogit depvar [indepvars] [if] [in] [weight], group(varname) [or options]`.
pub fn exec_clogit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_clogit_inner(session, rest))
}

fn exec_clogit_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut group_var: Option<String> = None;
    let mut offset: Option<String> = None;
    let mut nonest = false;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "group", 2) || abbrev(&lower, "strata", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("group() requires a variable"))?;
            group_var = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset = Some(resolve_single_var(session, v));
        } else if lower == "or" && arg.is_none() {
            display.eform = true;
        } else if lower == "vce" {
            vce_builder.set_vce(parse_twostep_capable_vce(arg.as_deref().unwrap_or(""))?)?;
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
        } else if lower == "nonest" && arg.is_none() {
            nonest = true;
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) || lower == "collinear" || lower == "from" {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_multi(session, "clogit", main_raw, level, display)? {
        return Ok(());
    }
    let grp = group_var.ok_or_else(|| SessionError::runtime(198, "option group() required"))?;
    let mut vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(opg) = technique.vce(None, None) {
        let weight = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?.1;
        if weight.is_some_and(|w| w.kind == WeightKind::Probability)
            || matches!(vce_opt, Some(VceSpec::Robust | VceSpec::Cluster(_)))
        {
            // Black-box Stata 19.5: the sandwich is then built around the OPG matrix.
            return Err(SessionError::not_implemented(
                "clogit, technique(bhhh) with robust standard errors",
            ));
        }
        vce_opt.get_or_insert(opg);
    }

    run_clogit_engine(
        session,
        "clogit",
        rest,
        main_raw,
        &grp,
        offset.as_deref(),
        vce_opt,
        nonest,
        max_iter,
        level,
        display,
        "Conditional (fixed-effects) logistic regression",
        "clogit_p",
        false,
    )?;
    if let Some(mut est) = session.active_estimation().cloned()
        && est.depvar.contains('.')
    {
        let tokens = split_option_tokens(opts_raw);
        let vce_typed = tokens.iter().any(|t| t.name.eq_ignore_ascii_case("vce"));
        let name = temporary_outcome_name(session, 3 + usize::from(vce_typed));
        session.e_returns_mut().set_macro("depvar", name.clone());
        est.macros.insert("depvar".to_string(), name);
        session.set_active_estimation(Some(est));
    }
    Ok(())
}

/// The name of the copy that `clogit` and `ivprobit, twostep` make of an outcome with a time-series
/// operator, after `earlier` other temporary names. Black-box Stata 19.5: `e(depvar)` keeps it.
pub(crate) fn temporary_outcome_name(session: &mut StataSession, earlier: usize) -> String {
    session.push_local_frame();
    for _ in 0..earlier {
        session.allocate_tempname();
    }
    let name = session.allocate_tempname();
    session.drop_local_frame();
    name
}

// ---------------------------------------------------------------------------------------------
// 7. sureg & reg3 — Zellner SUR and 3SLS multi-equation linear systems
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SysMethod {
    Sure,
    ThreeSls,
    TwoSls,
    Ols,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DfkMode {
    None,
    Dfk,
    Dfk2,
}

/// Execute `sureg (eq1) (eq2) ... [if] [in] [weight] [, corr isure small dfk dfk2 options]`.
pub fn exec_sureg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_system_inner(session, "sureg", rest)
    })
}

/// Execute `reg3 (eq1) (eq2) ... [if] [in] [weight] [, 3sls|2sls|ols|sure|mvreg ireg3 small dfk dfk2 endog() exog() inst() options]`.
pub fn exec_reg3(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_system_inner(session, "reg3", rest)
    })
}

fn column_references_any(col: &FittedColumnSpec, vars: &BTreeSet<String>) -> bool {
    col.components.iter().any(|c| match c {
        FittedComponent::Continuous { var, .. } | FittedComponent::FactorLevel { var, .. } => {
            vars.contains(var)
        }
        FittedComponent::Constant => false,
    })
}

fn canonical_col_term(col: &FittedColumnSpec) -> String {
    let clean: Vec<FittedComponent> = col
        .components
        .iter()
        .map(|c| match c {
            FittedComponent::FactorLevel { var, level, .. } => FittedComponent::FactorLevel {
                var: var.clone(),
                level: *level,
                tag: crate::estimation::factor::LevelTag::Normal,
            },
            FittedComponent::Continuous { var, .. } => FittedComponent::Continuous {
                var: var.clone(),
                omitted_tag: false,
            },
            FittedComponent::Constant => FittedComponent::Constant,
        })
        .collect();
    FittedColumnSpec::format_stripe_term(&clean, false)
}

fn canonical_term_key(col: &FittedColumnSpec) -> String {
    let mut parts: Vec<String> = col
        .components
        .iter()
        .map(|c| match c {
            FittedComponent::FactorLevel { var, level, .. } => format!("{level}.{var}"),
            FittedComponent::Continuous { var, .. } => format!("c.{var}"),
            FittedComponent::Constant => "_cons".to_string(),
        })
        .collect();
    parts.sort();
    parts.join("#")
}

fn compute_sureg_bp(sigma: &[f64], m_eq: usize, n_eff: f64) -> (f64, f64) {
    if m_eq < 2 {
        return (0.0, 0.0);
    }
    let mut bp = 0.0;
    for r in 0..m_eq {
        for s in (r + 1)..m_eq {
            let denom = (sigma[r * m_eq + r] * sigma[s * m_eq + s]).sqrt();
            if denom > 0.0 {
                let corr = sigma[r * m_eq + s] / denom;
                bp += corr * corr;
            }
        }
    }
    (bp * n_eff, (m_eq * (m_eq - 1) / 2) as f64)
}

fn trailing_bare_looks_like_eq(session: &StataSession, text: &str) -> bool {
    let trimmed = text.trim();
    let after_colon = if let Some(colon) = trimmed.find(':') {
        let lhs = trimmed[..colon].trim();
        if !lhs.is_empty() && !lhs.contains(char::is_whitespace) && !lhs.contains('=') {
            trimmed[colon + 1..].trim()
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    let lead_raw = after_colon
        .split(|c: char| c.is_ascii_whitespace() || c == '=')
        .next()
        .unwrap_or("")
        .trim();
    if lead_raw.is_empty() {
        return false;
    }
    if crate::dataset::ts_ops::is_ts_column_name(&crate::dataset::ts_ops::canonical_term(lead_raw))
    {
        return true;
    }
    let resolved = resolve_single_var(session, lead_raw);
    if session.dataset().variable(&resolved).is_some() {
        return true;
    }
    crate::commands::resolve_varlist(session.dataset(), lead_raw, false)
        .is_ok_and(|v| !v.is_empty())
}

fn exec_system_inner(
    session: &mut StataSession,
    cmd: &str,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut method = if cmd == "sureg" {
        SysMethod::Sure
    } else {
        SysMethod::ThreeSls
    };
    let mut explicit_method: Option<&str> = None;
    let mut is_mvreg = false;
    let mut iterative = false;
    let mut want_corr = false;
    let mut saw_nocorr = false;
    let mut small = false;
    let mut explicit_small: Option<bool> = None;
    let mut dfk = DfkMode::None;
    let mut explicit_dfk = false;
    let mut global_noconstant = false;
    let mut has_constraints = false;
    let mut has_estimation_opt = false;
    let mut endog_raw = String::new();
    let mut exog_raw = String::new();
    let mut inst_raw = String::new();
    let mut max_iter = 16000usize;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if (lower == "corr" || name == "cor" && cmd == "sureg") && arg.is_none() {
            want_corr = true;
        } else if lower == "nocorr" && arg.is_none() && cmd == "sureg" {
            saw_nocorr = true;
        } else if (lower == "isure" || lower == "ireg3") && arg.is_none() {
            iterative = true;
            has_estimation_opt = true;
        } else if lower == "small" && arg.is_none() {
            if explicit_small == Some(false) {
                return Err(SessionError::runtime(
                    198,
                    "options small and nosmall may not be combined",
                ));
            }
            small = true;
            explicit_small = Some(true);
            has_estimation_opt = true;
        } else if lower == "nosmall" && arg.is_none() {
            if explicit_small == Some(true) {
                return Err(SessionError::runtime(
                    198,
                    "options small and nosmall may not be combined",
                ));
            }
            small = false;
            explicit_small = Some(false);
            has_estimation_opt = true;
        } else if lower == "dfk" && arg.is_none() {
            dfk = DfkMode::Dfk;
            explicit_dfk = true;
            has_estimation_opt = true;
        } else if lower == "dfk2" && arg.is_none() {
            dfk = DfkMode::Dfk2;
            explicit_dfk = true;
            has_estimation_opt = true;
        } else if lower == "nodfk" && arg.is_none() {
            explicit_dfk = true;
            has_estimation_opt = true;
        } else if matches!(lower.as_str(), "3sls" | "2sls" | "ols" | "sure" | "mvreg")
            && arg.is_none()
        {
            if cmd == "sureg" {
                return Err(SessionError::option_not_allowed(&name));
            }
            if let Some(prev) = explicit_method {
                return Err(SessionError::runtime(
                    198,
                    format!("options {prev} and {lower} may not be combined"),
                ));
            }
            has_estimation_opt = true;
            explicit_method = Some(match lower.as_str() {
                "3sls" => {
                    method = SysMethod::ThreeSls;
                    is_mvreg = false;
                    "3sls"
                }
                "2sls" => {
                    method = SysMethod::TwoSls;
                    is_mvreg = false;
                    "2sls"
                }
                "ols" => {
                    method = SysMethod::Ols;
                    is_mvreg = false;
                    "ols"
                }
                "sure" => {
                    method = SysMethod::Sure;
                    is_mvreg = false;
                    "sure"
                }
                _ => {
                    method = SysMethod::Sure;
                    is_mvreg = true;
                    "mvreg"
                }
            });
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            if cmd == "sureg" {
                return Err(SessionError::runtime(198, "option noconstant not allowed"));
            }
            global_noconstant = true;
            has_estimation_opt = true;
        } else if abbrev(&lower, "constraints", 1) {
            has_estimation_opt = true;
            if !arg.as_deref().unwrap_or("").trim().is_empty() {
                has_constraints = true;
            }
        } else if abbrev(&lower, "endog", 3) {
            if cmd == "sureg" {
                return Err(SessionError::option_not_allowed(&name));
            }
            endog_raw = arg.unwrap_or_default();
            has_estimation_opt = true;
        } else if abbrev(&lower, "exog", 3) {
            if cmd == "sureg" {
                return Err(SessionError::option_not_allowed(&name));
            }
            exog_raw = arg.unwrap_or_default();
            has_estimation_opt = true;
        } else if abbrev(&lower, "inst", 4) {
            if cmd == "sureg" {
                return Err(SessionError::option_not_allowed(&name));
            }
            inst_raw = arg.unwrap_or_default();
            has_estimation_opt = true;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            has_estimation_opt = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "technique", 4)
            || abbrev(&lower, "ltolerance", 4)
            || abbrev(&lower, "nrtolerance", 5)
        {
            return Err(SessionError::option_not_allowed(&name));
        } else if is_ignorable_ml_option(&lower)
            || lower == "first"
            || lower == "allexog"
            || lower == "noheader"
            || lower == "notable"
        {
            if lower == "allexog" {
                method = SysMethod::Sure;
                has_estimation_opt = true;
            } else if lower == "first"
                || matches!(
                    lower.as_str(),
                    "nolog"
                        | "log"
                        | "trace"
                        | "gradient"
                        | "hessian"
                        | "showstep"
                        | "showtolerance"
                        | "difficult"
                )
                || abbrev(&lower, "tolerance", 3)
            {
                has_estimation_opt = true;
            }
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    MlTolerances::from_command(rest)?;

    if !inst_raw.trim().is_empty() && (!exog_raw.trim().is_empty() || !endog_raw.trim().is_empty())
    {
        return Err(SessionError::runtime(
            198,
            "inst() may not be combined with exog() or endog()",
        ));
    }
    if want_corr && saw_nocorr {
        return Err(SessionError::runtime(
            198,
            "options corr and nocorr may not be combined",
        ));
    }
    if is_mvreg && want_corr {
        return Err(SessionError::runtime(
            198,
            "options mvreg and corr may not be combined",
        ));
    }

    // Black-box Stata 19.5: `reg3, 2sls | ols | mvreg` imply `small` and `dfk` (unless `nosmall`/`nodfk`/`dfk2`).
    if cmd == "reg3" && (matches!(method, SysMethod::TwoSls | SysMethod::Ols) || is_mvreg) {
        if explicit_small.is_none() {
            small = true;
        }
        if !explicit_dfk {
            dfk = DfkMode::Dfk;
        }
    }

    if main_raw.trim().is_empty() {
        if has_estimation_opt {
            return Err(SessionError::runtime(
                198,
                "estimation options not allowed on replay",
            ));
        }
        let Some(mut est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != cmd {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        if cmd == "sureg"
            && want_corr
            && let (Some(sig_mat), Some(&crate::session::StataScalar::Float(n_val))) =
                (est.extra_matrices.get("Sigma"), est.scalars.get("N"))
            && sig_mat.rows == sig_mat.cols
        {
            let m = sig_mat.rows;
            let sig_vals: Vec<f64> = sig_mat
                .values
                .iter()
                .map(|c| match c {
                    MatrixCell::Finite(v) => *v,
                    MatrixCell::Missing(_) => 0.0,
                })
                .collect();
            let (bp, df_bp) = compute_sureg_bp(&sig_vals, m, n_val);
            put(&mut est.scalars, "chi2_bp", bp);
            put(&mut est.scalars, "df_bp", df_bp);
            session
                .e_returns_mut()
                .set_scalar("chi2_bp", crate::session::StataScalar::from_f64(bp));
            session
                .e_returns_mut()
                .set_scalar("df_bp", crate::session::StataScalar::from_f64(df_bp));
            let est_gen = session.estimation_generation();
            let preserved_tc = session
                .test_constraints()
                .filter(|tc| tc.generation == est_gen)
                .cloned();
            session.set_active_estimation(Some(est.clone()));
            if let Some(mut tc) = preserved_tc {
                tc.generation = session.estimation_generation();
                session.set_test_constraints(Some(tc));
            }
        }
        est.replay_display_as(session, cmd, level, display)?;
        let table = est.coefficient_table_with_eform(level, display.eform);
        let mut eqs: Vec<&str> = Vec::new();
        for (eq, _) in &table.col_stripes {
            if eq != "/" && !eqs.contains(&eq.as_str()) {
                eqs.push(eq.as_str());
            }
        }
        let k_eform = eqs.len().max(1) as f64;
        let r = session.r_returns_mut();
        r.clear();
        r.set_matrix("table", table);
        r.set_scalar("level", crate::session::StataScalar::from_f64(level));
        r.set_scalar("k_eform", crate::session::StataScalar::from_f64(k_eform));
        return Ok(());
    }

    if has_constraints {
        return Err(SessionError::not_implemented(format!(
            "{cmd}: constraints() not yet implemented"
        )));
    }

    let (chunks, clause_tail) = extract_system_eq_chunks(main_raw, cmd != "sureg")?;
    let (tail_body, weight) =
        extract_weight_clause_with_default(&clause_tail, WeightKind::Analytic)?;
    if let Some(ref wt) = weight
        && matches!(wt.kind, WeightKind::Probability | WeightKind::Importance)
    {
        let wname = if wt.kind == WeightKind::Probability {
            "pweight"
        } else {
            "iweight"
        };
        return Err(SessionError::runtime(101, format!("{wname} not allowed")));
    }
    let (rem_tail, if_expr, in_range) = extract_if_in(&tail_body)?;
    if !rem_tail.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("unexpected syntax `{}`", rem_tail.trim()),
        ));
    }
    if let Some(ref expr) = if_expr {
        // In Stata, `(` cannot legally follow an identifier, number, or `)` separated by
        // whitespace (e.g. `sureg (y1 x1) if sub (y2 x2)` must fail with r(198)).
        let eb = expr.as_bytes();
        let mut iq = false;
        for (idx, &b) in eb.iter().enumerate() {
            if b == b'"' {
                iq = !iq;
                continue;
            }
            if !iq && b == b'(' && idx > 0 && eb[idx - 1].is_ascii_whitespace() {
                let prev = eb[..idx]
                    .iter()
                    .rposition(|c| !c.is_ascii_whitespace())
                    .map(|p| eb[p]);
                if let Some(pb) = prev
                    && (pb.is_ascii_alphanumeric() || pb == b'_' || pb == b')')
                {
                    return Err(SessionError::runtime(198, format!("invalid '{expr}'")));
                }
            }
        }
        crate::runtime::expr::parse_expr(expr)?;
    }
    if chunks.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }

    let has_any_paren = chunks.iter().any(|(is_p, _)| *is_p);
    let mut eqs = Vec::with_capacity(chunks.len());
    for (idx, (is_paren, text)) in chunks.iter().enumerate() {
        if *is_paren {
            if text.is_empty() {
                return Err(SessionError::runtime(101, "empty equation specification"));
            }
        } else if has_any_paren
            && idx + 1 == chunks.len()
            && !trailing_bare_looks_like_eq(session, text)
        {
            return Err(SessionError::runtime(
                198,
                format!("unexpected syntax `{text}`"),
            ));
        }
        for eq in parse_paren_eqs(session, text)? {
            if eq.offset_var.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option offset() not allowed in equation specification",
                ));
            }
            eqs.push(eq);
        }
    }

    // Enforce Stata's equation-name uniqueness rules: explicit duplicates fail with r(198),
    // while implicit duplicate depvar names get disambiguated with their 1-based index (`2y1`, `3y1`).
    let mut seen_eqnames: BTreeSet<String> = BTreeSet::new();
    for (idx, eq) in eqs.iter_mut().enumerate() {
        if eq.has_explicit_name {
            if !seen_eqnames.insert(eq.eq_name.clone()) {
                return Err(SessionError::runtime(
                    198,
                    format!("equation name {} already defined", eq.eq_name),
                ));
            }
        } else {
            if seen_eqnames.contains(&eq.eq_name) {
                let base = eq.eq_name.clone();
                let mut n_pref = idx + 1;
                let mut cand = format!("{n_pref}{base}");
                while seen_eqnames.contains(&cand) {
                    n_pref += 1;
                    cand = format!("{n_pref}{base}");
                }
                eq.eq_name = cand;
            }
            seen_eqnames.insert(eq.eq_name.clone());
        }
    }
    let m_eq = eqs.len();

    // Parse all equation RHS varlists + extra exog/inst/endog lists
    let mut parsed_rhs = Vec::with_capacity(m_eq);
    let mut all_vars: Vec<String> = Vec::new();
    for eq in &eqs {
        all_vars.push(eq.depvar.clone());
        let rhs_clean = strip_outer_plain_parens(&eq.rhs_raw);
        let exp_s = expand_plain_wildcards(session.dataset(), rhs_clean)?;
        let pr = parse_factor_varlist(&exp_s)?;
        all_vars.extend(pr.referenced_variables());
        parsed_rhs.push(pr);
    }

    let mut explicit_endog_vec: Vec<String> = Vec::new();
    let mut explicit_endog: BTreeSet<String> = BTreeSet::new();
    if !endog_raw.trim().is_empty() {
        let exp_s = expand_plain_wildcards(session.dataset(), &endog_raw)?;
        for tok in exp_s.split_whitespace() {
            let v = resolve_single_var(session, tok);
            all_vars.push(v.clone());
            if explicit_endog.insert(v.clone()) {
                explicit_endog_vec.push(v);
            }
        }
    }
    let has_explicit_inst = !inst_raw.trim().is_empty();
    let parsed_inst = if has_explicit_inst {
        let exp_s = expand_plain_wildcards(session.dataset(), &inst_raw)?;
        let pr = parse_factor_varlist(&exp_s)?;
        all_vars.extend(pr.referenced_variables());
        Some(pr)
    } else {
        None
    };
    let parsed_exog_opt = if !exog_raw.trim().is_empty() {
        let exp_s = expand_plain_wildcards(session.dataset(), &exog_raw)?;
        let pr = parse_factor_varlist(&exp_s)?;
        all_vars.extend(pr.referenced_variables());
        Some(pr)
    } else {
        None
    };

    materialize_ts_columns(session, &all_vars)?;
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: all_vars,
            required_any_type_vars: Vec::new(),
            weight: weight.clone(),
        },
    )?;
    let n = sample.n_kept();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let w_kind = weight.as_ref().map(|w| w.kind);
    let mut w = sample
        .weights()
        .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    if w_kind == Some(WeightKind::Analytic) {
        let wsum: f64 = w.iter().sum();
        if wsum > 0.0 {
            let sc = (n as f64) / wsum;
            for wi in &mut w {
                *wi *= sc;
            }
        }
    }
    let all_rows: Vec<usize> = (0..n).collect();
    let n_eff = effective_n(&w, &all_rows, w_kind);

    // Expand each equation's design matrix and screen collinearity per equation
    let mut eq_exps = Vec::with_capacity(m_eq);
    let mut eq_kept = Vec::with_capacity(m_eq);
    let mut eq_x = Vec::with_capacity(m_eq);
    let mut eq_y = Vec::with_capacity(m_eq);
    let mut depvars = Vec::with_capacity(m_eq);
    let mut eq_names = Vec::with_capacity(m_eq);
    let mut endog_order: Vec<String> = Vec::new();
    let mut endog_set: BTreeSet<String> = BTreeSet::new();

    for (m, eq) in eqs.iter().enumerate() {
        let mut exp = expand_design_matrix(
            session.dataset(),
            &sample,
            &parsed_rhs[m],
            &eq.eq_name,
            !eq.noconstant,
        )?;
        let kept = screen_collinear(&mut exp, &all_rows, &w, false);
        let xm = gather_x(&exp, &all_rows, &kept);
        let ym = extract_numeric_vec(session.dataset(), &eq.depvar, sample.kept_rows())?;
        if matches!(method, SysMethod::ThreeSls | SysMethod::TwoSls)
            && endog_set.insert(eq.depvar.clone())
        {
            endog_order.push(eq.depvar.clone());
        }
        depvars.push(eq.depvar.clone());
        eq_names.push(eq.eq_name.clone());
        eq_exps.push(exp);
        eq_kept.push(kept);
        eq_x.push(xm);
        eq_y.push(ym);
    }
    for v in &explicit_endog_vec {
        if endog_set.insert(v.clone()) {
            endog_order.push(v.clone());
        }
    }

    // Collect exogenous instrument terms (`e(exog)`):
    // When `inst()` is specified, expand its factor/interaction terms and classify RHS columns
    // term-by-term (so `inst(c.x1#c.x2)` does NOT treat `x1` or `x2` individually as exogenous).
    // Order `e(endog)` equation-by-equation (each eq's depvar followed by its endogenous RHS terms).
    let mut exog_names: Vec<String> = Vec::new();
    let mut exog_seen: BTreeSet<String> = BTreeSet::new();
    let mut inst_term_keys: BTreeSet<String> = BTreeSet::new();
    let z_inst_expanded = if let Some(ref pi) = parsed_inst {
        Some(expand_design_matrix(
            session.dataset(),
            &sample,
            pi,
            "",
            false,
        )?)
    } else {
        None
    };

    if let Some(ref z_exp) = z_inst_expanded {
        for col in &z_exp.spec.columns {
            if matches!(col.components.as_slice(), [FittedComponent::Constant]) {
                continue;
            }
            inst_term_keys.insert(canonical_term_key(col));
            let clean = canonical_col_term(col);
            if !col.is_empty && !col.is_duplicate && exog_seen.insert(clean.clone()) {
                exog_names.push(clean);
            }
        }
        if matches!(method, SysMethod::ThreeSls | SysMethod::TwoSls) {
            endog_order.clear();
            endog_set.clear();
            for (m, eq) in eqs.iter().enumerate() {
                if endog_set.insert(eq.depvar.clone()) {
                    endog_order.push(eq.depvar.clone());
                }
                for col in &eq_exps[m].spec.columns {
                    if matches!(col.components.as_slice(), [FittedComponent::Constant])
                        || col.is_base
                        || col.is_omitted
                    {
                        continue;
                    }
                    let key = canonical_term_key(col);
                    if !inst_term_keys.contains(&key) {
                        let clean = canonical_col_term(col);
                        if endog_set.insert(clean.clone()) {
                            endog_order.push(clean);
                        }
                    }
                }
            }
            for v in &explicit_endog_vec {
                if endog_set.insert(v.clone()) {
                    endog_order.push(v.clone());
                }
            }
        }
    } else {
        for exp in &eq_exps {
            for col in &exp.spec.columns {
                if matches!(col.components.as_slice(), [FittedComponent::Constant]) {
                    continue;
                }
                if !column_references_any(col, &endog_set) {
                    let clean_term = canonical_col_term(col);
                    if exog_seen.insert(clean_term.clone()) {
                        exog_names.push(clean_term);
                    }
                }
            }
        }
        if let Some(ref pe) = parsed_exog_opt {
            let z_ex = expand_design_matrix(session.dataset(), &sample, pe, "", false)?;
            for col in &z_ex.spec.columns {
                if matches!(col.components.as_slice(), [FittedComponent::Constant])
                    || col.is_empty
                    || col.is_duplicate
                {
                    continue;
                }
                if !column_references_any(col, &endog_set) {
                    let clean_term = canonical_col_term(col);
                    if exog_seen.insert(clean_term.clone()) {
                        exog_names.push(clean_term);
                    }
                }
            }
        }
    }

    // Build projected regressor matrices `x_hat[m]`: for SUR/OLS `x_hat[m] = x[m]`;
    // for 3SLS/2SLS check Stata's order condition first (r(481)), then build the full
    // factor/interaction instrument matrix `Z` (omitting constant iff global `noconstant` is set)
    // and project endogenous columns onto `Z`, keeping purely exogenous and constant columns intact.
    let x_hat: Vec<Vec<f64>> = if matches!(method, SysMethod::ThreeSls | SysMethod::TwoSls) {
        // Black-box Stata 19.5: order condition compares non-constant exogenous count against
        // non-constant expanded RHS terms per equation (independent of global `noconstant`,
        // which omits `_cons` from the instrument list while keeping equation constants).
        let exog_avail = exog_names.len();
        for (m, eq) in eqs.iter().enumerate() {
            let n_rhs_m = eq_exps[m]
                .spec
                .columns
                .iter()
                .filter(|col| {
                    !matches!(col.components.as_slice(), [FittedComponent::Constant])
                        && !col.is_empty
                        && !col.is_duplicate
                })
                .count();
            if exog_avail < n_rhs_m {
                return Err(SessionError::runtime(
                    481,
                    format!(
                        "equation {} is not identified -- does not meet order conditions",
                        eq.eq_name
                    ),
                ));
            }
        }

        let mut z_raw_cols: Vec<Vec<f64>> = Vec::new();
        let mut z_raw_specs: Vec<Option<FittedColumnSpec>> = Vec::new();
        let mut z_factor_min_level: BTreeMap<String, i64> = BTreeMap::new();
        let mut record_factor_mins = |levels_map: &BTreeMap<String, Vec<i64>>| {
            for (var, lvls) in levels_map {
                if let Some(&min_lvl) = lvls.first() {
                    z_factor_min_level.entry(var.clone()).or_insert(min_lvl);
                }
            }
        };
        if let Some(ref z_exp) = z_inst_expanded {
            record_factor_mins(&z_exp.spec.factor_levels);
            for (c, spec) in z_exp.spec.columns.iter().enumerate() {
                if !spec.is_base && !spec.is_omitted {
                    z_raw_cols.push(z_exp.full_columns[c].clone());
                    z_raw_specs.push(Some(spec.clone()));
                }
            }
        } else {
            for m in 0..m_eq {
                record_factor_mins(&eq_exps[m].spec.factor_levels);
                for &c in &eq_kept[m] {
                    let spec = &eq_exps[m].spec.columns[c];
                    let is_cons = matches!(spec.components.as_slice(), [FittedComponent::Constant]);
                    if !is_cons && !column_references_any(spec, &endog_set) {
                        z_raw_cols.push(eq_exps[m].full_columns[c].clone());
                        z_raw_specs.push(Some(spec.clone()));
                    }
                }
            }
            if let Some(ref pe) = parsed_exog_opt {
                let z_exp = expand_design_matrix(session.dataset(), &sample, pe, "", false)?;
                record_factor_mins(&z_exp.spec.factor_levels);
                for (c, spec) in z_exp.spec.columns.iter().enumerate() {
                    if !spec.is_base && !spec.is_omitted {
                        z_raw_cols.push(z_exp.full_columns[c].clone());
                        z_raw_specs.push(Some(spec.clone()));
                    }
                }
            }
        }
        if !global_noconstant {
            z_raw_cols.push(vec![1.0; n]);
            z_raw_specs.push(None);
        }

        // Helpers: continuous-variable multiset and factor-variable set of a column specification.
        let cont_multiset = |spec: &FittedColumnSpec| -> BTreeMap<String, usize> {
            let mut m = BTreeMap::new();
            for comp in &spec.components {
                if let FittedComponent::Continuous { var, .. } = comp {
                    *m.entry(var.clone()).or_insert(0) += 1;
                }
            }
            m
        };
        let factor_var_set = |spec: &FittedColumnSpec| -> BTreeSet<String> {
            let mut s = BTreeSet::new();
            for comp in &spec.components {
                if let FittedComponent::FactorLevel { var, .. } = comp {
                    s.insert(var.clone());
                }
            }
            s
        };

        // Count how many instrument cells share each `(factor_var_set, cont_multiset)` signature
        // before collinearity screening: a single explicitly selected cell (e.g. `0.g4#c.x1`) has
        // count 1 and gets NO automatic base omission, whereas >= 2 cells (`i.g4#c.x1` or
        // `0.g4#c.x1 1.g4#c.x1`) form a factor interaction whose base cell is structurally omitted
        // in the `<endog_j>` 1st-stage regression BEFORE collinearity screening.
        let mut z_group_counts: BTreeMap<(BTreeSet<String>, BTreeMap<String, usize>), usize> =
            BTreeMap::new();
        for z_spec in z_raw_specs.iter().flatten() {
            let fvars = factor_var_set(z_spec);
            if !fvars.is_empty() {
                *z_group_counts
                    .entry((fvars, cont_multiset(z_spec)))
                    .or_insert(0) += 1;
            }
        }

        let z_columns: Vec<&[f64]> = z_raw_cols.iter().map(Vec::as_slice).collect();
        let instruments = Instruments::of(&z_columns, &w);

        let mut projected = Vec::with_capacity(m_eq);
        for m in 0..m_eq {
            let pm = eq_kept[m].len();
            let mut xh = eq_x[m].clone();
            for (j, &c) in eq_kept[m].iter().enumerate() {
                let spec = &eq_exps[m].spec.columns[c];
                let is_cons = matches!(spec.components.as_slice(), [FittedComponent::Constant]);
                let is_endog_col = if is_cons {
                    false
                } else if has_explicit_inst {
                    !inst_term_keys.contains(&canonical_term_key(spec))
                } else {
                    column_references_any(spec, &endog_set)
                };
                if is_endog_col {
                    if spec
                        .components
                        .iter()
                        .any(|comp| matches!(comp, FittedComponent::FactorLevel { .. }))
                    {
                        return Err(SessionError::runtime(
                            198,
                            "1st stage failure: factor variables may not be endogenous",
                        ));
                    }
                    let mut col_j = Vec::with_capacity(n);
                    for i in 0..n {
                        col_j.push(eq_x[m][i * pm + j]);
                    }
                    // Black-box Stata 19.5: each 1st-stage `regress <endog_j> <exog>` structurally
                    // omits any base-level factor-by-continuous interaction cell in `Z` belonging to
                    // a multi-level interaction group (>= 2 cells) whose continuous component
                    // multiset matches `<endog_j>`, BEFORE running collinearity screening.
                    let endog_conts = cont_multiset(spec);
                    let mut keep_raw_indices: Vec<usize> = Vec::with_capacity(z_raw_cols.len());
                    let mut dropped_any = false;
                    for (zc, z_spec_opt) in z_raw_specs.iter().enumerate() {
                        let omit_for_endog = if let Some(z_spec) = z_spec_opt {
                            let fvars = factor_var_set(z_spec);
                            if fvars.is_empty() {
                                false
                            } else {
                                let z_conts = cont_multiset(z_spec);
                                let grp_cnt = z_group_counts
                                    .get(&(fvars, z_conts.clone()))
                                    .copied()
                                    .unwrap_or(0);
                                let all_min_level =
                                    z_spec.components.iter().all(|comp| match comp {
                                        FittedComponent::FactorLevel { var, level, .. } => {
                                            z_factor_min_level.get(var) == Some(level)
                                        }
                                        _ => true,
                                    });
                                grp_cnt >= 2 && all_min_level && z_conts == endog_conts
                            }
                        } else {
                            false
                        };
                        if omit_for_endog {
                            dropped_any = true;
                        } else {
                            keep_raw_indices.push(zc);
                        }
                    }
                    let fitted = if dropped_any {
                        let columns: Vec<&[f64]> =
                            keep_raw_indices.iter().map(|&zc| z_columns[zc]).collect();
                        Instruments::of(&columns, &w).fitted(&col_j)
                    } else {
                        instruments.fitted(&col_j)
                    };
                    for (i, fitted) in fitted.into_iter().enumerate() {
                        xh[i * pm + j] = fitted;
                    }
                }
            }
            projected.push(xh);
        }
        projected
    } else {
        eq_x.clone()
    };

    // Stage 1: equation-by-equation OLS (for SUR/OLS) or 2SLS (for 3SLS/2SLS)
    let mut b_eq: Vec<Vec<f64>> = Vec::with_capacity(m_eq);
    let mut e_eq: Vec<Vec<f64>> = Vec::with_capacity(m_eq);
    for m in 0..m_eq {
        let pm = eq_kept[m].len();
        let xhx = cross(&x_hat[m], &x_hat[m], &w, n, pm, pm);
        let xhy = cross_vec(&x_hat[m], &eq_y[m], &w, n, pm);
        if matches!(method, SysMethod::ThreeSls | SysMethod::TwoSls) && pm > 0 {
            // Normalize `xhx` to unit-diagonal correlation scale so large-scale regressors
            // (e.g. GDP/population alongside 0/1 indicators) never trigger a false r(481).
            let mut diag_s = Vec::with_capacity(pm);
            let mut zero_diag = false;
            for a in 0..pm {
                let d = xhx[a * pm + a];
                if !(d > 0.0 && d.is_finite()) {
                    zero_diag = true;
                    break;
                }
                diag_s.push(d.sqrt());
            }
            let underidentified = if zero_diag {
                true
            } else {
                let mut corr = vec![0.0; pm * pm];
                for a in 0..pm {
                    for c in 0..pm {
                        corr[a * pm + c] = xhx[a * pm + c] / (diag_s[a] * diag_s[c]);
                    }
                }
                let (evals, _) = crate::estimation::ml_common::sym_eigen(&corr, pm);
                let max_ev = evals.iter().copied().fold(0.0f64, f64::max);
                let min_ev = evals.iter().copied().fold(f64::INFINITY, f64::min);
                max_ev <= 0.0 || min_ev <= 1e-12 * max_ev
            };
            if underidentified {
                return Err(SessionError::runtime(
                    481,
                    "equation not identified; must have at least as many instruments not in the regression as there are instrumented variables",
                ));
            }
        }
        let inv = match invert_sym(&xhx, pm) {
            Some(i) => i,
            None => {
                if matches!(method, SysMethod::ThreeSls | SysMethod::TwoSls) {
                    return Err(SessionError::runtime(
                        481,
                        "equation not identified; must have at least as many instruments not in the regression as there are instrumented variables",
                    ));
                }
                sym_invsym_pivoted(&xhx, pm).0
            }
        };
        let bm = mat_vec(&inv, &xhy, pm);
        // Structural residuals ALWAYS use original `eq_x[m]`!
        let mut em = vec![0.0; n];
        for i in 0..n {
            let mut pr = 0.0;
            for j in 0..pm {
                pr += eq_x[m][i * pm + j] * bm[j];
            }
            em[i] = eq_y[m][i] - pr;
        }
        b_eq.push(bm);
        e_eq.push(em);
    }

    let p_counts: Vec<usize> = eq_kept.iter().map(Vec::len).collect();
    let k_act: usize = p_counts.iter().sum();
    let mean_k = (k_act as f64) / (m_eq as f64);

    let compute_sigma = |resids: &[Vec<f64>]| -> Vec<f64> {
        let mut sig = vec![0.0; m_eq * m_eq];
        for r in 0..m_eq {
            for s in r..m_eq {
                let mut dot = 0.0;
                for i in 0..n {
                    dot += w[i] * resids[r][i] * resids[s][i];
                }
                let denom = match dfk {
                    DfkMode::None => n_eff,
                    DfkMode::Dfk => ((n_eff - p_counts[r] as f64) * (n_eff - p_counts[s] as f64))
                        .max(1.0)
                        .sqrt(),
                    DfkMode::Dfk2 => (n_eff - mean_k).max(1.0),
                };
                let val = dot / denom;
                sig[r * m_eq + s] = val;
                sig[s * m_eq + r] = val;
            }
        }
        sig
    };

    // Precompute block cross-products `Xhat_r' W Xhat_s` and `Xhat_r' W y_s`
    let mut xhx_blocks: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); m_eq]; m_eq];
    let mut xhy_blocks: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); m_eq]; m_eq];
    for r in 0..m_eq {
        for s in 0..m_eq {
            xhx_blocks[r][s] = cross(&x_hat[r], &x_hat[s], &w, n, p_counts[r], p_counts[s]);
            xhy_blocks[r][s] = cross_vec(&x_hat[r], &eq_y[s], &w, n, p_counts[r]);
        }
    }

    let solve_gls = |sig: &[f64]| -> Result<(Vec<f64>, Vec<f64>), SessionError> {
        let sig_inv = invert_sym(sig, m_eq).ok_or_else(|| {
            SessionError::runtime(506, "residual covariance matrix Sigma is singular")
        })?;
        let mut lhs = vec![0.0; k_act * k_act];
        let mut rhs = vec![0.0; k_act];
        let mut roff = 0usize;
        for r in 0..m_eq {
            let pr = p_counts[r];
            let mut coff = 0usize;
            for s in 0..m_eq {
                let ps = p_counts[s];
                let w_rs = sig_inv[r * m_eq + s];
                let blk = &xhx_blocks[r][s];
                for a in 0..pr {
                    rhs[roff + a] += w_rs * xhy_blocks[r][s][a];
                    for c in 0..ps {
                        lhs[(roff + a) * k_act + (coff + c)] += w_rs * blk[a * ps + c];
                    }
                }
                coff += ps;
            }
            roff += pr;
        }
        symmetrize(&mut lhs, k_act);
        let v_mat = match invert_sym(&lhs, k_act) {
            Some(inv) => inv,
            None => sym_invsym_pivoted(&lhs, k_act).0,
        };
        let b_vec = mat_vec(&v_mat, &rhs, k_act);
        Ok((b_vec, v_mat))
    };

    let mut sigma_posted = compute_sigma(&e_eq);
    let mut ic = 0usize;
    let (mut b_act, mut v_act) = match method {
        SysMethod::Ols | SysMethod::TwoSls => {
            // Block diagonal using sigma_rr
            let mut sig_diag = vec![0.0; m_eq * m_eq];
            for r in 0..m_eq {
                sig_diag[r * m_eq + r] = sigma_posted[r * m_eq + r];
            }
            solve_gls(&sig_diag)?
        }
        SysMethod::Sure | SysMethod::ThreeSls => {
            let (mut b_cur, mut v_cur) = solve_gls(&sigma_posted)?;
            if iterative {
                for it in 1..=max_iter {
                    let mut new_e = Vec::with_capacity(m_eq);
                    let mut off = 0usize;
                    for m in 0..m_eq {
                        let pm = p_counts[m];
                        let mut em = vec![0.0; n];
                        for i in 0..n {
                            let mut pr = 0.0;
                            for j in 0..pm {
                                pr += eq_x[m][i * pm + j] * b_cur[off + j];
                            }
                            em[i] = eq_y[m][i] - pr;
                        }
                        off += pm;
                        new_e.push(em);
                    }
                    let new_sig = compute_sigma(&new_e);
                    let (b_next, v_next) = solve_gls(&new_sig)?;
                    let diff = b_next
                        .iter()
                        .zip(&b_cur)
                        .map(|(a, b)| (a - b).abs() / (b.abs() + 1.0))
                        .fold(0.0f64, f64::max);
                    ic = it;
                    sigma_posted = new_sig;
                    b_cur = b_next;
                    v_cur = v_next;
                    if diff < 1e-7 {
                        break;
                    }
                }
            }
            (b_cur, v_cur)
        }
    };

    // Final structural residuals for per-equation RSS/MSS/R2/RMSE and LL
    let mut final_resids = Vec::with_capacity(m_eq);
    let mut off = 0usize;
    for m in 0..m_eq {
        let pm = p_counts[m];
        let mut em = vec![0.0; n];
        for i in 0..n {
            let mut pr = 0.0;
            for j in 0..pm {
                pr += eq_x[m][i * pm + j] * b_act[off + j];
            }
            em[i] = eq_y[m][i] - pr;
        }
        off += pm;
        final_resids.push(em);
    }

    // Log-likelihood from ML residual covariance `E'E / N`
    let mut sig_ml = vec![0.0; m_eq * m_eq];
    for r in 0..m_eq {
        for s in r..m_eq {
            let dot: f64 = (0..n)
                .map(|i| w[i] * final_resids[r][i] * final_resids[s][i])
                .sum();
            let v = dot / n_eff;
            sig_ml[r * m_eq + s] = v;
            sig_ml[s * m_eq + r] = v;
        }
    }
    let (evals_sig, _) = crate::estimation::ml_common::sym_eigen(&sig_ml, m_eq);
    let ln_det_sig: f64 = evals_sig.iter().map(|&ev| ev.max(1e-300).ln()).sum();
    let ll =
        -0.5 * n_eff * ((m_eq as f64) * (1.0 + (2.0 * std::f64::consts::PI).ln()) + ln_det_sig);

    // Embed into full stripes
    let mut k_total = 0usize;
    let mut act_cols = Vec::with_capacity(k_act);
    for m in 0..m_eq {
        for &c in &eq_kept[m] {
            act_cols.push(k_total + c);
        }
        k_total += eq_exps[m].spec.n_cols();
    }
    let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
    let spec_refs: Vec<_> = eq_exps.iter().map(|e| &e.spec).collect();
    let design = combine_designs(&eq_names[0], &spec_refs, Vec::new());
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();
    let (_, rank_act) = sym_invsym_pivoted(&v_act, k_act);

    let df_r = (m_eq as f64) * n_eff - (k_act as f64);
    let dfk2_adj = match dfk {
        DfkMode::Dfk2 => (n_eff - mean_k).max(1.0),
        DfkMode::None | DfkMode::Dfk => n_eff,
    };
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", m_eq as f64);
    put(&mut scalars, "k_eform", m_eq as f64);
    put(&mut scalars, "k_autoCns", 0.0);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "dfk2_adj", dfk2_adj);
    if matches!(method, SysMethod::Sure | SysMethod::ThreeSls) {
        put(&mut scalars, "ll", ll);
    } else if matches!(method, SysMethod::Ols) {
        let ll_ols: f64 = (0..m_eq)
            .map(|m| {
                let v = sig_ml[m * m_eq + m].max(1e-300);
                -0.5 * n_eff * (1.0 + (2.0 * std::f64::consts::PI * v).ln())
            })
            .sum();
        put(&mut scalars, "ll", ll_ols);
    }
    put(&mut scalars, "ic", ic as f64);
    if small {
        put(&mut scalars, "df_r", df_r);
    }

    // Per-equation fit statistics
    let mut col_off = 0usize;
    for m in 0..m_eq {
        let eq_k = eq_exps[m].spec.n_cols();
        let has_cons = !eqs[m].noconstant;
        let rss: f64 = (0..n).map(|i| w[i] * final_resids[m][i].powi(2)).sum();
        let wsum: f64 = w.iter().sum();
        let y_mean = if has_cons {
            eq_y[m].iter().zip(&w).map(|(yi, wi)| yi * wi).sum::<f64>() / wsum.max(1.0)
        } else {
            0.0
        };
        let tss: f64 = (0..n).map(|i| w[i] * (eq_y[m][i] - y_mean).powi(2)).sum();
        let mss = tss - rss;
        let r2 = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };
        let rmse_denom = if small {
            (n_eff - p_counts[m] as f64).max(1.0)
        } else {
            n_eff
        };
        let rmse = (rss / rmse_denom).sqrt();

        let non_cons_m: Vec<usize> = eq_kept[m]
            .iter()
            .map(|&c| col_off + c)
            .filter(|&c| {
                !matches!(
                    design.columns[c].components.as_slice(),
                    [FittedComponent::Constant]
                )
            })
            .collect();
        let (w_stat, w_df) = wald(&b_full, &v_full, k_total, &non_cons_m);
        let idx1 = m + 1;
        put(
            &mut scalars,
            &format!("cons_{idx1}"),
            if has_cons { 1.0 } else { 0.0 },
        );
        put(&mut scalars, &format!("df_m{idx1}"), w_df as f64);
        put(&mut scalars, &format!("rss_{idx1}"), rss);
        put(&mut scalars, &format!("mss_{idx1}"), mss);
        put(&mut scalars, &format!("rmse_{idx1}"), rmse);
        put(&mut scalars, &format!("r2_{idx1}"), r2);
        if small {
            let f_val = if w_df > 0 {
                w_stat / (w_df as f64)
            } else {
                f64::NAN
            };
            put(&mut scalars, &format!("F_{idx1}"), f_val);
            put(
                &mut scalars,
                &format!("p_{idx1}"),
                f_tail(w_df as f64, df_r, f_val),
            );
        } else {
            put(&mut scalars, &format!("chi2_{idx1}"), w_stat);
            put(
                &mut scalars,
                &format!("p_{idx1}"),
                chi2_tail(w_df as f64, w_stat),
            );
        }
        col_off += eq_k;
    }

    // Optional Breusch-Pagan test of independence (`corr` option on `sureg`)
    if want_corr {
        let (bp, df_bp) = compute_sureg_bp(&sigma_posted, m_eq, n_eff);
        put(&mut scalars, "chi2_bp", bp);
        put(&mut scalars, "df_bp", df_bp);
    }

    // e(Sigma) matrix
    let sig_stripes: Vec<(String, String)> = eq_names
        .iter()
        .map(|eq| (String::new(), eq.clone()))
        .collect();
    let sig_mat = StataMatrix::new(
        m_eq,
        m_eq,
        sig_stripes.clone(),
        sig_stripes,
        sigma_posted
            .iter()
            .map(|&v| MatrixCell::Finite(v))
            .collect(),
    );
    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert("Sigma".to_string(), sig_mat);

    let method_str = match method {
        SysMethod::Sure if is_mvreg => "mvreg",
        SysMethod::Sure if cmd == "sureg" && iterative => "isure",
        SysMethod::Sure => "sure",
        SysMethod::ThreeSls => "3sls",
        SysMethod::TwoSls => "2sls",
        SysMethod::Ols => "ols",
    };
    let title = if cmd == "sureg" {
        "Seemingly unrelated regression"
    } else {
        match method {
            SysMethod::ThreeSls => "Three-stage least-squares regression",
            SysMethod::TwoSls => "Two-stage least-squares regression",
            SysMethod::Sure => "Seemingly unrelated regression",
            SysMethod::Ols => "Ordinary least-squares regression",
        }
    };
    let dep_str = depvars.join(" ");
    let eq_str = eq_names.join(" ");
    let exog_str = exog_names.join(" ");
    let endog_str: String = endog_order.join(" ");

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", cmd),
            ("cmdline", &format!("{cmd} {}", rest.trim())),
            ("depvar", &dep_str),
            ("eqnames", &eq_str),
            ("exog", &exog_str),
            ("method", method_str),
            ("vce", "unadjusted"),
            ("corr", "unstructured"),
            ("predict", "reg3_p"),
            ("title", title),
            ("properties", "b V"),
        ],
    );
    let mdef = eq_names
        .iter()
        .map(|eq| format!("predict(xb equation({eq}))"))
        .collect::<Vec<_>>()
        .join(" ");
    macros.insert("marginsdefault".to_string(), mdef);
    macros.insert("marginsok".to_string(), "XB default".to_string());
    macros.insert(
        "marginsnotok".to_string(),
        "stdp Residuals stddp".to_string(),
    );
    if !endog_str.is_empty() {
        macros.insert("endog".to_string(), endog_str);
    }
    if small {
        macros.insert("small".to_string(), "small".to_string());
    }
    match dfk {
        DfkMode::Dfk => {
            macros.insert("dfk".to_string(), "dfk".to_string());
        }
        DfkMode::Dfk2 => {
            macros.insert("dfk".to_string(), "dfk2".to_string());
        }
        DfkMode::None => {}
    }
    put_weight_macros(&mut macros, weight.as_ref());

    // Suppress unused mut warning
    let _ = (&mut b_act, &mut v_act);

    let res = EstimationResult {
        cmd: cmd.to_string(),
        depvar: dep_str,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: small,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    let table = res.coefficient_table_with_eform(level, display.eform);
    let mut eqs: Vec<&str> = Vec::new();
    for (eq, _) in &table.col_stripes {
        if eq != "/" && !eqs.contains(&eq.as_str()) {
            eqs.push(eq.as_str());
        }
    }
    let k_eform = eqs.len().max(1) as f64;
    res.publish_owned_with_display(session, level, display)?;
    let r = session.r_returns_mut();
    r.clear();
    if !display.notable {
        r.set_matrix("table", table);
        r.set_scalar("level", crate::session::StataScalar::from_f64(level));
        r.set_scalar("k_eform", crate::session::StataScalar::from_f64(k_eform));
    }
    Ok(())
}

/// Strip redundant balanced outer parentheses around a plain RHS varlist (e.g.
/// `sureg (eq1: y1 = (x1 x2))`), leaving operator groups like `(x1 x2)#i.g` untouched.
fn strip_outer_plain_parens(raw: &str) -> &str {
    let mut s = raw.trim();
    while s.starts_with('(') && s.ends_with(')') {
        let mut depth = 0usize;
        let mut wraps_all = true;
        for (idx, b) in s.bytes().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && idx + 1 < s.len() {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all && depth == 0 {
            let inner = s[1..s.len() - 1].trim();
            if inner.is_empty() {
                break;
            }
            s = inner;
        } else {
            break;
        }
    }
    s
}

#[cfg(test)]
mod aie279_heckprobit_hessian_tests {
    use super::*;
    use crate::estimation::heavy_math::neg_hessian_from_grad;

    #[test]
    fn heckprobit_analytic_hessian_matches_fd_across_regimes() {
        let n = 14usize;
        let px = 3usize;
        let pz = 4usize;
        let x: Vec<f64> = (0..n)
            .flat_map(|i| {
                let f = i as f64;
                [1.0, (f - 6.0) * 0.25, (f * 1.1).cos() * 0.7]
            })
            .collect();
        let z: Vec<f64> = (0..n)
            .flat_map(|i| {
                let f = i as f64;
                [
                    1.0,
                    (f - 6.0) * 0.25,
                    (f * 1.1).cos() * 0.7,
                    (f * 0.7).sin() * 0.9,
                ]
            })
            .collect();
        let sel = vec![
            true, false, true, true, false, true, false, true, true, true, false, true, true, false,
        ];
        let y = vec![
            true, false, false, true, false, false, false, true, false, true, false, true, false,
            false,
        ];
        let w = vec![
            1.0, 2.0, 1.5, 1.0, 0.5, 1.2, 1.0, 1.8, 1.0, 1.0, 2.5, 1.0, 0.8, 1.0,
        ];
        let off_x = vec![0.05; n];
        let off_z = vec![-0.05; n];
        let prob = HeckprobitMl {
            x: &x,
            z: &z,
            y: &y,
            sel: &sel,
            w: &w,
            off_x: &off_x,
            off_z: &off_z,
            n,
            px,
            pz,
        };
        let gradient = |b: &[f64]| {
            let mut sum = vec![0.0; px + pz + 1];
            for (row, w) in prob.scores(b).chunks_exact(px + pz + 1).zip(&w) {
                sum.iter_mut().zip(row).for_each(|(s, r)| *s += w * r);
            }
            sum
        };
        for &athrho in &[-1.1, -0.3, 0.0, 0.45, 1.4] {
            let b = vec![-0.2, 0.4, -0.3, 0.25, 0.35, -0.2, 0.5, athrho];
            let d = prob.derivs(&b);
            let ll_ref = prob.loglik(&b);
            let grad_ref = gradient(&b);
            let nh_fd = neg_hessian_from_grad(&b, gradient);
            assert!((d.ll - ll_ref).abs() < 1e-12, "athrho={athrho} ll");
            for (j, (&got, &want)) in d.grad.iter().zip(&grad_ref).enumerate() {
                assert!(
                    (got - want).abs() < 1e-11,
                    "athrho={athrho} grad[{j}]: {got} vs {want}",
                );
            }
            for (idx, (&got, &want)) in d.neg_h.iter().zip(&nh_fd).enumerate() {
                assert!(
                    (got - want).abs() < 1e-6,
                    "athrho={athrho} neg_h[{idx}]: {got} vs {want}",
                );
            }
        }
    }
}

#[cfg(test)]
mod aie279_heckman_one_pass_tests {
    use super::*;
    use crate::estimation::heavy_math::neg_hessian_from_grad;

    #[test]
    fn inv_mills_of_several_arguments_is_bit_identical() {
        let grid = (-90_000..90_000).map(|i| f64::from(i) * 1e-3 / 7.0);
        let edges = [0.662_912_6, 6.0, 38.5, -0.0, f64::INFINITY, f64::NAN];
        let near = edges.map(|z| [z, -z, z.next_up(), z.next_down()]).concat();
        for z in grid.chain(near) {
            // Close to each other, and in different branches.
            for steps in [1e-9, 0.3] {
                let z: [f64; 8] = std::array::from_fn(|e| z + steps * e as f64);
                for (z, new) in z.iter().zip(inv_mills_each(&z)) {
                    let old = inv_mills(*z);
                    assert!(
                        old.to_bits() == new.to_bits() || (old.is_nan() && new.is_nan()),
                        "{z}: {old} vs {new}"
                    );
                }
            }
        }
    }

    /// The gradient as one sum over whole-row scores, which the finite differences called at
    /// every point.
    fn grad_vec(prob: &HeckmanMl<'_>, b: &[f64]) -> Vec<f64> {
        let mut grad = vec![0.0; b.len()];
        for i in 0..prob.n {
            let (_, gi) = prob.obs_ll_and_grad(i, b);
            for (sum, g) in grad.iter_mut().zip(&gi) {
                *sum += prob.w[i] * g;
            }
        }
        grad
    }

    #[test]
    fn heckman_one_pass_matches_repeated_gradients_bit_for_bit() {
        let n = 83usize;
        let wave = |i: usize, f: f64| (i as f64 * f).sin();
        for (px, pz) in [(1, 1), (4, 2), (3, 6), (0, 3), (3, 0)] {
            let x: Vec<f64> = (0..n * px).map(|i| wave(i, 1.7) * 1.3).collect();
            let mut z: Vec<f64> = (0..n * pz)
                .map(|i| if i % 5 == 0 { 0.0 } else { wave(i, 2.3) })
                .collect();
            // Outside the parameter space the gradient is zero also for non-finite data.
            if pz == 3 {
                (z[5], z[pz + 1]) = (f64::INFINITY, f64::NAN);
            }
            let y: Vec<f64> = (0..n).map(|i| wave(i, 0.9) * 2.0).collect();
            let sel: Vec<bool> = (0..n).map(|i| i % 3 != 1).collect();
            let off: Vec<f64> = (0..n).map(|i| wave(i, 0.4) * 0.2).collect();
            let unit = vec![1.0; n];
            let mixed: Vec<f64> = (0..n).map(|i| [0.0, 0.7, 3.0][i % 3]).collect();
            for w in [&unit, &mixed] {
                let prob = HeckmanMl {
                    x: &x,
                    z: &z,
                    y: &y,
                    sel: &sel,
                    w,
                    off_x: &off,
                    off_z: &off,
                    n,
                    px,
                    pz,
                    threads: 3,
                };
                // The next three sit at the edge of the parameter space, where moving one
                // coefficient leaves it and the gradient there is zero, and the last outside it.
                let edge = (1.0_f64 - 1e-14).sqrt().atanh();
                let inside = [(0.4, -0.2), (-2.0, 1.0), (0.0, 0.0)];
                let at_edge = [(edge, 0.0), (0.3, 30.0 - 1e-6), (0.3, -30.0), (0.3, 31.0)];
                for (athrho, lnsig) in inside.into_iter().chain(at_edge) {
                    let mut b: Vec<f64> = (0..px + pz).map(|j| wave(j, 1.1) * 0.6).collect();
                    b.extend([athrho, lnsig]);
                    let old_h = neg_hessian_from_grad(&b, |at| grad_vec(&prob, at));
                    let (grad, neg_h) = prob.grad_and_neg_hessian(&b);
                    let old = [grad_vec(&prob, &b), old_h].concat();
                    let new = [grad, neg_h].concat();
                    for (i, (old, new)) in old.iter().zip(&new).enumerate() {
                        assert!(
                            old.to_bits() == new.to_bits() || (old.is_nan() && new.is_nan()),
                            "px={px} pz={pz} at ({athrho}, {lnsig}) [{i}]: {old} vs {new}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod aie279_biprobit_clogit_tests {
    use super::*;
    use crate::estimation::heavy_math::neg_hessian_from_grad;

    fn wave(i: usize, f: f64) -> f64 {
        (i as f64 * f).sin()
    }

    /// Continuous values with every third one set to zero, and a last column of ones.
    fn regressors(n: usize, p: usize, f: f64) -> Vec<f64> {
        let value = |i: usize| match i {
            _ if i % p == p - 1 => 1.0,
            _ if i.is_multiple_of(3) => 0.0,
            _ => wave(i, f) * 1.4,
        };
        (0..n * p).map(value).collect()
    }

    fn assert_same_bits(old: &[f64], new: &[f64], what: &str) {
        assert_eq!(old.len(), new.len(), "{what}");
        for (i, (old, new)) in old.iter().zip(new).enumerate() {
            assert!(
                old.to_bits() == new.to_bits(),
                "{what} [{i}]: {old} vs {new}"
            );
        }
    }

    /// A row's log likelihood and gradient, as evaluated before the points shared any work.
    fn biprobit_row(prob: &BiprobitMl<'_>, i: usize, b: &[f64]) -> (f64, Vec<f64>) {
        let (p1, p2) = (prob.p1, prob.p2);
        let mut g = vec![0.0; p1 + p2 + 1];
        let rho = b[p1 + p2].tanh();
        let omr2 = 1.0 - rho * rho;
        let r1 = &prob.x1[i * p1..(i + 1) * p1];
        let r2 = &prob.x2[i * p2..(i + 1) * p2];
        let mut e1 = prob.off1[i];
        for j in 0..p1 {
            e1 += r1[j] * b[j];
        }
        let mut e2 = prob.off2[i];
        for j in 0..p2 {
            e2 += r2[j] * b[p1 + j];
        }
        let q1 = if prob.y1[i] { 1.0 } else { -1.0 };
        let q2 = if prob.y2[i] { 1.0 } else { -1.0 };
        let (a, c, r) = (q1 * e1, q2 * e2, q1 * q2 * rho);
        let pr = bvn_cdf(a, c, r);
        if !(pr > 1e-300 && pr.is_finite()) {
            return (f64::NEG_INFINITY, g);
        }
        let (da, dc, dr) = bvn_cdf_derivs(a, c, r);
        for j in 0..p1 {
            g[j] = q1 * da / pr * r1[j];
        }
        for j in 0..p2 {
            g[p1 + j] = q2 * dc / pr * r2[j];
        }
        g[p1 + p2] = q1 * q2 * omr2 * dr / pr;
        (pr.ln(), g)
    }

    fn biprobit_ll_and_grad(prob: &BiprobitMl<'_>, b: &[f64]) -> (f64, Vec<f64>) {
        let (mut ll, mut grad) = (0.0, vec![0.0; b.len()]);
        for i in 0..prob.n {
            let (li, gi) = biprobit_row(prob, i, b);
            ll += prob.w[i] * li;
            for (sum, g) in grad.iter_mut().zip(&gi) {
                *sum += prob.w[i] * g;
            }
        }
        (ll, grad)
    }

    /// The log likelihood and scores keep every bit, and the Hessian is that of the gradient, to
    /// the accuracy of central differences.
    #[test]
    fn biprobit_derivatives_match_the_row_formulas() {
        let n = 61usize;
        let y1: Vec<bool> = (0..n).map(|i| wave(i, 0.9) > 0.1).collect();
        let other: Vec<bool> = (0..n).map(|i| wave(i, 2.1) > -0.4).collect();
        let off1: Vec<f64> = (0..n).map(|i| wave(i, 0.4) * 0.2).collect();
        let off2: Vec<f64> = (0..n).map(|i| wave(i, 0.7) * 0.1).collect();
        let unit = vec![1.0; n];
        let mixed: Vec<f64> = (0..n).map(|i| [0.0, 0.7, 3.0][i % 3]).collect();
        // The closed form of `Phi_2` at zero and both of its quadratures. Where the correlation is
        // almost one, outcomes that differ have no probability.
        let inside = [0.0, 0.4, -1.1, 1.9, -2.2].map(|t| (&other, t));
        let near_one = [3.5, 7.0, 9.0, 11.0, 13.9].map(|t| (&y1, t));
        for (p1, p2) in [(1, 1), (4, 2), (3, 7)] {
            let (x1, x2) = (regressors(n, p1, 1.7), regressors(n, p2, 2.3));
            for (w, (y2, athrho)) in [&unit, &mixed]
                .into_iter()
                .flat_map(|w| inside.into_iter().chain(near_one).map(move |at| (w, at)))
            {
                let prob = BiprobitMl {
                    x1: &x1,
                    x2: &x2,
                    y1: &y1,
                    y2,
                    w,
                    off1: &off1,
                    off2: &off2,
                    n,
                    p1,
                    p2,
                    nonzero: None,
                    threads: 1,
                };
                let what = format!("p1={p1} p2={p2} athrho={athrho}");
                let mut b: Vec<f64> = (0..p1 + p2).map(|j| wave(j + 1, 1.1) * 0.6).collect();
                // The second index is an exact zero in some rows.
                b[p1 + p2 - 1] = 0.0;
                b.push(athrho);

                let (ll, grad) = biprobit_ll_and_grad(&prob, &b);
                let neg_h = neg_hessian_from_grad(&b, |at| biprobit_ll_and_grad(&prob, at).1);
                let new = prob.derivs(&b);
                assert!(ll.is_finite(), "{what}");
                assert_same_bits(&[ll, ll], &[new.ll, prob.loglik(&b)], &what);
                let rows: Vec<f64> = (0..n).flat_map(|i| biprobit_row(&prob, i, &b).1).collect();
                assert_same_bits(&rows, &prob.scores(&b), &what);
                for (old, new, tol) in [(&grad, &new.grad, 1e-12), (&neg_h, &new.neg_h, 1e-6)] {
                    for (i, (old, new)) in old.iter().zip(new).enumerate() {
                        let close = (old - new).abs() <= tol * (1.0 + old.abs());
                        assert!(close, "{what} [{i}]: {old} vs {new}");
                    }
                }
            }
        }
    }

    /// Designs of factor levels give the same bits with and without their zeros.
    #[test]
    fn biprobit_without_the_zeros_matches_the_full_rows() {
        let n = 157usize;
        let (p1, p2) = (11, 7);
        let levels = |p: usize, f: usize| {
            let mut x = vec![0.0; n * p];
            for (i, row) in x.chunks_exact_mut(p).enumerate() {
                (row[0], row[1 + i * f % (p - 2)], row[p - 1]) = (wave(i, 1.7), 1.0, 1.0);
            }
            x
        };
        let (mut x1, x2) = (levels(p1, 3), levels(p2, 4));
        let outcomes = [0.9, 2.1].map(|f| (0..n).map(|i| wave(i, f) > 0.1).collect::<Vec<_>>());
        let off: Vec<f64> = (0..n).map(|i| wave(i, 0.4) * 0.2).collect();
        let w: Vec<f64> = (0..n).map(|i| [1.0, 0.0, 0.7, 3.0][i % 4]).collect();
        for (odd, scale) in [(None, 1.0), (Some(-0.0), 1.0), (Some(1e200), 1e-201)] {
            if let Some(v) = odd {
                x1[2 * p1 + 3] = v;
            }
            let mut b: Vec<f64> = (0..p1 + p2).map(|j| wave(j + 1, 1.1) * 0.6).collect();
            b[3] *= scale;
            b.push(0.4);
            let nonzero = [
                DesignRows::nonzero_of(&x1, n, p1),
                DesignRows::nonzero_of(&x2, n, p2),
            ];
            assert!(DesignRows::mostly_zeros(&[&x1, &x2], p1 + p2));
            let [full, few] = [None, Some(nonzero)].map(|nonzero| {
                let prob = BiprobitMl {
                    x1: &x1,
                    x2: &x2,
                    y1: &outcomes[0],
                    y2: &outcomes[1],
                    w: &w,
                    off1: &off,
                    off2: &off,
                    n,
                    p1,
                    p2,
                    nonzero,
                    threads: 1,
                };
                let MlDerivs { ll, grad, neg_h } = prob.derivs(&b);
                assert!(ll.is_finite());
                [vec![ll, prob.loglik(&b)], grad, neg_h].concat()
            });
            assert_same_bits(&full, &few, &format!("{odd:?}"));
        }
    }

    /// A row whose outcomes have no probability ends the evaluation.
    #[test]
    fn biprobit_rows_without_probability() {
        for athrho in [0.2, 9.0] {
            let prob = BiprobitMl {
                x1: &[1.0; 2],
                x2: &[1.0; 2],
                y1: &[true, true],
                y2: &[true, false],
                w: &[1.0, 2.0],
                off1: &[0.0, -45.0],
                off2: &[0.0; 2],
                n: 2,
                p1: 1,
                p2: 1,
                nonzero: None,
                threads: 1,
            };
            let derivs = prob.derivs(&[0.0, 0.3, athrho]);
            assert_eq!(derivs.ll, f64::NEG_INFINITY);
            assert!(derivs.grad.iter().chain(&derivs.neg_h).all(|v| *v == 0.0));
        }
    }

    /// The recursion over full matrices, without a separate case for one choice per group. The
    /// sums are over the regressors `z`, and the row indexes `etas` are given.
    fn dp_reference(z: &[f64], etas: &[f64], d: usize, p: usize) -> (f64, Vec<f64>, Vec<f64>) {
        let ng = etas.len();
        let max_eta = etas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (mut b_dp, mut d_dp) = (vec![0.0; d + 1], vec![0.0; (d + 1) * p]);
        let mut h_dp = vec![0.0; (d + 1) * p * p];
        b_dp[0] = 1.0;
        let mut log_scale = 0.0;
        for (idx, eta) in etas.iter().enumerate() {
            let e = (eta - max_eta).exp();
            let zr = &z[idx * p..(idx + 1) * p];
            for k in ((idx + 1 + d).saturating_sub(ng).max(1)..=(idx + 1).min(d)).rev() {
                let b_prev = b_dp[k - 1];
                if b_prev == 0.0 {
                    continue;
                }
                b_dp[k] += e * b_prev;
                let (at, prev) = (k * p, (k - 1) * p);
                for a in 0..p {
                    for c in a..p {
                        h_dp[at * p + a * p + c] += e
                            * (h_dp[prev * p + a * p + c]
                                + zr[a] * d_dp[prev + c]
                                + zr[c] * d_dp[prev + a]
                                + b_prev * zr[a] * zr[c]);
                    }
                }
                for a in 0..p {
                    d_dp[at + a] += e * (d_dp[prev + a] + b_prev * zr[a]);
                }
            }
            let max_b = b_dp.iter().copied().fold(0.0f64, f64::max);
            if max_b > 1e100 || (max_b > 0.0 && max_b < 1e-100) {
                log_scale += max_b.ln();
                let inv = 1.0 / max_b;
                for v in b_dp.iter_mut().chain(&mut d_dp).chain(&mut h_dp) {
                    *v *= inv;
                }
            }
        }
        let bd = b_dp[d];
        let mu: Vec<f64> = d_dp[d * p..].iter().map(|v| v / bd).collect();
        let mut cov = vec![0.0; p * p];
        for a in 0..p {
            for c in a..p {
                cov[a * p + c] = h_dp[(d * p + a) * p + c] / bd - mu[a] * mu[c];
                cov[c * p + a] = cov[a * p + c];
            }
        }
        (bd.ln() + log_scale + (d as f64) * max_eta, mu, cov)
    }

    #[test]
    fn clogit_recursion_matches_the_full_matrices() {
        let mut largest = 0.0f64;
        for (ng, d, p) in [
            (2, 1, 1),
            (9, 1, 5),
            (300, 1, 7),
            (12, 5, 4),
            (12, 11, 3),
            (40, 2, 6),
            (900, 420, 2),
        ] {
            // The group is not a block of consecutive rows.
            let n = ng + 3;
            let x = regressors(n, p, 1.7);
            let off: Vec<f64> = (0..n).map(|i| wave(i, 0.4) * 0.2).collect();
            let rows: Vec<usize> = (0..n).filter(|i| ![0, 2, ng].contains(i)).collect();
            let y: Vec<bool> = (0..n).map(|i| rows[..d].contains(&i)).collect();
            let prob = ClogitMl::new(&x, &y, &off, &[], p, 1);
            for scale in [0.0, 0.6, -1.5] {
                let b: Vec<f64> = (0..p).map(|j| wave(j + 1, 1.1) * scale).collect();
                let what = format!("ng={ng} d={d} p={p} scale={scale}");
                let eta = |&i: &usize| (0..p).fold(off[i], |e, j| e + x[i * p + j] * b[j]);
                let etas: Vec<f64> = rows.iter().map(eta).collect();
                let reference = |origin: &[f64]| {
                    let z = rows.iter().flat_map(|i| {
                        let row = &x[i * p..(i + 1) * p];
                        row.iter().zip(origin).map(|(x, x0)| x - x0)
                    });
                    let z: Vec<f64> = z.collect();
                    let (ln_b, mu, cov) = dp_reference(&z, &etas, d, p);
                    let chosen = |a: usize| (0..d).fold(0.0, |sum, i| sum + z[i * p + a]);
                    let score: Vec<f64> = (0..p).map(|a| chosen(a) - mu[a]).collect();
                    (ln_b, score, cov)
                };
                let top = (1..ng).fold(0, |top, i| if etas[i] > etas[top] { i } else { top });
                let (ln_b, score, cov) = reference(&x[rows[top] * p..(rows[top] + 1) * p]);
                largest = largest.max(ln_b);
                let dp = |order| prob.group_dp(&rows, d, &b, order);
                let value = dp(DpOrder::Value);
                let grad = dp(DpOrder::Gradient);
                let hess = dp(DpOrder::Hessian);
                assert_same_bits(&[ln_b; 3], &[value.0, grad.0, hess.0], &what);
                assert_same_bits(&grad.1, &hess.1, &what);
                assert!(value.1.is_empty() && value.2.is_empty() && grad.2.is_empty());

                // Whatever the sums are measured from, the derivatives are the same up to rounding.
                let new = [hess.1, hess.2].concat();
                let old = [score, cov].concat();
                if d == 1 {
                    assert_same_bits(&old, &new, &what);
                }
                let from_zero = reference(&vec![0.0; p]);
                for old in [old, [from_zero.1, from_zero.2].concat()] {
                    for (i, (new, old)) in new.iter().zip(&old).enumerate() {
                        let tol = 1e-13 * (d * ng) as f64;
                        assert!((new - old).abs() < tol, "{what} [{i}]: {old} vs {new}");
                    }
                }
            }
        }
        assert!(largest > 250.0, "no case reached the rescaling at 1e100");
    }

    /// The choice of the likeliest rows is certain to more digits than an `f64` has, and still the
    /// tiny score and information are exact, so that no variance is negative.
    #[test]
    fn clogit_information_survives_an_almost_certain_choice() {
        let x = [
            3.1, -0.4, 1.7, 0.9, 2.2, 0.3, -2.0, -0.7, -1.3, 0.1, -2.6, -0.9,
        ];
        for (steep, d) in [8.0, 15.0, 45.0]
            .map(|s| [1, 2, 3, 5].map(|d| (s, d)))
            .concat()
        {
            // The rows by their first regressor
            let chosen = &[0, 2, 1, 4, 3, 5][..d];
            let y: Vec<bool> = (0..6).map(|i| chosen.contains(&i)).collect();
            let prob = ClogitMl::new(&x, &y, &[0.0; 6], &[], 2, 1);
            let b = [steep, 0.3];
            let (_, score, cov) = prob.group_dp(&[0, 1, 2, 3, 4, 5], d, &b, DpOrder::Hessian);

            // The sums over all sets of `d` rows: how each differs from the chosen one
            let mut sums = [0.0; 6];
            for set in 0u32..64 {
                if set.count_ones() as usize != d {
                    continue;
                }
                let mut z = [0.0; 2];
                for i in 0..6 {
                    let sign = f64::from(set >> i & 1) - f64::from(y[i]);
                    z.iter_mut()
                        .zip(&x[2 * i..])
                        .for_each(|(z, x)| *z += sign * x);
                }
                let w = (b[0] * z[0] + b[1] * z[1]).exp();
                let terms = [1.0, z[0], z[1], z[0] * z[0], z[0] * z[1], z[1] * z[1]];
                sums.iter_mut()
                    .zip(terms)
                    .for_each(|(sum, t)| *sum += w * t);
            }
            let [total, m0, m1, v0, c01, v1] = sums;
            let (m0, m1) = (m0 / total, m1 / total);
            let expected = [
                -m0,
                -m1,
                v0 / total - m0 * m0,
                c01 / total - m0 * m1,
                c01 / total - m0 * m1,
                v1 / total - m1 * m1,
            ];
            for (new, expected) in [score, cov].concat().iter().zip(expected) {
                let close = (new - expected).abs() < 1e-11 * expected.abs();
                assert!(close, "steep={steep} d={d}: {new:e} vs {expected:e}");
            }
        }
    }

    /// Where the information is not positive definite, the direction still leads uphill, without
    /// a move of the coefficients that have none.
    #[test]
    fn a_direction_without_positive_definite_information() {
        let direction = |neg_h: [f64; 4], grad: [f64; 2]| {
            let (neg_h, grad) = (neg_h.to_vec(), grad.to_vec());
            let ll = -1.0;
            ml_direction(&MlDerivs { ll, grad, neg_h }, 2)
        };
        let newton = direction([2.0, 1.0, 1.0, 1.0], [1.0, 1.0]);
        assert!(newton.concave);
        assert_eq!((newton.step, newton.slope), (vec![0.0, 1.0], 1.0));
        for neg_h in [[2.0, 3.0, 3.0, 1.0], [-2.0, 0.5, 0.5, -1.0], [1.0; 4]] {
            let up = direction(neg_h, [1.0, -1.0]);
            assert!(!up.concave && up.slope > 0.0 && up.slope.is_finite());
        }
        let half = direction([0.0, 0.0, 0.0, 4.0], [5.0, 2.0]);
        assert_eq!((half.step, half.slope), (vec![0.0, 0.5], 1.0));
    }

    /// The log likelihood `-ln(1 + e^b) - ln(1 + e^-b)` is as high at `-b` as at `b`. Half of a step
    /// that ends there passes the maximum at zero, and a quarter finds it.
    #[test]
    fn half_a_step_to_the_other_side_of_the_maximum() {
        let groups = [0, 2].map(|first| ClogitGroup {
            rows: vec![first, first + 1],
            d: 1,
            weight: 1.0,
        });
        let prob = ClogitMl::new(
            &[1.0, 0.0, 1.0, 0.0],
            &[true, false, false, true],
            &[0.0; 4],
            &groups,
            1,
            1,
        );
        let ll = prob.loglik(&[4.0]);
        assert_same_bits(&[ll], &[prob.loglik(&[-4.0])], "mirror");
        let found = line_search(&prob, &[4.0], &[-16.0], ll, 1.0, 0.125);
        assert_eq!(found, Some((vec![0.0], true)));
        // At the maximum itself, only rounding can still gain.
        let ll = prob.loglik(&[0.0]);
        let end = line_search(&prob, &[0.0], &[3.0], ll, 1.0, 0.125);
        assert!(end.is_none_or(|(b, _)| b[0].abs() < 1e-7));
    }

    /// Which row is the likeliest does not depend on the sign of a zero.
    #[test]
    fn one_choice_between_equal_indices() {
        let x = [-1.0, 2.0, 10.0];
        for zeros in [[-0.0, 0.0, 0.0], [0.0, -0.0, 0.0], [0.0; 3]] {
            let prob = ClogitMl::new(&x, &[false, true, false], &zeros, &[], 1, 1);
            let (ln_b, score, cov) = prob.group_dp(&[0, 1, 2], 1, &[0.0], DpOrder::Hessian);
            // Three rows with the same probability: mean 11 / 3, variance 35 - (11 / 3)^2
            for (new, expected) in [
                (ln_b, 3.0_f64.ln()),
                (score[0], 2.0 - 11.0 / 3.0),
                (cov[0], 194.0 / 9.0),
            ] {
                assert!(
                    (new - expected).abs() < 1e-13,
                    "{zeros:?}: {new} vs {expected}"
                );
            }
        }
    }

    /// A group leaves out the dummies that are zero in all of its rows, and no bit changes.
    #[test]
    fn groups_with_few_dummies_give_the_bits_of_all_columns() {
        let (n, p, n_groups) = (260, 60, 26);
        let mut x = vec![0.0; n * p];
        for (i, row) in x.chunks_exact_mut(p).enumerate() {
            // The last group has no regressors.
            if i % n_groups < n_groups - 1 {
                row[1 + i * 7 % 59] = -0.5;
                row[1 + i * i % 59] = 1.0;
                row[0] = wave(i, 0.7);
            }
        }
        let group = |g: usize| ClogitGroup {
            rows: (g..n).step_by(n_groups).collect(),
            d: [1, 3, 9][g % 3],
            weight: 1.0 + g as f64 / 7.0,
        };
        let groups: Vec<ClogitGroup> = (0..n_groups).map(group).collect();
        let y: Vec<bool> = (0..n)
            .map(|i| (i / n_groups + i) % 10 < groups[i % n_groups].d)
            .collect();
        let zero = vec![0.0; n];
        let waves: Vec<f64> = (0..n).map(|i| wave(i, 0.4)).collect();
        for off in [&zero, &waves] {
            let few = ClogitMl::new(&x, &y, off, &groups, p, 1);
            assert!(few.columns.is_some());
            let all = ClogitMl {
                columns: None,
                ..ClogitMl::new(&x, &y, off, &groups, p, 1)
            };
            for scale in [0.0, -0.0, 0.8, -30.0, 1e70] {
                let b: Vec<f64> = (0..p).map(|j| wave(j + 1, 1.1) * scale).collect();
                let of = |prob: &ClogitMl<'_>| {
                    let MlDerivs { ll, grad, neg_h } = prob.derivs(&b);
                    [
                        vec![ll, prob.loglik(&b)],
                        grad,
                        neg_h,
                        prob.group_scores(&b),
                    ]
                    .concat()
                };
                assert_same_bits(&of(&all), &of(&few), &format!("scale={scale}"));
            }
        }
        // Another zero can turn such an index into 0.0, which comes before -0.0.
        assert!(
            ClogitMl::new(&x, &y, &[-0.0; 260], &groups, p, 1)
                .columns
                .is_none()
        );
    }

    /// The sums over groups as they were before several groups ran side by side.
    fn one_group_after_the_other(prob: &ClogitMl<'_>, b: &[f64]) -> (MlDerivs, Vec<f64>) {
        let p = prob.p;
        let (mut ll, mut grad, mut neg_h) = (0.0, vec![0.0; p], vec![0.0; p * p]);
        let mut scores = Vec::new();
        for group in prob.groups {
            let choices = prob.choices(&group.rows, group.d);
            let (chosen, (ln_b, score, cov)) = choices.sums(prob.x, b, DpOrder::Hessian);
            if !ln_b.is_finite() {
                ll = f64::NEG_INFINITY;
                break;
            }
            ll += group.weight * (chosen - ln_b);
            let add = |(cell, v): (&mut f64, &f64)| *cell += group.weight * v;
            grad.iter_mut().zip(&score).for_each(add);
            neg_h.iter_mut().zip(&cov).for_each(add);
            scores.extend(score);
        }
        if ll.is_finite() {
            symmetrize(&mut neg_h, p);
        }
        (MlDerivs { ll, grad, neg_h }, scores)
    }

    /// Whatever the blocks, the batches and the threads, all sums are those over one group after
    /// the other: few and many groups, equal and different ones, and one without a likelihood.
    #[test]
    fn clogit_sums_do_not_depend_on_blocks_or_threads() {
        /// The number of rows and of choices of a group
        type Sizes = fn(usize) -> (usize, usize);
        let sizes: [(&str, usize, Sizes); 6] = [
            ("one of three", 9_000, |_| (3, 1)),
            ("few", 5, |g| (4 + g, 2)),
            ("half of ten", 2_000, |g| (10, 1 + g * 7 % 9)),
            ("unbalanced", 1_500, |g| {
                (2 + g * 31 % 45, 1 + g * 17 % (1 + g * 31 % 45))
            }),
            ("large", 9, |g| (310 + g % 2, 100 + g % 3)),
            ("none", 0, |_| (2, 1)),
        ];
        for (name, count, shape) in sizes {
            for p in [0, 1, 4, 11] {
                let shapes: Vec<_> = (0..count).map(shape).collect();
                let n: usize = shapes.iter().map(|(ng, _)| ng).sum();
                let x: Vec<f64> = (0..n * p).map(|i| wave(i, 1.7) * 1.4).collect();
                let off: Vec<f64> = (0..n).map(|i| wave(i, 0.4) * 0.2).collect();
                let (mut y, mut groups, mut start) = (vec![false; n], Vec::new(), 0);
                for (g, (ng, d)) in shapes.into_iter().enumerate() {
                    (0..d).for_each(|i| y[start + (i * 7 + g) % ng] = true);
                    let rows: Vec<usize> = (start..start + ng).collect();
                    // Seven may share a factor with the number of rows.
                    let d = rows.iter().filter(|&&i| y[i]).count();
                    let weight = [1.0, 0.3, 2.0][g % 3];
                    groups.push(ClogitGroup { rows, d, weight });
                    start += ng;
                }
                let groups: Vec<_> = groups.into_iter().filter(|g| g.d < g.rows.len()).collect();
                for scale in [0.5, 300.0] {
                    let b: Vec<f64> = (0..p).map(|j| wave(j + 1, 1.1) * scale).collect();
                    for threads in [1, 3, 16] {
                        let what = format!("{name} p={p} scale={scale} threads={threads}");
                        let prob = ClogitMl::new(&x, &y, &off, &groups, p, threads);
                        let covered: usize = prob.batches.iter().map(|batch| batch.len).sum();
                        assert_eq!(covered, groups.len(), "{what}");
                        let (old, scores) = one_group_after_the_other(&prob, &b);
                        let new = prob.derivs(&b);
                        assert_same_bits(&[old.ll; 2], &[new.ll, prob.loglik(&b)], &what);
                        assert_same_bits(&old.grad, &new.grad, &what);
                        assert_same_bits(&old.neg_h, &new.neg_h, &what);
                        if old.ll.is_finite() {
                            assert_same_bits(&scores, &prob.group_scores(&b), &what);
                        }
                    }
                }
            }
        }
    }

    /// The sums of the logistic regression without groups, for all rows and for some of them.
    #[test]
    fn pooled_sums_are_those_of_one_row_after_the_other() {
        let n = 20_000;
        let y: Vec<bool> = (0..n).map(|i| wave(i, 2.1) > 0.1).collect();
        let w: Vec<f64> = (0..n).map(|i| [1.0, 0.7, 3.0][i % 3]).collect();
        let off: Vec<f64> = (0..n).map(|i| wave(i, 0.4) * 0.2).collect();
        for (p, scale) in [(0, 1.0), (1, 1.0), (3, 9.0), (4, 1.0), (10, 2.0), (12, 0.0)] {
            // Without a scale, dummies
            let value = |i: usize, j: usize| match scale {
                0.0 => f64::from(u8::from(i * 7 % p == j)),
                _ => wave(i, 1.3 + j as f64) * scale,
            };
            let columns: Vec<Vec<f64>> = (0..p)
                .map(|j| (0..n).map(|i| value(i, j)).collect())
                .collect();
            let b: Vec<f64> = (0..=p).map(|j| wave(j + 1, 1.1) * 2.0).collect();
            for step in [1, 3, 900] {
                let rows: Vec<usize> = (0..n).step_by(step).collect();
                for threads in [1, 5] {
                    let what = format!("p={p} scale={scale} step={step} threads={threads}");
                    let data = PooledRows {
                        columns: columns.iter().map(|column| &column[..]).collect(),
                        rows: &rows,
                        y: &y,
                        w: &w,
                        off: &off,
                        threads,
                    };
                    let (mut etas, mut parts) = (vec![0.0; rows.len()], vec![0.0; rows.len()]);
                    let new = data.evaluate(&b, &mut etas, &mut parts);
                    let mut ll = 0.0;
                    for (&i, new) in rows.iter().zip(&etas) {
                        let start = off[i] + b[p];
                        let eta = (0..p).fold(start, |sum, j| sum + columns[j][i] * b[j]);
                        let eta = eta.clamp(-POOLED_LIMIT, POOLED_LIMIT);
                        assert_eq!(eta.to_bits(), new.to_bits(), "{what}");
                        ll += w[i] * (if y[i] { eta } else { 0.0 } - eta.exp().ln_1p());
                    }
                    assert_same_bits(&[ll], &[new], &what);
                    assert!(p == 0 || data.is_dense() == (scale != 0.0), "{what}");
                    let (score, information) = data.derivatives(&etas, &mut parts);
                    let (old_score, old_information) = data.plain_derivatives(&etas);
                    assert_same_bits(&old_score, &score, &what);
                    assert_same_bits(&old_information, &information, &what);
                }
            }
        }
    }

    /// The derivatives with full rows `x`, one row after the other, and the scores.
    fn plain_mprobit(prob: &MprobitMl<'_>, x: &[f64], b: &[f64]) -> (MlDerivs, Vec<f64>) {
        let (px, m) = (prob.px, prob.n_out - 1);
        let p = m * px;
        let (mut ll, mut grad, mut neg_h) = (0.0, vec![0.0; p], vec![0.0; p * p]);
        let mut scores = vec![0.0; prob.n * p];
        let slot = |s: usize| s + usize::from(s >= prob.base_idx);
        for i in 0..prob.n {
            let row = &x[i * px..(i + 1) * px];
            let mut eta = vec![0.0; prob.n_out];
            for s in 0..m {
                (0..px).for_each(|c| eta[slot(s)] += row[c] * b[s * px + c]);
            }
            let first = |eta: &[f64]| {
                let mut d = vec![0.0; prob.n_out];
                let li = prob.obs_ll_and_deta_from_eta(prob.yidx[i], eta, &mut d);
                (li, d)
            };
            let (li, d) = first(&eta);
            if !li.is_finite() {
                ll = f64::NEG_INFINITY;
                return (MlDerivs { ll, grad, neg_h }, scores);
            }
            let w = prob.w[i];
            ll += w * li;
            let mut second = vec![0.0; m * m];
            for a in 0..m {
                for c in 0..px {
                    grad[a * px + c] += w * d[slot(a)] * row[c];
                    scores[i * p + a * px + c] = d[slot(a)] * row[c];
                }
                let moved = [1e-6, -1e-6].map(|step| {
                    let mut eta = eta.clone();
                    eta[slot(a)] += step;
                    first(&eta).1
                });
                for s in 0..m {
                    second[s * m + a] = -(moved[0][slot(s)] - moved[1][slot(s)]) * (0.5 / 1e-6);
                }
            }
            for a in 0..m {
                for s in a..m {
                    let f = w * 0.5 * (second[a * m + s] + second[s * m + a]);
                    for r in 0..px {
                        for c in if a == s { r } else { 0 }..px {
                            neg_h[(a * px + r) * p + s * px + c] += f * row[r] * row[c];
                        }
                    }
                }
            }
        }
        for a in 0..p {
            (a + 1..p).for_each(|c| neg_h[c * p + a] = neg_h[a * p + c]);
        }
        (MlDerivs { ll, grad, neg_h }, scores)
    }

    #[test]
    fn mprobit_sums_are_those_of_full_rows() {
        let block = MPROBIT_ROWS;
        let sizes = [
            (1, 0),
            (1, 3),
            (40, 1),
            (5, 12),
            (30, 40),
            (block - 1, 9),
            (block, 3),
            (block + 1, 12),
            (2 * block + 52, 24),
        ];
        let (mut without_zeros, mut stopped) = (0, 0);
        for (case, (n, px)) in sizes.into_iter().enumerate() {
            for (n_out, base_idx, dummies) in [(2, 0, true), (4, 1, true), (3, 2, false)] {
                let mut x = regressors(n, px, 0.37);
                if dummies && px > 2 {
                    // A dense column, a column of zeros, and dummies. Some rows have none.
                    for (i, row) in x.chunks_exact_mut(px).enumerate() {
                        let own = 2 + i * i % (px - 1);
                        (1..px).for_each(|c| row[c] = f64::from(c == own));
                    }
                }
                let b: Vec<f64> = (0..(n_out - 1) * px).map(|j| wave(j, 1.3) * 0.4).collect();
                // The likelihood of a row behind the first block is zero.
                let stops = case == 8 && n_out > 2;
                if stops {
                    x[(block + 20) * px] = -1e9_f64.copysign(b[0]);
                }
                let yidx: Vec<usize> = (0..n).map(|i| (i * 7 + i / 3) % n_out).collect();
                let w: Vec<f64> = match case % 3 {
                    0 => vec![1.0; n],
                    _ => (0..n).map(|i| [1.0, 0.3, 2.0, 0.0][i % 4]).collect(),
                };
                let (gh_z, gh_w) = gauss_hermite_normal(5);
                let mut prob = MprobitMl {
                    x: DesignRows::all(&x, n, px),
                    yidx: &yidx,
                    w: &w,
                    n,
                    px,
                    n_out,
                    base_idx,
                    scale: 1.0,
                    gh_z,
                    gh_w,
                };
                let (old, old_scores) = plain_mprobit(&prob, &x, &b);
                assert_eq!(old.ll.is_finite(), !stops);
                stopped += usize::from(stops);
                for threads in [1, 3] {
                    for all in [true, false] {
                        prob.x = match all {
                            true => DesignRows::all(&x, n, px).with_threads(threads),
                            false => DesignRows::of(&x, n, px, threads),
                        };
                        without_zeros += usize::from(prob.x.leaves_out_zeros());
                        let what = format!("n={n} px={px} outcomes={n_out} {threads} {all}");
                        let new = prob.derivs(&b);
                        assert_same_bits(&[old.ll], &[new.ll], &what);
                        assert_same_bits(&[old.ll], &[prob.loglik(&b)], &what);
                        assert_same_bits(&old.grad, &new.grad, &what);
                        assert_same_bits(&old.neg_h, &new.neg_h, &what);
                        if !stops {
                            assert_same_bits(&old_scores, &prob.scores(&b), &what);
                        }
                    }
                }
            }
        }
        assert_eq!((without_zeros, stopped), (20, 2));
    }

    /// The derivatives of `etregress` with full rows, one row after the other, the log likelihood
    /// alone, and the scores.
    fn plain_etregress(
        prob: &EtregressMl<'_>,
        x: &[f64],
        z: &[f64],
        b: &[f64],
    ) -> (MlDerivs, f64, Vec<f64>) {
        let (px, pz, p) = (prob.px, prob.pz, b.len());
        let (mut ll, mut grad, mut neg_h) = (0.0, vec![0.0; p], vec![0.0; p * p]);
        let (mut alone, mut scores) = (0.0, Vec::new());
        for i in 0..prob.n {
            let (x, z, w) = (&x[i * px..][..px], &z[i * pz..][..pz], prob.w[i]);
            let at = px + pz + if prob.poutcomes && prob.t[i] { 2 } else { 0 };
            let (ep, em) = (0.5 * b[at].exp(), 0.5 * (-b[at]).exp());
            let (ch, sh, s) = (ep + em, ep - em, 1.0 / b[at + 1].exp());
            let index = |start, row: &[f64], b: &[f64]| {
                row.iter()
                    .zip(b)
                    .fold(start, |sum: f64, (x, b)| sum + x * b)
            };
            let xb = index(prob.off_x[i], x, b);
            let zg = index(prob.off_z[i], z, &b[px..]);
            let u = (prob.y[i] - xb) * s;
            let q = if prob.t[i] { 1.0 } else { -1.0 };
            let arg = q * ((zg + u) * ep + (zg - u) * em);
            let li = -LN_SQRT_2PI - b[at + 1] - 0.5 * u * u + ln_norm_cdf(arg);
            if !li.is_finite() {
                let (grad, neg_h) = (vec![0.0; p], vec![0.0; p * p]);
                let ll = f64::NEG_INFINITY;
                return (MlDerivs { ll, grad, neg_h }, ll, Vec::new());
            }
            ll += w * li;
            let (lam, slope) = (inv_mills(arg), inv_mills_deriv(arg));
            let (by_x, by_z) = (-q * sh * s, q * ch);
            let (by_a, by_s) = (q * ((zg + u) * ep - (zg - u) * em), -q * u * sh);
            let first = [
                u * s + lam * by_x,
                lam * by_z,
                lam * by_a,
                -1.0 + u * u + lam * by_s,
            ];
            (0..px).for_each(|j| grad[j] += w * first[0] * x[j]);
            (0..pz).for_each(|j| grad[px + j] += w * first[1] * z[j]);
            grad[at] += w * first[2];
            grad[at + 1] += w * first[3];
            let xx = w * (s * s - slope * by_x * by_x);
            let xz = w * (-slope * by_x * by_z);
            let xa = w * (-(slope * by_x * by_a + lam * (-q * ch * s)));
            let xs = w * (2.0 * u * s - (slope * by_x * by_s + lam * (q * sh * s)));
            let zz = w * (-slope * by_z * by_z);
            let za = w * (-(slope * by_z * by_a + lam * (q * sh)));
            let zs = w * (-slope * by_z * by_s);
            for r in 0..px {
                (r..px).for_each(|c| neg_h[r * p + c] += xx * x[r] * x[c]);
                (0..pz).for_each(|c| neg_h[r * p + px + c] += xz * x[r] * z[c]);
                neg_h[r * p + at] += xa * x[r];
                neg_h[r * p + at + 1] += xs * x[r];
            }
            for r in 0..pz {
                let row = (px + r) * p;
                (r..pz).for_each(|c| neg_h[row + px + c] += zz * z[r] * z[c]);
                neg_h[row + at] += za * z[r];
                neg_h[row + at + 1] += zs * z[r];
            }
            neg_h[at * p + at] += w * (-(slope * by_a * by_a + lam * arg));
            neg_h[at * p + at + 1] += w * (-(slope * by_a * by_s + lam * (-q * u * ch)));
            neg_h[(at + 1) * (p + 1)] +=
                w * (2.0 * u * u - (slope * by_s * by_s + lam * (q * u * sh)));

            // These divide by the scale.
            let sigma = b[at + 1].exp();
            let u = (prob.y[i] - xb) / sigma;
            let arg = q * ((zg + u) * ep + (zg - u) * em);
            alone += w * (-LN_SQRT_2PI - b[at + 1] - 0.5 * u * u + ln_norm_cdf(arg));
            let lam = inv_mills(arg);
            let (d_x, d_z) = (u / sigma + lam * (-q * sh / sigma), lam * (q * ch));
            let mut own = vec![0.0; p];
            (0..px).for_each(|j| own[j] = d_x * x[j]);
            (0..pz).for_each(|j| own[px + j] = d_z * z[j]);
            own[at] = lam * (q * ((zg + u) * ep - (zg - u) * em));
            own[at + 1] = -1.0 + u * u + lam * (-q * u * sh);
            scores.extend(own);
        }
        for a in 0..p {
            (a + 1..p).for_each(|c| neg_h[c * p + a] = neg_h[a * p + c]);
        }
        (MlDerivs { ll, grad, neg_h }, alone, scores)
    }

    #[test]
    fn etregress_sums_are_those_of_full_rows() {
        let sizes = [
            (1, 1, 1),
            (40, 2, 1),
            (9, 14, 20),
            (60, 3, 30),
            (300, 25, 4),
            (700, 24, 19),
            (50, 12, 0),
        ];
        // Designs without zeros, and points without a likelihood.
        let (mut without_zeros, mut stopped) = ([0, 0], 0);
        for (case, (n, px, pz)) in sizes.into_iter().enumerate() {
            for poutcomes in [false, true] {
                let design = |p: usize, f: f64| {
                    let mut x = regressors(n, p, f);
                    // Dummies behind a dense column. Some rows have none.
                    for (i, row) in x.chunks_exact_mut(p.max(1)).enumerate() {
                        let own = 1 + i * i % p;
                        (1..p).for_each(|c| row[c] = f64::from(c == own));
                        row[0] = 0.3 + wave(i, f);
                    }
                    x
                };
                let (x, z) = (design(px, 0.37), design(pz, 0.61));
                let t: Vec<bool> = (0..n).map(|i| i % 3 != 1).collect();
                let y: Vec<f64> = (0..n).map(|i| 2.0 * wave(i, 0.9)).collect();
                let w: Vec<f64> = match case % 3 {
                    0 => vec![1.0; n],
                    _ => (0..n).map(|i| [1.0, 0.3, 2.0, 0.0][i % 4]).collect(),
                };
                let off_x: Vec<f64> = (0..n).map(|i| [0.0, 0.2][i % 2]).collect();
                let off_z: Vec<f64> = (0..n).map(|i| 0.3 * wave(i, 0.4)).collect();
                let aux = if poutcomes {
                    &[0.4, -0.3, -0.9, 0.2][..]
                } else {
                    &[0.4, -0.3]
                };
                let mut b: Vec<f64> = (0..px + pz).map(|j| wave(j, 1.3) * 0.4).collect();
                b.extend(aux);
                let mut prob = EtregressMl {
                    x: DesignRows::all(&x, n, px),
                    z: DesignRows::all(&z, n, pz),
                    y: &y,
                    t: &t,
                    w: &w,
                    off_x: &off_x,
                    off_z: &off_z,
                    n,
                    px,
                    pz,
                    poutcomes,
                };
                // The second point is so far away that a row has no likelihood.
                for stops in [false, true] {
                    if stops {
                        b[0] = 1e200;
                    }
                    let (old, alone, old_scores) = plain_etregress(&prob, &x, &z, &b);
                    assert_eq!(old.ll.is_finite(), !stops);
                    stopped += usize::from(stops);
                    for (all, threads) in [(true, 1), (true, 3), (false, 1), (false, 3)] {
                        let rows = |x, p| match all {
                            true => DesignRows::all(x, n, p).with_threads(threads),
                            false => DesignRows::of(x, n, p, threads),
                        };
                        (prob.x, prob.z) = (rows(&x[..], px), rows(&z[..], pz));
                        without_zeros[0] += usize::from(prob.x.leaves_out_zeros());
                        without_zeros[1] += usize::from(prob.z.leaves_out_zeros());
                        let what = format!("n={n} px={px} pz={pz} {poutcomes} {threads} {all}");
                        let new = prob.derivs(&b);
                        assert_same_bits(&[old.ll], &[new.ll], &what);
                        assert_same_bits(&[alone], &[prob.loglik(&b)], &what);
                        assert_same_bits(&old.grad, &new.grad, &what);
                        assert_same_bits(&old.neg_h, &new.neg_h, &what);
                        if !stops {
                            assert_same_bits(&old_scores, &prob.scores(&b), &what);
                        }
                    }
                }
            }
        }
        assert_eq!((without_zeros, stopped), ([32, 24], 14));
    }

    #[test]
    fn tolerance_options() {
        let read = |options: &str| {
            MlTolerances::from_command(&format!("y x, group(g) {options}"))
                .map(|t| [t.coefficients, t.likelihood, t.scaled_gradient])
                .map_err(|e| e.rc())
        };
        let default = Ok([1e-6, 1e-7, 1e-5]);
        assert_eq!(read(""), default);
        assert_eq!(
            read("tolerance(-1) ltolerance(-1) nrtolerance(-1)"),
            default
        );
        assert_eq!(read("tol(0) ltol(1e-3) nrtol(2)"), Ok([0.0, 1e-3, 2.0]));
        assert_eq!(read("nrtolerance(-0.5)"), Err(125));
        for refused in ["tol(abc)", "ltol()", "nrtol", "tol(1e-4) tolerance(1e-4)"] {
            assert_eq!(read(refused), Err(198), "{refused}");
        }
    }

    /// Which coefficients are feasible: with several choices per group, those whose products of
    /// `exp(index - largest index)` do not underflow.
    #[test]
    fn clogit_likelihood_underflows_like_the_unscaled_recursion() {
        let feasible = |below: f64, d: usize| {
            let off = [0.0, -below, -below, -below, -below];
            let prob = ClogitMl::new(&[], &[true, true, true, false, false], &off, &[], 0, 1);
            prob.group_dp(&[0, 1, 2, 3, 4], d, &[], DpOrder::Value)
                .0
                .is_finite()
        };
        // (distance of the other rows, choices): one factor of the product for each but the first
        for (below, d, expected) in [
            (5000.0, 1, true),
            (708.0, 2, true),
            (710.0, 2, false),
            (370.0, 3, true),
            (376.0, 3, false),
            (376.0, 2, true),
        ] {
            assert_eq!(feasible(below, d), expected, "{below} below, d={d}");
        }
    }

    /// `logit` drops an indicator that predicts the outcome perfectly with the rows it predicts,
    /// and so does the start of `clogit`. Without a fit, the start is zero.
    #[test]
    fn the_start_leaves_out_perfect_predictors() {
        let n = 200;
        let y: Vec<bool> = (0..n).map(|i| i % 5 == 0).collect();
        // A regressor, a level only seen with `y = 1`, a level only seen with `y = 0` (coded as the
        // smaller value), an indicator that varies with both
        let row = |i: usize| {
            [
                wave(i, 1.3),
                f64::from(i.is_multiple_of(15)),
                f64::from(i % 7 != 1 || y[i]),
                f64::from(i.is_multiple_of(4)),
            ]
        };
        let x: Vec<f64> = (0..n).flat_map(row).collect();
        let w = vec![1.0; n];
        let cancel = crate::session::CancelToken::default();
        let fit_some = |x: &[f64], y: &[bool], w: &[f64], p: usize, fitted: &[usize]| {
            let column = |j: usize| (0..y.len()).map(|i| x[i * p + j]).collect::<Vec<f64>>();
            let columns: Vec<Vec<f64>> = (0..p).map(column).collect();
            let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            pooled_logit(&columns, fitted, y, w, &vec![0.0; y.len()], 1, &cancel).unwrap()
        };
        let fit = |x: &[f64], y: &[bool], w: &[f64], p: usize| {
            fit_some(x, y, w, p, &(0..p).collect::<Vec<_>>())
        };
        let b = fit(&x, &y, &w, 4);
        assert!(b[0] != 0.0 && b[3] != 0.0);
        assert_eq!([b[1], b[2]], [0.0; 2]);

        // The same as the fit of the other two on the other rows
        let kept: Vec<usize> = (0..n)
            .filter(|&i| i % 15 != 0 && (i % 7 != 1 || y[i]))
            .collect();
        let x2: Vec<f64> = kept.iter().flat_map(|&i| [row(i)[0], row(i)[3]]).collect();
        let y2: Vec<bool> = kept.iter().map(|&i| y[i]).collect();
        assert_same_bits(
            &[b[0], b[3]],
            &fit(&x2, &y2, &w[..kept.len()], 2),
            "same rows",
        );

        let same = |i: &bool| f64::from(*i);
        let copy: Vec<f64> = y.iter().map(same).collect();
        assert_eq!(fit(&copy, &y, &w, 1), [0.0], "every row predicted");
        assert_eq!(fit(&copy, &y, &vec![0.0; n], 1), [0.0], "no weight");
        assert!(fit(&[], &y, &w, 0).is_empty(), "no regressor");

        // The base level of a factor is only seen with `y = 0`. Without its rows, the other levels
        // add up to one, and the last of them is left out.
        let level = |i: usize| if !y[i] && i % 7 < 2 { 0 } else { 1 + i % 3 };
        let row = |i: usize| [0, 1, 2, 3].map(|l| f64::from(level(i) == l));
        let x: Vec<f64> = (0..n).flat_map(row).collect();
        let b = fit_some(&x, &y, &w, 4, &[1, 2, 3]);
        let kept: Vec<usize> = (0..n).filter(|&i| level(i) != 0).collect();
        let x2: Vec<f64> = kept.iter().flat_map(|&i| [row(i)[1], row(i)[2]]).collect();
        let y2: Vec<bool> = kept.iter().map(|&i| y[i]).collect();
        assert_same_bits(&b[..2], &fit(&x2, &y2, &w[..kept.len()], 2), "base level");
        assert_eq!(b[2], 0.0);
    }
}
