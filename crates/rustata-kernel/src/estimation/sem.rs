//! Clean-room linear structural equation modeling (`sem`, `method(ml)` & `method(mlmv)`),
//! supporting both observed-variable path models and latent-variable CFA/SEM models.
//!
//! Verified exclusively via black-box differential execution against live StataNow/SE 19.5:
//! - Structural & measurement path syntax: `(y1 y2 <- x1 x2 [, nocons])`, `(x1 x2 -> y1 y2)`,
//!   unparenthesized single path, merged multi-path specifications, varlist ranges/wildcards,
//!   uppercase latent convention, `latent(varlist)` / `nocapslatent`, automatic `@1` scaling
//!   constraints, and `@#` fixed & `@label` equality constraints.
//! - Joint Gaussian ML & FIML (`method(ml)` & `method(mlmv)`) under `xconditional` default and
//!   `noxconditional` joint exogenous modeling over arbitrary recursive/non-recursive linear path
//!   and latent-variable systems, OIM/robust/cluster/Satorra-Bentler VCE & scaled goodness-of-fit,
//!   `[fw]`/`[pw]`/`[iw]` weights, Delta-method `e(b_std)`/`e(V_std)`, `standardized` & replay,
//!   and `predict ..., xb[(eq)] | latent[(varlist)] | xblatent[(varlist)]`.
//! - Strictly fails closed (`r(199)`) on unsupported features (`method(adf)`, `group()`,
//!   `constraints()`, unsupported `vce()`, unsupported `covstructure()` types, `predict, scores`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::commands::{InRange, extract_if_in, split_options};
use crate::dataset::{StataNum, StataStorageType, StataValue};
use crate::estimation::factor::FittedDesignSpec;
use crate::estimation::heavy_math::{
    invert_oim_psd, maximize_bfgs_then_newton, maximize_damped_spd,
};
use crate::estimation::ml_common::{
    MlDerivs, MlProblem, VceSpec, abbrev, chi2_tail, cluster_groups, effective_n, matmul,
    parse_iterate, parse_vce, put, put_macros, put_weight_macros, sandwich, symmetrize, transpose,
};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{
    DisplayOptions, EstimationResult, PredictionLink, normal_critical_value, parse_level_option,
    two_sided_tail,
};
use crate::estimation::sample::{
    SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample, extract_weight_clause,
};
use crate::runtime::ado_loader::{
    VarlistRules, expand_varlist, resolve_var_abbrev, split_option_tokens,
};
use crate::runtime::ado_spine::confidence_level;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

const LN_2PI: f64 = 1.837_877_066_409_345_3; // ln(2 * pi)

#[derive(Debug, Clone, PartialEq)]
enum ParamConstraint {
    Free,
    Fixed(f64),
    Named(String),
}

#[derive(Debug, Clone)]
struct SemEquationSpec {
    target: String,
    endog_idx: usize,
    is_latent: bool,
    sources: Vec<(String, ParamConstraint)>,
    cons_override: Option<ParamConstraint>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CovStructTarget {
    ObsEndogErr,
    LatEndogErr,
    AllEndogErr,
    ObsExog,
    LatExog,
    AllExog,
}

#[derive(Debug, Clone)]
enum StructOp {
    Var(String, ParamConstraint),
    CovPair(String, String, ParamConstraint),
    CovStructure {
        target: CovStructTarget,
        unstructured: bool,
    },
}

#[derive(Debug, Clone)]
enum SemVce {
    Oim,
    Robust,
    Cluster(String),
    Sbentler,
}

impl SemVce {
    fn stata_name(&self) -> &'static str {
        match self {
            Self::Oim => "oim",
            Self::Robust => "robust",
            Self::Cluster(_) => "cluster",
            Self::Sbentler => "sbentler",
        }
    }

    fn vcetype_label(&self) -> &'static str {
        match self {
            Self::Oim => "OIM",
            Self::Robust | Self::Cluster(_) => "Robust",
            Self::Sbentler => "Satorra\u{2013}Bentler",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SemMethod {
    Ml,
    Mlmv,
}

#[derive(Debug, Clone)]
struct SemOptions {
    method: SemMethod,
    allmissing: bool,
    vce: Option<SemVce>,
    nocapslatent: bool,
    latent_vars: Vec<String>,
    noconstant: bool,
    nomeans: bool,
    xconditional: bool,
    noxconditional: bool,
    standardized: bool,
    level: Option<f64>,
    max_iter: usize,
    noheader: bool,
    notable: bool,
    coeflegend: bool,
    struct_ops: Vec<StructOp>,
    mean_specs: Vec<(String, ParamConstraint)>,
}

struct ResolvedStructure {
    err_var: Vec<ParamConstraint>,
    err_cov: Vec<(usize, usize, ParamConstraint)>,
    exog_var: Vec<ParamConstraint>,
    exog_cov: Vec<(usize, usize, ParamConstraint)>,
    exog_mean: Vec<ParamConstraint>,
    lx_mean_explicit: Vec<bool>,
    noxconditional: bool,
}

struct SbentlerResult {
    v_free: Vec<f64>,
    sbc_ms: f64,
    sbc_bs: f64,
}

struct ParsedMainClauses {
    paths_text: String,
    weight_spec: Option<WeightSpec>,
    if_expr: Option<String>,
    in_range: Option<InRange>,
}

struct ParsedSemPaths {
    oyvars: Vec<String>,
    lyvars: Vec<String>,
    oxvars: Vec<String>,
    lxvars: Vec<String>,
    ivars: Vec<String>,
    obs_ivars: Vec<String>,
    mvars: Vec<String>,
    eqs: Vec<SemEquationSpec>,
}

/// Entrypoint for Stata's `sem` command (estimation and replay).
#[allow(clippy::too_many_lines)]
pub fn exec_sem(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    if main_raw.trim().is_empty() {
        return replay_sem(session, opts_raw);
    }

    let opts = parse_sem_options(opts_raw)?;
    let level = opts.level.unwrap_or_else(|| confidence_level(session));
    let clauses = split_sem_main_and_clauses(main_raw)?;
    if clauses
        .weight_spec
        .as_ref()
        .is_some_and(|ws| ws.kind == WeightKind::Analytic)
    {
        return Err(SessionError::runtime(101, "aweight not allowed"));
    }

    let mut parsed = parse_sem_paths(session, &clauses.paths_text, &opts)?;
    let (p_o, p_l) = (parsed.oyvars.len(), parsed.lyvars.len());
    let (q_o, q_l) = (parsed.oxvars.len(), parsed.lxvars.len());
    let (d, has_latents) = (p_o + q_o, p_l > 0 || q_l > 0);
    let (p, q) = (p_o, q_o);

    let vce = match (
        opts.vce.clone(),
        clauses.weight_spec.as_ref().map(|w| w.kind),
    ) {
        (None, Some(WeightKind::Probability)) => SemVce::Robust,
        (None, _) => SemVce::Oim,
        (Some(SemVce::Oim), Some(WeightKind::Probability)) => {
            return Err(SessionError::runtime(
                198,
                "vce(oim) not allowed with pweights",
            ));
        }
        (Some(SemVce::Sbentler), Some(WeightKind::Probability | WeightKind::Importance)) => {
            return Err(SessionError::runtime(
                198,
                "vce(sbentler) not allowed with pweights or iweights",
            ));
        }
        (Some(v), _) => v,
    };
    if opts.method == SemMethod::Mlmv && matches!(vce, SemVce::Sbentler) {
        return Err(SessionError::runtime(
            198,
            "vce(sbentler) not allowed with method(mlmv)",
        ));
    }
    if opts.allmissing && opts.method != SemMethod::Mlmv {
        return Err(SessionError::runtime(
            198,
            "option allmissing only allowed with method(mlmv)",
        ));
    }
    if opts.nomeans && matches!(vce, SemVce::Robust | SemVce::Cluster(_)) {
        return Err(SessionError::runtime(
            198,
            "option nomeans not allowed with vce(robust), vce(cluster), or pweights",
        ));
    }
    let cluster_var = match &vce {
        SemVce::Cluster(cv) => Some(resolve_var_abbrev(session, cv)?),
        _ => None,
    };

    // Build estimation sample via shared `build_estimation_sample`.
    let all_vars: Vec<String> = parsed
        .oyvars
        .iter()
        .chain(parsed.oxvars.iter())
        .cloned()
        .collect();
    for vname in &all_vars {
        let var = session
            .dataset()
            .variable(vname)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
        if !var.data().is_numeric() {
            return Err(SessionError::runtime(109, "type mismatch"));
        }
    }
    let is_mlmv = opts.method == SemMethod::Mlmv;
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr: clauses.if_expr,
            in_range: clauses.in_range,
            required_numeric_vars: if is_mlmv {
                Vec::new()
            } else {
                all_vars.clone()
            },
            required_any_type_vars: cluster_var.iter().cloned().collect(),
            weight: clauses.weight_spec.clone(),
        },
    )?;

    let raw_kept_rows = sample.kept_rows();
    let raw_weights = sample.weights();
    let mut esample = sample.kept_mask();
    let mut alive_sample_rows: Vec<usize> = Vec::with_capacity(raw_kept_rows.len());
    let mut w_vec: Vec<f64> = Vec::with_capacity(raw_kept_rows.len());
    let mut z_data: Vec<f64> = Vec::new();
    let mut z_opt_data: Vec<Option<f64>> = Vec::new();
    let mut n_missing_rows = 0usize;
    let mut n_missing_cells = 0usize;
    let mut exog_has_missing = false;

    if is_mlmv {
        let var_cols: Vec<_> = all_vars
            .iter()
            .map(|v| session.dataset().variable(v).expect("verified").data())
            .collect();
        for (si, &orig_row) in raw_kept_rows.iter().enumerate() {
            let mut row_vals = vec![None; d];
            let mut any_obs = false;
            let mut row_miss_count = 0usize;
            let mut has_ext_miss = false;
            for (j, col) in var_cols.iter().enumerate() {
                match col.get(orig_row) {
                    Some(StataValue::Numeric(StataNum::Finite(v))) => {
                        row_vals[j] = Some(v);
                        any_obs = true;
                    }
                    Some(StataValue::Numeric(StataNum::Missing(StataMissing::Dot))) => {
                        row_miss_count += 1;
                    }
                    Some(StataValue::Numeric(StataNum::Missing(_))) => {
                        if opts.allmissing {
                            row_miss_count += 1;
                        } else {
                            has_ext_miss = true;
                            break;
                        }
                    }
                    _ => {
                        has_ext_miss = true;
                        break;
                    }
                }
            }
            if has_ext_miss || !any_obs {
                esample[orig_row] = false;
                continue;
            }
            if row_miss_count > 0 {
                n_missing_rows += 1;
                n_missing_cells += row_miss_count;
            }
            if row_vals[p..d].iter().any(Option::is_none) {
                exog_has_missing = true;
            }
            alive_sample_rows.push(si);
            w_vec.push(raw_weights.map_or(1.0, |ws| ws[si]));
            z_opt_data.extend_from_slice(&row_vals);
        }
    } else {
        let n_raw = raw_kept_rows.len();
        alive_sample_rows.extend(0..n_raw);
        w_vec = raw_weights.map_or_else(|| vec![1.0; n_raw], ToOwned::to_owned);
        z_data = vec![0.0; n_raw * d];
        for (j, vname) in all_vars.iter().enumerate() {
            let data = session.dataset().variable(vname).expect("verified").data();
            for (ri, &orig_row) in raw_kept_rows.iter().enumerate() {
                z_data[ri * d + j] = match data.get(orig_row) {
                    Some(StataValue::Numeric(StataNum::Finite(v))) => v,
                    _ => unreachable!("filtered finite by build_estimation_sample"),
                };
            }
        }
    }

    let n_kept = alive_sample_rows.len();
    if n_kept == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if n_kept == 1 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    let w_sum: f64 = w_vec.iter().sum();
    let weight_kind = clauses.weight_spec.as_ref().map(|w| w.kind);
    let local_alive: Vec<usize> = (0..n_kept).collect();
    let n_eff = effective_n(&w_vec, &local_alive, weight_kind);
    let n_reported = match weight_kind {
        Some(WeightKind::Frequency) => w_sum.round(),
        _ => n_kept as f64,
    };

    let (mlmv_patterns, z_mean, s_zz, s_xx, fixed_mu_x, ll_x, ll_sat, ll_base) = if is_mlmv {
        let patterns = build_mlmv_patterns(&z_opt_data, &w_vec, d)?;
        let (mu_sat, s_sat, ll_s) = fit_mvn_fiml_em(&patterns, &z_opt_data, &w_vec, d)?;
        if cholesky_inv_logdet_scaled(&s_sat, d).is_none() {
            return Err(SessionError::runtime(
                430,
                "observed covariance matrix is singular; convergence not achieved",
            ));
        }
        let mut s_xx_mat = vec![0.0; q * q];
        let mut f_mu_x = vec![0.0; q];
        for a in 0..q {
            f_mu_x[a] = mu_sat[p + a];
            for b in 0..q {
                s_xx_mat[a * q + b] = s_sat[(p + a) * d + (p + b)];
            }
        }
        let ll_x_base = if q == 0 {
            0.0
        } else if !exog_has_missing {
            let Some((_, logdet_x)) = cholesky_inv_logdet_scaled(&s_xx_mat, q) else {
                return Err(SessionError::runtime(
                    430,
                    "exogenous variables are collinear; convergence not achieved",
                ));
            };
            -0.5 * w_sum * (q as f64 * LN_2PI + logdet_x + q as f64)
        } else {
            // Fit saturated FIML MVN over exogenous variables (keeping rows with >= 1 observed x).
            let mut zx_opt: Vec<Option<f64>> = Vec::new();
            let mut wx: Vec<f64> = Vec::new();
            for i in 0..n_kept {
                let slice = &z_opt_data[i * d + p..(i + 1) * d];
                if slice.iter().any(Option::is_some) {
                    zx_opt.extend_from_slice(slice);
                    wx.push(w_vec[i]);
                }
            }
            if wx.is_empty() {
                return Err(SessionError::runtime(2000, "no observations"));
            }
            let x_pats = build_mlmv_patterns(&zx_opt, &wx, q)?;
            let (_, _, ll_xf) = fit_mvn_fiml_em(&x_pats, &zx_opt, &wx, q)?;
            ll_xf
        };
        // Baseline endogenous log-likelihood: independent univariate normals over observed rows.
        let mut ll_b = ll_x_base;
        for j in 0..p {
            let (mut wj, mut sum_j) = (0.0, 0.0);
            for i in 0..n_kept {
                if let Some(v) = z_opt_data[i * d + j] {
                    wj += w_vec[i];
                    sum_j += w_vec[i] * v;
                }
            }
            if wj <= 0.0 {
                return Err(SessionError::not_implemented(
                    "sem, method(mlmv) with completely unobserved variable",
                ));
            }
            let mj = sum_j / wj;
            let mut ss_j = 0.0;
            for i in 0..n_kept {
                if let Some(v) = z_opt_data[i * d + j] {
                    let diff = v - mj;
                    ss_j += w_vec[i] * diff * diff;
                }
            }
            let vj = ss_j / wj;
            if vj <= 0.0 || !vj.is_finite() {
                return Err(SessionError::runtime(
                    430,
                    "endogenous variable has zero variance",
                ));
            }
            ll_b += -0.5 * wj * (LN_2PI + vj.ln() + 1.0);
        }
        (
            patterns, mu_sat, s_sat, s_xx_mat, f_mu_x, ll_x_base, ll_s, ll_b,
        )
    } else {
        // Weighted sample means and ML covariance S_zz (divisor W).
        let (zm, szz) = weighted_mean_and_cov(&z_data, &w_vec, w_sum, d);
        let mut sxx = vec![0.0; q * q];
        for a in 0..q {
            for b in 0..q {
                sxx[a * q + b] = szz[(p + a) * d + (p + b)];
            }
        }
        let llx = if q > 0 {
            let Some((_, logdet_x)) = cholesky_inv_logdet_scaled(&sxx, q) else {
                return Err(SessionError::runtime(
                    430,
                    "exogenous variables are collinear; convergence not achieved",
                ));
            };
            -0.5 * w_sum * (q as f64 * LN_2PI + logdet_x + q as f64)
        } else {
            0.0
        };
        let Some((_, logdet_all)) = cholesky_inv_logdet_scaled(&szz, d) else {
            return Err(SessionError::runtime(
                430,
                "observed covariance matrix is singular; convergence not achieved",
            ));
        };
        let lls = -0.5 * w_sum * (d as f64 * LN_2PI + logdet_all + d as f64);
        let mut llb = llx;
        for i in 0..p {
            let v = szz[i * d + i];
            if v <= 0.0 || !v.is_finite() {
                return Err(SessionError::runtime(
                    430,
                    "endogenous variable has zero variance",
                ));
            }
            llb += -0.5 * w_sum * (LN_2PI + v.ln() + 1.0);
        }
        (Vec::new(), zm, szz, sxx, Vec::new(), llx, lls, llb)
    };

    let resolved = resolve_model_structure(
        session,
        &parsed.oyvars,
        &parsed.lyvars,
        &parsed.oxvars,
        &parsed.lxvars,
        &opts,
        &vce,
        is_mlmv && (exog_has_missing || !parsed.lxvars.is_empty()),
    )?;
    apply_latent_auto_constraints(&mut parsed, &resolved, &opts);
    let noxconditional = resolved.noxconditional;
    let layout = build_param_layout(&parsed, &resolved, &opts);

    // Identify dedicated unshared free intercepts and exogenous means so optimization runs in
    // mean-centered coordinates (100% invariant to location shifts like year=2000).
    let (centered_eq, free_int_eq, centered_exog, free_exog_mean) =
        identify_centered_means(&layout, opts.nomeans);
    let (d_scale, latent_sd) = compute_param_scales_and_latent_sds(&layout, &s_zz, d);

    let (psi_hat, ll_hat, iterations, bread_centered, oim_rank) = if is_mlmv || has_latents {
        let complete_patterns: Vec<MlmvPattern> = if is_mlmv {
            Vec::new()
        } else {
            vec![MlmvPattern {
                obs_idx: (0..d).collect(),
                mis_idx: Vec::new(),
                w_sum,
                mean: z_mean.clone(),
                scatter: s_zz.iter().map(|&v| v * w_sum).collect(),
                row_indices: (0..n_kept).collect(),
            }]
        };
        let active_patterns: &[MlmvPattern] = if is_mlmv {
            &mlmv_patterns
        } else {
            &complete_patterns
        };
        let fixed_mu_x_eff: Vec<f64> = if is_mlmv {
            fixed_mu_x.clone()
        } else {
            z_mean[p_o..d].to_vec()
        };
        let mlmv_problem = MlmvProblem {
            layout: &layout,
            patterns: active_patterns,
            z_mean: &z_mean,
            fixed_mu_x: &fixed_mu_x_eff,
            fixed_phi: &s_xx,
            d_scale: &d_scale,
            centered_eq: &centered_eq,
            centered_exog: &centered_exog,
            nomeans: opts.nomeans,
        };
        if layout.n_free == 0 {
            if layout.noxconditional && q_o > 0 {
                let th0 = layout.expand_params(&[]);
                let u0 = layout.unpack_matrices(&th0);
                if !is_psd_valid_cov(&u0.phi, layout.q, &layout.free_exog_var) {
                    return Err(SessionError::runtime(
                        1400,
                        "initial values not feasible: initial exogenous covariance matrix is not positive definite",
                    ));
                }
            }
            let Some((ll, _)) = mlmv_problem.eval_ll_and_grad_free(&[]) else {
                return Err(SessionError::runtime(430, "convergence not achieved"));
            };
            (Vec::new(), ll, 0usize, Vec::new(), 0usize)
        } else {
            let psi0 = if has_latents {
                initialize_latent_sem_params(
                    &layout,
                    &z_mean,
                    &s_zz,
                    &latent_sd,
                    &centered_eq,
                    &centered_exog,
                    opts.nomeans,
                )?
            } else {
                initialize_sem_params_from_moments(
                    &layout,
                    &z_mean,
                    &s_zz,
                    &centered_eq,
                    &centered_exog,
                    opts.nomeans,
                )?
            };
            let u0: Vec<f64> = psi0
                .iter()
                .zip(&d_scale)
                .map(|(&p0, &sc)| p0 / sc)
                .collect();
            let mut fit = maximize_bfgs_then_newton(
                &mlmv_problem,
                |u| mlmv_problem.eval_scaled_ll_grad(u),
                u0,
                opts.max_iter,
                session.cancel_token(),
            )?;
            let mut latent_oim = if has_latents && fit.converged && fit.derivs.ll.is_finite() {
                validate_and_invert_latent_oim(&mlmv_problem, &fit.b, w_sum)
            } else {
                None
            };
            let primary_ok = fit.converged
                && fit.derivs.ll.is_finite()
                && (!has_latents || latent_oim.is_some());
            if !primary_ok {
                let psi_fb = if has_latents {
                    fallback_init_params_latent(&layout, &z_mean, &s_zz, &latent_sd, &centered_exog)
                } else {
                    fallback_init_params(&layout, &z_mean, &s_zz, &centered_exog, d)
                };
                let u_fb: Vec<f64> = psi_fb
                    .iter()
                    .zip(&d_scale)
                    .map(|(&p0, &sc)| p0 / sc)
                    .collect();
                let fit_fb = maximize_bfgs_then_newton(
                    &mlmv_problem,
                    |u| mlmv_problem.eval_scaled_ll_grad(u),
                    u_fb,
                    opts.max_iter,
                    session.cancel_token(),
                )?;
                let fb_oim = if has_latents && fit_fb.converged && fit_fb.derivs.ll.is_finite() {
                    validate_and_invert_latent_oim(&mlmv_problem, &fit_fb.b, w_sum)
                } else {
                    None
                };
                let fb_ok = fit_fb.converged
                    && fit_fb.derivs.ll.is_finite()
                    && (!has_latents || fb_oim.is_some());
                if fb_ok && (!primary_ok || fit_fb.derivs.ll > fit.derivs.ll) {
                    fit = fit_fb;
                    latent_oim = fb_oim;
                }
            }
            let nf = layout.n_free;
            let (bread_u, rank_u) = if has_latents {
                let Some(valid) = latent_oim else {
                    return Err(SessionError::runtime(430, "convergence not achieved"));
                };
                valid
            } else {
                if !fit.converged || !fit.derivs.ll.is_finite() {
                    return Err(SessionError::runtime(430, "convergence not achieved"));
                }
                let neg_h_u = mlmv_problem.eval_neg_hessian_scaled(&fit.b);
                let no_bnd = vec![false; nf];
                let (b_u, _) = invert_oim_psd(&neg_h_u, nf, &no_bnd, 0);
                (b_u, nf)
            };
            let psi_opt: Vec<f64> = fit.b.iter().zip(&d_scale).map(|(&u, &sc)| u * sc).collect();
            let mut bread = vec![0.0; nf * nf];
            for a in 0..nf {
                for b in 0..nf {
                    bread[a * nf + b] = d_scale[a] * bread_u[a * nf + b] * d_scale[b];
                }
            }
            symmetrize(&mut bread, nf);
            (psi_opt, fit.derivs.ll, fit.iterations, bread, rank_u)
        }
    } else {
        let problem = SemProblem {
            layout: &layout,
            z_mean: &z_mean,
            s_zz: &s_zz,
            s_xx: &s_xx,
            d_scale: &d_scale,
            centered_eq: &centered_eq,
            centered_exog: &centered_exog,
            w_sum,
            ll_x,
            nomeans: opts.nomeans,
        };
        if layout.n_free == 0 {
            if layout.noxconditional && q > 0 {
                let th0 = layout.expand_params(&[]);
                let u0 = layout.unpack_matrices(&th0);
                if cholesky_inv_logdet_scaled(&u0.phi, q).is_none() {
                    return Err(SessionError::runtime(
                        1400,
                        "initial values not feasible: initial exogenous covariance matrix is not positive definite",
                    ));
                }
            }
            let Some((ll, _)) = problem.eval_ll_and_grad_free(&[]) else {
                return Err(SessionError::runtime(430, "convergence not achieved"));
            };
            (Vec::new(), ll, 0usize, Vec::new(), 0usize)
        } else {
            let psi0 = initialize_sem_params(
                &layout,
                &z_data,
                &w_vec,
                w_sum,
                &z_mean,
                &s_zz,
                &centered_eq,
                &centered_exog,
                opts.nomeans,
            )?;
            let u0: Vec<f64> = psi0
                .iter()
                .zip(&d_scale)
                .map(|(&p0, &sc)| p0 / sc)
                .collect();
            let mut fit = maximize_damped_spd(&problem, u0, opts.max_iter, session.cancel_token())?;
            if !fit.converged || !fit.derivs.ll.is_finite() {
                // Fallback start: zero free slopes/covs + sample variances for free variances
                // (stays inside the det(I - B) > 0 basin for constrained non-recursive cycles).
                let psi_fb = fallback_init_params(&layout, &z_mean, &s_zz, &centered_exog, d);
                let u_fb: Vec<f64> = psi_fb
                    .iter()
                    .zip(&d_scale)
                    .map(|(&p0, &sc)| p0 / sc)
                    .collect();
                let fit_fb =
                    maximize_damped_spd(&problem, u_fb, opts.max_iter, session.cancel_token())?;
                if fit_fb.converged && fit_fb.derivs.ll.is_finite() {
                    fit = fit_fb;
                }
            }
            if !fit.converged || !fit.derivs.ll.is_finite() {
                return Err(SessionError::runtime(430, "convergence not achieved"));
            }
            let nf = layout.n_free;
            let psi_opt: Vec<f64> = fit.b.iter().zip(&d_scale).map(|(&u, &sc)| u * sc).collect();
            let neg_h_u = problem.eval_neg_hessian_scaled(&fit.b);
            let no_bnd = vec![false; nf];
            let (bread_u, _) = invert_oim_psd(&neg_h_u, nf, &no_bnd, 0);
            let mut bread = vec![0.0; nf * nf];
            for a in 0..nf {
                for b in 0..nf {
                    bread[a * nf + b] = d_scale[a] * bread_u[a * nf + b] * d_scale[b];
                }
            }
            symmetrize(&mut bread, nf);
            (psi_opt, fit.derivs.ll, fit.iterations, bread, nf)
        }
    };

    // Uncenter dedicated free intercepts & exogenous means back to original coordinates.
    let (phi_hat, j_unc) =
        uncenter_params_and_jacobian(&layout, &psi_hat, &z_mean, &free_int_eq, &free_exog_mean);
    let theta_centered = layout.expand_params(&psi_hat);
    let theta_full = layout.expand_params(&phi_hat);
    let (clusters_opt, n_clust) = if let Some(ref cv) = cluster_var {
        let (ids, g) = cluster_groups(session, cv, &sample, &alive_sample_rows)?;
        (Some((ids, g)), Some(g))
    } else {
        (None, None)
    };
    let rank_deficient_oim = oim_rank < layout.n_free;
    let rank = match n_clust {
        Some(g) => oim_rank.min(g.saturating_sub(1)),
        None => oim_rank,
    };

    // Degrees of freedom & LR / Satorra-Bentler goodness-of-fit tests.
    let mean_d = if opts.nomeans { 0 } else { d };
    let mean_q = if opts.nomeans { 0 } else { q };
    let dim_s = d * (d + 1) / 2 + mean_d;
    let x_moments = q * (q + 1) / 2 + mean_q;
    let df_m = rank;
    let df_b = if opts.nomeans { p } else { 2 * p } + x_moments;
    let df_ms = if noxconditional {
        dim_s as isize - df_m as isize
    } else {
        dim_s as isize - (df_m + x_moments) as isize
    };
    let df_bs = dim_s as isize - df_b as isize;
    if has_latents && !rank_deficient_oim && df_ms < 0 {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }

    let nf = layout.n_free;
    let uncenter_vce = |vc: &[f64]| {
        if nf == 0 {
            return Vec::new();
        }
        let mut out = matmul(
            &matmul(&j_unc, vc, nf, nf, nf),
            &transpose(&j_unc, nf, nf),
            nf,
            nf,
            nf,
        );
        symmetrize(&mut out, nf);
        out
    };
    let (v_free, sb_res) = match &vce {
        SemVce::Oim => (uncenter_vce(&bread_centered), None),
        SemVce::Robust | SemVce::Cluster(_) if nf == 0 => (Vec::new(), None),
        SemVce::Robust | SemVce::Cluster(_) => {
            let scores_centered = if is_mlmv {
                compute_mlmv_obs_scores_centered(
                    &layout,
                    &theta_centered,
                    &z_opt_data,
                    &mlmv_patterns,
                    &z_mean,
                    &fixed_mu_x,
                    &s_xx,
                    &centered_eq,
                    &centered_exog,
                    opts.nomeans,
                )?
            } else if has_latents {
                compute_latent_ml_obs_scores_centered(
                    &layout,
                    &theta_centered,
                    &z_data,
                    &z_mean,
                    &s_xx,
                    &centered_eq,
                    &centered_exog,
                    opts.nomeans,
                )?
            } else {
                compute_obs_scores_centered(&layout, &theta_full, &z_data, &z_mean, &centered_eq)?
            };
            let cl_ref = clusters_opt.as_ref().map(|(ids, g)| (ids.as_slice(), *g));
            let v_c = sandwich(
                &bread_centered,
                nf,
                &scores_centered,
                &w_vec,
                weight_kind,
                cl_ref,
                n_eff,
            );
            (uncenter_vce(&v_c), None)
        }
        SemVce::Sbentler => {
            let sb = compute_sbentler(
                &layout,
                &theta_full,
                &z_data,
                &w_vec,
                w_sum,
                &z_mean,
                &s_zz,
                &d_scale,
                &centered_eq,
                &j_unc,
                opts.nomeans,
                df_ms,
                df_bs,
            )?;
            let vf = sb.v_free.clone();
            (vf, Some(sb))
        }
    };
    let bread_free = uncenter_vce(&bread_centered);
    let v_full = layout.expand_vce(&v_free);
    let v_modelbased_full = layout.expand_vce(&bread_free);
    let (b_std, v_std) = compute_standardized_and_vce(&layout, &theta_full, &v_full, &s_xx)?;

    let is_oim = matches!(vce, SemVce::Oim);
    let is_sbentler = matches!(vce, SemVce::Sbentler);
    let mlmv_has_missing = is_mlmv && n_missing_cells > 0;
    let posts_gof = (is_oim && !(mlmv_has_missing && opts.nomeans)) || is_sbentler;
    let df_s_posted = if mlmv_has_missing {
        d * (d + 1) / 2 + d
    } else {
        dim_s
    };

    let mut scalars = BTreeMap::new();
    for (k, v) in [
        ("N", n_reported),
        ("N_groups", 1.0),
        ("N_missing", n_missing_cells as f64),
        ("ll", ll_hat),
        ("critvalue", ll_hat),
        ("critvalue_s", ll_sat),
        ("critvalue_b", ll_base),
        ("df_m", df_m as f64),
        ("df_s", df_s_posted as f64),
        ("dim_s", dim_s as f64),
        ("df_b", df_b as f64),
        ("rank", rank as f64),
        ("converged", if layout.n_free == 0 { 0.0 } else { 1.0 }),
        ("ic", iterations as f64),
        ("rc", 0.0),
        ("k_oy", p_o as f64),
        ("k_ox", q_o as f64),
        ("k_ly", p_l as f64),
        ("k_lx", q_l as f64),
        ("k_eq_model", 0.0),
        ("k_autoCns", 0.0),
        ("modelmeans", if opts.nomeans { 0.0 } else { 1.0 }),
        ("estimates", 1.0),
        ("sbentler", if is_sbentler { 1.0 } else { 0.0 }),
        ("sem_vers", 2.0),
    ] {
        put(&mut scalars, k, v);
    }
    if is_mlmv && n_missing_cells > 0 {
        put(&mut scalars, "N_cc", (n_kept - n_missing_rows) as f64);
        put(&mut scalars, "N_mvpat", mlmv_patterns.len() as f64);
    }
    if let Some(g) = n_clust {
        put(&mut scalars, "N_clust", g as f64);
    }
    if posts_gof {
        let chi2_ms = if df_ms < 0 {
            0.0
        } else {
            (2.0 * (ll_sat - ll_hat)).max(0.0)
        };
        let chi2_bs = if df_bs < 0 {
            0.0
        } else {
            (2.0 * (ll_sat - ll_base)).max(0.0)
        };
        // On rank-deficient models with structurally inert parameters (e.g. `var(F1@0)` or all
        // outgoing paths `@0`), Stata suppresses `df_ms`/`chi2_ms`/`p_ms` while preserving
        // baseline GoF (`df_bs`/`chi2_bs`/`p_bs`) and Satorra-Bentler scaled statistics.
        if !rank_deficient_oim {
            put(&mut scalars, "chi2_ms", chi2_ms);
            put(&mut scalars, "df_ms", df_ms as f64);
            scalars.insert(
                "p_ms".to_string(),
                if df_ms > 0 {
                    StataScalar::from_f64(chi2_tail(df_ms as f64, chi2_ms))
                } else {
                    StataScalar::Missing(StataMissing::Dot)
                },
            );
        }
        put(&mut scalars, "chi2_bs", chi2_bs);
        put(&mut scalars, "df_bs", df_bs as f64);
        scalars.insert(
            "p_bs".to_string(),
            if df_bs > 0 {
                StataScalar::from_f64(chi2_tail(df_bs as f64, chi2_bs))
            } else {
                StataScalar::Missing(StataMissing::Dot)
            },
        );
        if let Some(ref sb) = sb_res {
            let (sbc_ms, chi2sb_ms, psb_ms) = if df_ms > 0 && sb.sbc_ms > 1e-15 {
                let c2 = (chi2_ms / sb.sbc_ms).max(0.0);
                (
                    sb.sbc_ms,
                    c2,
                    StataScalar::from_f64(chi2_tail(df_ms as f64, c2)),
                )
            } else {
                (0.0, 0.0, StataScalar::Missing(StataMissing::Dot))
            };
            let (sbc_bs, chi2sb_bs, psb_bs) = if df_bs > 0 && sb.sbc_bs > 1e-15 {
                let c2 = (chi2_bs / sb.sbc_bs).max(0.0);
                (
                    sb.sbc_bs,
                    c2,
                    StataScalar::from_f64(chi2_tail(df_bs as f64, c2)),
                )
            } else {
                (0.0, 0.0, StataScalar::Missing(StataMissing::Dot))
            };
            put(&mut scalars, "sbc_ms", sbc_ms);
            put(&mut scalars, "chi2sb_ms", chi2sb_ms);
            scalars.insert("psb_ms".to_string(), psb_ms);
            put(&mut scalars, "sbc_bs", sbc_bs);
            put(&mut scalars, "chi2sb_bs", chi2sb_bs);
            scalars.insert("psb_bs".to_string(), psb_bs);
        }
    }

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "sem"),
            ("cmdline", &format!("sem {}", rest.trim())),
            ("title", "Structural equation model"),
            ("method", if is_mlmv { "mlmv" } else { "ml" }),
            ("vce", vce.stata_name()),
            ("vcetype", vce.vcetype_label()),
            (
                "crittype",
                if is_oim {
                    "log likelihood"
                } else {
                    "log pseudolikelihood"
                },
            ),
            ("data", "raw"),
            (
                "moments_type",
                if mlmv_has_missing {
                    "saturated"
                } else {
                    "sample"
                },
            ),
            ("technique", "nr"),
            ("evaltype", "d2"),
            ("estat_cmd", "sem_estat"),
            ("predict", "sem_p"),
            ("properties", "b V"),
            ("oyvars", &parsed.oyvars.join(" ")),
        ],
    );
    if !parsed.lyvars.is_empty() {
        macros.insert("lyvars".to_string(), parsed.lyvars.join(" "));
    }
    if !parsed.oxvars.is_empty() {
        if !noxconditional {
            macros.insert("xconditional".to_string(), "xconditional".to_string());
        }
        macros.insert("oxvars".to_string(), parsed.oxvars.join(" "));
    }
    if !parsed.lxvars.is_empty() {
        macros.insert("lxvars".to_string(), parsed.lxvars.join(" "));
    }
    if !parsed.ivars.is_empty() {
        macros.insert("ivars".to_string(), parsed.ivars.join(" "));
    }
    if !parsed.mvars.is_empty() {
        macros.insert("mvars".to_string(), parsed.mvars.join(" "));
    }
    let obs_pred_set: BTreeSet<&str> = parsed
        .obs_ivars
        .iter()
        .chain(parsed.oxvars.iter())
        .map(String::as_str)
        .collect();
    let mut covs_macro: Vec<String> = Vec::new();
    for eq in &parsed.eqs {
        for (src, cns) in &eq.sources {
            if !matches!(cns, ParamConstraint::Fixed(v) if *v == 0.0)
                && obs_pred_set.contains(src.as_str())
                && !covs_macro.contains(src)
            {
                covs_macro.push(src.clone());
            }
        }
    }
    if covs_macro.is_empty() {
        macros.insert("covariates".to_string(), "_NONE".to_string());
    } else {
        macros.insert("covariates".to_string(), covs_macro.join(" "));
    }
    if let Some(ref cv) = cluster_var {
        macros.insert("clustvar".to_string(), cv.clone());
    }
    if posts_gof {
        macros.insert("chi2type_ms".to_string(), "LR".to_string());
        macros.insert("chi2type_bs".to_string(), "LR".to_string());
    }
    if opts.standardized {
        macros.insert("stdopt".to_string(), "standardized".to_string());
    }
    put_weight_macros(&mut macros, clauses.weight_spec.as_ref());

    let var_stripes: Vec<(String, String)> = all_vars
        .iter()
        .map(|v| (String::new(), v.clone()))
        .collect();
    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert("S".to_string(), sym_matrix(d, &var_stripes, &s_zz));
    extra_matrices.insert(
        "means".to_string(),
        row_vec_matrix("r1", &var_stripes, &z_mean),
    );
    extra_matrices.insert(
        "wsum".to_string(),
        StataMatrix::new(
            1,
            1,
            vec![(String::new(), "wgt".to_string())],
            vec![(String::new(), "c1".to_string())],
            vec![MatrixCell::Finite(w_sum)],
        ),
    );
    extra_matrices.insert(
        "b_std".to_string(),
        row_vec_matrix("r1", &layout.stripes, &b_std),
    );
    extra_matrices.insert(
        "V_std".to_string(),
        sym_matrix(layout.stripes.len(), &layout.stripes, &v_std),
    );
    if matches!(vce, SemVce::Robust | SemVce::Cluster(_)) {
        extra_matrices.insert(
            "V_modelbased".to_string(),
            sym_matrix(layout.stripes.len(), &layout.stripes, &v_modelbased_full),
        );
    }
    if let Some(cns_mat) = layout.build_cns_matrix() {
        extra_matrices.insert("Cns".to_string(), cns_mat);
    }

    let result = EstimationResult {
        cmd: "sem".to_string(),
        depvar: parsed.oyvars.join(" "),
        title: "Structural equation model".to_string(),
        stripes: layout.stripes.clone(),
        b: theta_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample,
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
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };

    // Publish e() silently, then build sem's exact r(table) and formatted display.
    let quiet_disp = DisplayOptions {
        noheader: true,
        notable: true,
        ..Default::default()
    };
    let prev_out = session.output_enabled();
    session.set_output_enabled(false);
    let pub_res = result.publish_owned_with_display(session, level, quiet_disp);
    session.set_output_enabled(prev_out);
    pub_res?;

    post_and_display_sem_table(
        session,
        opts.standardized,
        level,
        opts.noheader,
        opts.notable,
        opts.coeflegend,
    )
}

/// Replay an active `sem` estimation result (`sem [, standardized level(#) noheader notable coeflegend]`).
fn replay_sem(session: &mut StataSession, opts_raw: &str) -> Result<(), SessionError> {
    if session.e_returns().get_macro("cmd") != Some("sem") {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let (mut standardized, mut noheader, mut notable, mut coeflegend) =
        (false, false, false, false);
    let mut level: Option<f64> = None;
    for tok in split_option_tokens(opts_raw) {
        let lower = tok.name.to_ascii_lowercase();
        if abbrev(&lower, "standardized", 5) && tok.arg.is_none() {
            standardized = true;
        } else if abbrev(&lower, "level", 1) {
            level = Some(parse_level_option(tok.arg.as_deref())?);
        } else if abbrev(&lower, "noheader", 6) && tok.arg.is_none() {
            noheader = true;
        } else if abbrev(&lower, "notable", 5) && tok.arg.is_none() {
            notable = true;
        } else if abbrev(&lower, "coeflegend", 5) && tok.arg.is_none() {
            coeflegend = true;
        } else if lower == "nolog" && tok.arg.is_none() {
            // Accepted quietly.
        } else {
            return Err(SessionError::option_not_allowed(&tok.name));
        }
    }
    if standardized && coeflegend {
        return Err(SessionError::runtime(
            198,
            "options standardized and coeflegend may not be combined",
        ));
    }
    let level = level.unwrap_or_else(|| confidence_level(session));
    post_and_display_sem_table(session, standardized, level, noheader, notable, coeflegend)
}

/// Post exact Stata 19.5 `sem` `r(table)` (with `.b` z/p & log-scale CI on `/var(e.*)`, and
/// `e(b_std)`/`e(V_std)` when `standardized`) and write the formatted output table.
fn post_and_display_sem_table(
    session: &mut StataSession,
    standardized: bool,
    level: f64,
    noheader: bool,
    notable: bool,
    coeflegend: bool,
) -> Result<(), SessionError> {
    if notable {
        session.r_returns_mut().clear();
        return Ok(());
    }
    let (b_mat, v_mat, n_obs, ll, vcetype, title) = {
        let e = session.e_returns();
        let (b_key, v_key) = if standardized {
            ("b_std", "V_std")
        } else {
            ("b", "V")
        };
        let b_m = e
            .get_matrix(b_key)
            .cloned()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
        let v_m = e
            .get_matrix(v_key)
            .cloned()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
        let n_obs = match e.get_scalar("N") {
            Some(StataScalar::Float(v)) => *v,
            _ => 0.0,
        };
        let ll = match e.get_scalar("ll") {
            Some(StataScalar::Float(v)) => *v,
            _ => f64::NAN,
        };
        let vcetype = e.get_macro("vcetype").unwrap_or("OIM").to_string();
        let title = e
            .get_macro("title")
            .unwrap_or("Structural equation model")
            .to_string();
        (b_m, v_m, n_obs, ll, vcetype, title)
    };

    let k = b_mat.cols;
    let z_crit = normal_critical_value(level);
    let mut vals = vec![MatrixCell::Missing(StataMissing::Dot); 9 * k];
    for c in 0..k {
        let coef = match b_mat.values.get(c) {
            Some(MatrixCell::Finite(v)) if v.is_finite() => *v,
            _ => continue,
        };
        vals[c] = MatrixCell::Finite(coef);
        vals[7 * k + c] = MatrixCell::Finite(z_crit);
        vals[8 * k + c] = MatrixCell::Finite(0.0);
        let stripe = &b_mat.col_stripes[c];
        let is_var_param = stripe.0 == "/" && stripe.1.starts_with("var(");
        if is_var_param {
            vals[2 * k + c] = MatrixCell::Missing(StataMissing::B);
            vals[3 * k + c] = MatrixCell::Missing(StataMissing::B);
        }
        let Some(var) = (match v_mat.values.get(c * k + c) {
            Some(MatrixCell::Finite(v)) if v.is_finite() && *v > 0.0 => Some(*v),
            _ => None,
        }) else {
            continue;
        };
        let se = var.sqrt();
        vals[k + c] = MatrixCell::Finite(se);
        if is_var_param {
            if coef > 0.0 {
                let d = z_crit * se / coef;
                vals[4 * k + c] = MatrixCell::Finite((coef.ln() - d).exp());
                vals[5 * k + c] = MatrixCell::Finite((coef.ln() + d).exp());
            }
        } else {
            let z = coef / se;
            let pval = two_sided_tail(z, None);
            vals[2 * k + c] = MatrixCell::Finite(z);
            vals[3 * k + c] = MatrixCell::Finite(pval);
            vals[4 * k + c] = MatrixCell::Finite(coef - z_crit * se);
            vals[5 * k + c] = MatrixCell::Finite(coef + z_crit * se);
        }
    }

    let table = StataMatrix {
        rows: 9,
        cols: k,
        row_stripes: ["b", "se", "z", "pvalue", "ll", "ul", "df", "crit", "eform"]
            .into_iter()
            .map(|s| (String::new(), s.to_string()))
            .collect(),
        col_stripes: b_mat.col_stripes.clone(),
        values: vals,
        notes: Default::default(),
    };
    {
        let r = session.r_returns_mut();
        r.clear();
        r.set_matrix("table", table.clone());
        r.set_scalar("level", StataScalar::from_f64(level));
    }

    if session.output_enabled() {
        let fmt_cell = |cell: MatrixCell, w: usize, prec: usize, missing: &str| match cell {
            MatrixCell::Finite(v) => format!("{v:>w$.prec$}"),
            _ => format!("{missing:>w$}"),
        };
        if !noheader {
            session.write_output_line(&format!("{title:<44} Number of obs = {:>10.0}", n_obs));
            if ll.is_finite() {
                session.write_output_line(&format!("Log likelihood = {ll:.6}"));
            }
            session.write_output_line("");
        }
        let coef_hdr = if standardized {
            "Std. coef."
        } else {
            "Coefficient"
        };
        let rule = "-".repeat(78);
        session.write_output_line(&rule);
        if coeflegend {
            session.write_output_line(&format!("{:>20} | {:>11}  Legend", "", coef_hdr));
        } else {
            let lvl_str = format_level(level);
            session.write_output_line(&format!("{:>20} | {:>24}", "", vcetype));
            session.write_output_line(&format!(
                "{:>20} | {:>11} {:>11} {:>7} {:>6}   [{lvl_str}% conf. interval]",
                "", coef_hdr, "Std. err.", "z", "P>|z|"
            ));
        }
        session.write_output_line(&format!("{}+{}", "-".repeat(21), "-".repeat(56)));
        for c in 0..k {
            let (eq, nm) = &b_mat.col_stripes[c];
            let lbl = if eq == "/" {
                format!("/{nm}")
            } else {
                format!("{eq}:{nm}")
            };
            if coeflegend {
                session.write_output_line(&format!(
                    "{lbl:>20} | {}  _b[{lbl}]",
                    fmt_cell(table.values[c], 11, 6, ".")
                ));
            } else {
                session.write_output_line(&format!(
                    "{lbl:>20} | {} {} {} {}  {} {}",
                    fmt_cell(table.values[c], 11, 6, "."),
                    fmt_cell(table.values[k + c], 11, 6, "(constrained)"),
                    fmt_cell(table.values[2 * k + c], 7, 2, ""),
                    fmt_cell(table.values[3 * k + c], 6, 3, ""),
                    fmt_cell(table.values[4 * k + c], 10, 6, ""),
                    fmt_cell(table.values[5 * k + c], 10, 6, ""),
                ));
            }
        }
        session.write_output_line(&rule);
    }
    session.set_last_rc(0);
    Ok(())
}

/// Postestimation `predict` after `sem`: `predict newvarlist, xb[(eq)] | latent[(var)] | xblatent[(eq)]`.
#[allow(clippy::too_many_lines)]
pub fn predict_sem(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PredictStat {
        Xb,
        Latent,
        XbLatent,
    }

    let (main_raw, opts_raw) = split_options(rest);
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let split_macro = |k: &str| -> Vec<String> {
        est.macros
            .get(k)
            .map(|s| s.split_whitespace().map(str::to_string).collect())
            .unwrap_or_default()
    };
    let oyvars = split_macro("oyvars");
    if oyvars.is_empty() {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let lyvars = split_macro("lyvars");
    let oxvars = split_macro("oxvars");
    let lxvars = split_macro("lxvars");
    let all_latvars: Vec<String> = lyvars.iter().chain(lxvars.iter()).cloned().collect();

    let mut stat = PredictStat::Xb;
    let mut eq_filter: Option<Vec<String>> = None;
    let mut saw_stat = false;
    for tok in split_option_tokens(opts_raw) {
        let lower = tok.name.to_ascii_lowercase();
        if lower == "xb" {
            if saw_stat {
                return Err(SessionError::runtime(198, "only one statistic allowed"));
            }
            saw_stat = true;
            stat = PredictStat::Xb;
            if let Some(arg) = tok.arg {
                let mut eqs = Vec::new();
                for name in arg.split_whitespace() {
                    let resolved =
                        resolve_var_abbrev(session, name).unwrap_or_else(|_| name.to_string());
                    if !oyvars.iter().any(|y| y == &resolved) {
                        return Err(SessionError::runtime(
                            111,
                            format!("endogenous variable {name} not found"),
                        ));
                    }
                    eqs.push(resolved);
                }
                if eqs.is_empty() {
                    return Err(SessionError::runtime(198, "xb() requires a variable name"));
                }
                eq_filter = Some(eqs);
            }
        } else if abbrev(&lower, "latent", 3) {
            if saw_stat {
                return Err(SessionError::runtime(198, "only one statistic allowed"));
            }
            saw_stat = true;
            stat = PredictStat::Latent;
            if all_latvars.is_empty() {
                return Err(SessionError::runtime(198, "no latent variables in model"));
            }
            if let Some(arg) = tok.arg {
                let mut req = Vec::new();
                for name in arg.split_whitespace() {
                    if !all_latvars.iter().any(|l| l == name) {
                        return Err(SessionError::runtime(
                            111,
                            format!("latent variable {name} not found"),
                        ));
                    }
                    req.push(name.to_string());
                }
                if req.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        "latent() requires a variable name",
                    ));
                }
                eq_filter = Some(req);
            }
        } else if abbrev(&lower, "xblatent", 5) {
            if saw_stat {
                return Err(SessionError::runtime(198, "only one statistic allowed"));
            }
            saw_stat = true;
            stat = PredictStat::XbLatent;
            if lyvars.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "no endogenous latent variables in model",
                ));
            }
            if let Some(arg) = tok.arg {
                let mut req = Vec::new();
                for name in arg.split_whitespace() {
                    if !lyvars.iter().any(|l| l == name) {
                        return Err(SessionError::runtime(
                            111,
                            format!("endogenous latent variable {name} not found"),
                        ));
                    }
                    req.push(name.to_string());
                }
                if req.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        "xblatent() requires a variable name",
                    ));
                }
                eq_filter = Some(req);
            }
        } else if abbrev(&lower, "residuals", 3) {
            return Err(SessionError::option_not_allowed(&tok.name));
        } else if abbrev(&lower, "scores", 2) {
            return Err(SessionError::not_implemented(format!(
                "predict, {} after sem",
                tok.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&tok.name));
        }
    }

    let target_eqs = eq_filter.unwrap_or_else(|| match stat {
        PredictStat::Xb => oyvars.clone(),
        PredictStat::Latent => all_latvars.clone(),
        PredictStat::XbLatent => lyvars.clone(),
    });
    let targets = parse_predict_targets(session, &head, target_eqs.len(), StataStorageType::Float)?;
    if targets.vars.len() != target_eqs.len() {
        return Err(SessionError::runtime(
            102,
            format!(
                "expected {} new variable(s) for sem predict, got {}",
                target_eqs.len(),
                targets.vars.len()
            ),
        ));
    }

    // Reconstruct full `(B, G, alpha, Psi, mu_x, Phi)` over `endog = [oyvars, lyvars]` and
    // `exog = [oxvars, lxvars]` and joint `(mu_all, Sigma_all)` over `[oyvars, lyvars, oxvars, lxvars]`
    // so both missing observed entries and all latent variables use exact conditional-Gaussian
    // empirical-Bayes / regression prediction matching Stata 19.5.
    let (p_o, p_l, q_o, q_l) = (oyvars.len(), lyvars.len(), oxvars.len(), lxvars.len());
    let (p, q, d_o) = (p_o + p_l, q_o + q_l, p_o + q_o);
    let d_all = p + q;
    let endog: Vec<String> = oyvars.iter().chain(lyvars.iter()).cloned().collect();
    let exog: Vec<String> = oxvars.iter().chain(lxvars.iter()).cloned().collect();
    let all_obs_vars: Vec<String> = oyvars.iter().chain(oxvars.iter()).cloned().collect();
    let modelmeans = matches!(
        est.scalars.get("modelmeans"),
        Some(StataScalar::Float(v)) if *v != 0.0
    );

    let is_xconditional = est.macros.contains_key("xconditional");
    let (mut b_mat, mut g_mat, mut alpha, mut psi, mut phi, mut mu_x) = (
        vec![0.0; p * p],
        vec![0.0; p * q],
        vec![0.0; p],
        vec![0.0; p * p],
        vec![0.0; q * q],
        vec![0.0; q],
    );
    for (idx, (eq, name)) in est.stripes.iter().enumerate() {
        let coef = est.b.get(idx).copied().unwrap_or(0.0);
        if eq == "/" {
            if let Some(inner) = name
                .strip_prefix("var(e.")
                .and_then(|s| s.strip_suffix(')'))
            {
                if let Some(i) = endog.iter().position(|y| y == inner) {
                    psi[i * p + i] = coef;
                }
            } else if let Some(inner) = name.strip_prefix("var(").and_then(|s| s.strip_suffix(')'))
            {
                if let Some(k) = exog.iter().position(|x| x == inner)
                    && (!is_xconditional || k >= q_o)
                {
                    phi[k * q + k] = coef;
                }
            } else if let Some(inner) = name.strip_prefix("mean(").and_then(|s| s.strip_suffix(')'))
            {
                if modelmeans
                    && let Some(k) = exog.iter().position(|x| x == inner)
                    && (!is_xconditional || k >= q_o)
                {
                    mu_x[k] = coef;
                }
            } else if let Some(inner) = name.strip_prefix("cov(").and_then(|s| s.strip_suffix(')'))
                && let Some((l, r)) = inner.split_once(',')
            {
                let (le, lv) = split_error_prefix(l.trim());
                let (re, rv) = split_error_prefix(r.trim());
                if le && re {
                    if let (Some(i), Some(j)) = (
                        endog.iter().position(|y| y == lv),
                        endog.iter().position(|y| y == rv),
                    ) {
                        psi[i * p + j] = coef;
                        psi[j * p + i] = coef;
                    }
                } else if !le
                    && !re
                    && let (Some(a), Some(b)) = (
                        exog.iter().position(|x| x == lv),
                        exog.iter().position(|x| x == rv),
                    )
                    && (!is_xconditional || a >= q_o || b >= q_o)
                {
                    phi[a * q + b] = coef;
                    phi[b * q + a] = coef;
                }
            }
        } else if let Some(eq_i) = endog.iter().position(|y| y == eq) {
            if name == "_cons" {
                alpha[eq_i] = coef;
            } else if let Some(sy) = endog.iter().position(|y| y == name) {
                b_mat[eq_i * p + sy] = coef;
            } else if let Some(sx) = exog.iter().position(|x| x == name) {
                g_mat[eq_i * q + sx] = coef;
            }
        }
    }

    if is_xconditional && q_o > 0 {
        if let Some(s_mat) = est.extra_matrices.get("S")
            && s_mat.rows == d_o
            && s_mat.cols == d_o
        {
            for a in 0..q_o {
                for b in 0..q_o {
                    if let Some(MatrixCell::Finite(v)) =
                        s_mat.values.get((p_o + a) * d_o + (p_o + b))
                    {
                        phi[a * q + b] = *v;
                    }
                }
            }
        }
        if modelmeans
            && let Some(m_mat) = est.extra_matrices.get("means")
            && m_mat.cols == d_o
        {
            for (k, mx) in mu_x.iter_mut().enumerate().take(q_o) {
                if let Some(MatrixCell::Finite(v)) = m_mat.values.get(p_o + k) {
                    *mx = *v;
                }
            }
        }
    }
    let implied_model: Option<(Vec<f64>, Vec<f64>)> =
        lu_inv_logabsdet(&identity_minus(&b_mat, p), p).map(|(a_inv, _)| {
            let mut mu = vec![0.0; d_all];
            if modelmeans {
                for i in 0..p {
                    let mut rhs = 0.0;
                    for j in 0..p {
                        let gx: f64 = (0..q).map(|k| g_mat[j * q + k] * mu_x[k]).sum();
                        rhs += a_inv[i * p + j] * (alpha[j] + gx);
                    }
                    mu[i] = rhs;
                }
                mu[p..d_all].copy_from_slice(&mu_x);
            }
            let s_yx = if q > 0 {
                matmul(&matmul(&a_inv, &g_mat, p, p, q), &phi, p, q, q)
            } else {
                Vec::new()
            };
            let mut inner = psi.clone();
            if q > 0 {
                let gsg = matmul(
                    &matmul(&g_mat, &phi, p, q, q),
                    &transpose(&g_mat, p, q),
                    p,
                    q,
                    p,
                );
                for (a, b) in inner.iter_mut().zip(&gsg) {
                    *a += *b;
                }
            }
            let s_yy = matmul(
                &matmul(&a_inv, &inner, p, p, p),
                &transpose(&a_inv, p, p),
                p,
                p,
                p,
            );
            let mut sigma = vec![0.0; d_all * d_all];
            for i in 0..p {
                for j in 0..p {
                    sigma[i * d_all + j] = s_yy[i * p + j];
                }
                for k in 0..q {
                    let v = s_yx[i * q + k];
                    sigma[i * d_all + p + k] = v;
                    sigma[(p + k) * d_all + i] = v;
                }
            }
            for a in 0..q {
                for b in 0..q {
                    sigma[(p + a) * d_all + (p + b)] = phi[a * q + b];
                }
            }
            (mu, sigma)
        });

    #[derive(Clone, Copy)]
    enum CellObs {
        Finite(f64),
        SysMiss,
        ExtMiss,
    }
    let n_obs = session.dataset().n_obs();
    let mut obs_cols: Vec<Vec<CellObs>> = Vec::with_capacity(d_o);
    for vname in &all_obs_vars {
        let var = session
            .dataset()
            .variable(vname)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
        obs_cols.push(
            (0..n_obs)
                .map(|r| match var.data().get(r) {
                    Some(StataValue::Numeric(StataNum::Finite(x))) if x.is_finite() => {
                        CellObs::Finite(x)
                    }
                    Some(StataValue::Numeric(StataNum::Missing(StataMissing::Dot))) => {
                        CellObs::SysMiss
                    }
                    _ => CellObs::ExtMiss,
                })
                .collect(),
        );
    }

    // Map each observed variable `j in 0..d_o` to its slot in `z_all = [oy, ly, ox, lx]`.
    let obs_to_all: Vec<usize> = (0..p_o).chain((0..q_o).map(|k| p + k)).collect();
    let lat_all_slots: Vec<usize> = (p_o..p).chain((q_o..q).map(|k| p + k)).collect();

    let target_slots: Vec<usize> = match stat {
        PredictStat::Xb | PredictStat::XbLatent => target_eqs
            .iter()
            .map(|eq| endog.iter().position(|y| y == eq).expect("checked above"))
            .collect(),
        PredictStat::Latent => target_eqs
            .iter()
            .map(|lv| {
                if let Some(i) = lyvars.iter().position(|y| y == lv) {
                    p_o + i
                } else {
                    let k = lxvars.iter().position(|x| x == lv).expect("checked above");
                    p + q_o + k
                }
            })
            .collect(),
    };
    let mut outs: Vec<Vec<Option<f64>>> = vec![vec![None; n_obs]; target_slots.len()];
    let mut inv_cache: HashMap<Vec<usize>, Option<Vec<f64>>> = HashMap::new();
    let mut z_imp = vec![0.0; d_all];
    let mut obs_idx = Vec::with_capacity(d_o);
    let mut mis_idx = Vec::with_capacity(d_all);

    for r in 0..n_obs {
        if !mask[r] {
            continue;
        }
        obs_idx.clear();
        mis_idx.clear();
        let mut has_ext_miss = false;
        for j in 0..d_o {
            let slot = obs_to_all[j];
            match obs_cols[j][r] {
                CellObs::Finite(v) => {
                    z_imp[slot] = v;
                    obs_idx.push(slot);
                }
                CellObs::SysMiss => mis_idx.push(slot),
                CellObs::ExtMiss => {
                    has_ext_miss = true;
                    break;
                }
            }
        }
        if has_ext_miss {
            continue;
        }
        mis_idx.extend_from_slice(&lat_all_slots);
        let mut row_ok = true;
        if !mis_idx.is_empty() {
            if let Some((ref mu, ref sigma)) = implied_model {
                if obs_idx.is_empty() {
                    for &m in &mis_idx {
                        z_imp[m] = mu[m];
                    }
                } else {
                    let inv_oo_opt = inv_cache.entry(obs_idx.clone()).or_insert_with(|| {
                        let no = obs_idx.len();
                        let mut s_oo = vec![0.0; no * no];
                        for (a, &ia) in obs_idx.iter().enumerate() {
                            for (b, &ib) in obs_idx.iter().enumerate() {
                                s_oo[a * no + b] = sigma[ia * d_all + ib];
                            }
                        }
                        cholesky_inv_logdet_scaled(&s_oo, no).map(|(inv, _)| inv)
                    });
                    if let Some(inv_oo) = inv_oo_opt {
                        let no = obs_idx.len();
                        let diff: Vec<f64> = obs_idx.iter().map(|&i| z_imp[i] - mu[i]).collect();
                        let delta: Vec<f64> = (0..no)
                            .map(|a| (0..no).map(|b| inv_oo[a * no + b] * diff[b]).sum())
                            .collect();
                        for &m in &mis_idx {
                            let corr: f64 = obs_idx
                                .iter()
                                .enumerate()
                                .map(|(k, &io)| sigma[m * d_all + io] * delta[k])
                                .sum();
                            z_imp[m] = mu[m] + corr;
                        }
                    } else {
                        row_ok = false;
                    }
                }
            } else {
                row_ok = false;
            }
        }
        if !row_ok {
            continue;
        }
        for (out_i, &slot) in target_slots.iter().enumerate() {
            let val = match stat {
                PredictStat::Latent => z_imp[slot],
                PredictStat::Xb | PredictStat::XbLatent => {
                    let mut acc = alpha[slot];
                    for j in 0..p {
                        acc += b_mat[slot * p + j] * z_imp[j];
                    }
                    for k in 0..q {
                        acc += g_mat[slot * q + k] * z_imp[p + k];
                    }
                    acc
                }
            };
            if val.is_finite() {
                outs[out_i][r] = Some(val);
            }
        }
    }

    for (((newvar, storage), eq_name), out) in targets.vars.iter().zip(&target_eqs).zip(&outs) {
        let lbl = match stat {
            PredictStat::Xb => format!("Linear prediction ({eq_name})"),
            PredictStat::Latent => format!("Latent variable ({eq_name})"),
            PredictStat::XbLatent => format!("Linear prediction ({eq_name})"),
        };
        add_prediction_variable(session, newvar, *storage, out, &lbl)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Parsing: paths, constraints, clauses, options
// ---------------------------------------------------------------------------------------------

fn split_sem_main_and_clauses(main_raw: &str) -> Result<ParsedMainClauses, SessionError> {
    let trimmed = main_raw.trim();
    if trimmed.starts_with('[') {
        return Err(SessionError::runtime(
            198,
            "weights not allowed before path specification",
        ));
    }
    let check_bare_w = |s: &str| -> Result<(), SessionError> {
        if let Some(bi) = s.find('[')
            && let Some(bj) = s[bi + 1..].find(']')
        {
            let inner = s[bi + 1..bi + 1 + bj].trim();
            if let Some((lhs, _)) = inner.split_once('=')
                && lhs.trim().eq_ignore_ascii_case("w")
            {
                return Err(SessionError::not_implemented(
                    "sem with default [w=] weight",
                ));
            }
        }
        Ok(())
    };
    if trimmed.starts_with('(') {
        // Scan consecutive leading top-level `(...)` path groups so trailing `if (expr)` /
        // `if inlist(...)` parentheses are never mistaken for path specifications.
        let bytes = trimmed.as_bytes();
        let mut idx = 0usize;
        let mut last_path_end = 0usize;
        while idx < bytes.len() {
            while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if idx >= bytes.len() || bytes[idx] != b'(' {
                break;
            }
            let mut depth = 0i32;
            let mut closed = false;
            while idx < bytes.len() {
                match bytes[idx] {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            idx += 1;
                            last_path_end = idx;
                            closed = true;
                            break;
                        }
                    }
                    _ => {}
                }
                idx += 1;
            }
            if !closed {
                return Err(SessionError::runtime(198, "unbalanced parentheses in sem"));
            }
        }
        let paths_text = trimmed[..last_path_end].trim().to_string();
        let tail = trimmed[last_path_end..].trim();
        check_bare_w(tail)?;
        let (tail_no_w, weight_spec) = extract_weight_clause(tail)?;
        let (rem, if_expr, in_range) = extract_if_in(&tail_no_w)?;
        if !rem.trim().is_empty() {
            if rem.contains("<-") || rem.contains("->") {
                return Err(SessionError::not_implemented(
                    "sem mixing parenthesized and unparenthesized paths",
                ));
            }
            return Err(SessionError::runtime(
                198,
                format!("invalid sem syntax: unexpected `{}`", rem.trim()),
            ));
        }
        Ok(ParsedMainClauses {
            paths_text,
            weight_spec,
            if_expr,
            in_range,
        })
    } else {
        check_bare_w(trimmed)?;
        let (no_w, weight_spec) = extract_weight_clause(trimmed)?;
        let (paths_text, if_expr, in_range) = extract_if_in(&no_w)?;
        Ok(ParsedMainClauses {
            paths_text,
            weight_spec,
            if_expr,
            in_range,
        })
    }
}

fn parse_sem_options(opts_raw: &str) -> Result<SemOptions, SessionError> {
    let mut opts = SemOptions {
        method: SemMethod::Ml,
        allmissing: false,
        vce: None,
        nocapslatent: false,
        latent_vars: Vec::new(),
        noconstant: false,
        nomeans: false,
        xconditional: false,
        noxconditional: false,
        standardized: false,
        level: None,
        max_iter: 300,
        noheader: false,
        notable: false,
        coeflegend: false,
        struct_ops: Vec::new(),
        mean_specs: Vec::new(),
    };

    for tok in split_option_tokens(opts_raw) {
        let lower = tok.name.to_ascii_lowercase();
        if abbrev(&lower, "method", 4) {
            let arg = tok
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option method() requires an argument"))?
                .trim()
                .to_ascii_lowercase();
            match arg.as_str() {
                "ml" => opts.method = SemMethod::Ml,
                "mlmv" => opts.method = SemMethod::Mlmv,
                _ => return Err(SessionError::not_implemented(format!("sem method({arg})"))),
            }
        } else if lower == "allmissing" && tok.arg.is_none() {
            opts.allmissing = true;
        } else if lower == "vce" {
            if opts.vce.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option vce() may not be specified more than once",
                ));
            }
            let arg = tok
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option vce() requires an argument"))?;
            let parts: Vec<&str> = arg.split_whitespace().collect();
            let first_raw = parts.first().copied().unwrap_or("");
            let first = first_raw.to_ascii_lowercase();
            if first == "sbentler" {
                if first_raw != "sbentler" || parts.len() != 1 {
                    return Err(SessionError::runtime(198, format!("invalid vce({arg})")));
                }
                opts.vce = Some(SemVce::Sbentler);
            } else if matches!(
                first.as_str(),
                "eim" | "opg" | "bootstrap" | "bs" | "jackknife" | "jknife"
            ) {
                return Err(SessionError::not_implemented(format!(
                    "sem with vce({first})"
                )));
            } else {
                let parsed_vce = parse_vce(arg)?;
                opts.vce = Some(match parsed_vce {
                    VceSpec::Oim => SemVce::Oim,
                    VceSpec::Robust => SemVce::Robust,
                    VceSpec::Cluster(cv) => SemVce::Cluster(cv),
                    other => {
                        return Err(SessionError::not_implemented(format!(
                            "sem with vce({})",
                            other.stata_name()
                        )));
                    }
                });
            }
        } else if abbrev(&lower, "nocapslatent", 6) && tok.arg.is_none() {
            opts.nocapslatent = true;
        } else if abbrev(&lower, "latent", 3) {
            let arg = tok.arg.as_deref().ok_or_else(|| {
                SessionError::runtime(198, "option latent() requires parentheses")
            })?;
            for name in arg.split_whitespace() {
                if !is_valid_stata_ident(name) {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid latent variable name `{name}`"),
                    ));
                }
                if !opts.latent_vars.iter().any(|l| l == name) {
                    opts.latent_vars.push(name.to_string());
                }
            }
        } else if abbrev(&tok.name, "noconstant", 5) && tok.arg.is_none() {
            if opts.noconstant {
                return Err(SessionError::runtime(
                    198,
                    "option noconstant may not be specified more than once",
                ));
            }
            opts.noconstant = true;
        } else if abbrev(&tok.name, "nomeans", 6) && tok.arg.is_none() {
            if opts.nomeans {
                return Err(SessionError::runtime(
                    198,
                    "option nomeans may not be specified more than once",
                ));
            }
            opts.nomeans = true;
        } else if abbrev(&tok.name, "xconditional", 5) && tok.arg.is_none() {
            if opts.xconditional {
                return Err(SessionError::runtime(
                    198,
                    "option xconditional may not be specified more than once",
                ));
            }
            opts.xconditional = true;
        } else if abbrev(&tok.name, "noxconditional", 7) && tok.arg.is_none() {
            if opts.noxconditional {
                return Err(SessionError::runtime(
                    198,
                    "option noxconditional may not be specified more than once",
                ));
            }
            opts.noxconditional = true;
        } else if abbrev(&tok.name, "standardized", 5) && tok.arg.is_none() {
            if opts.standardized {
                return Err(SessionError::runtime(
                    198,
                    "option standardized may not be specified more than once",
                ));
            }
            opts.standardized = true;
        } else if abbrev(&lower, "level", 1) {
            opts.level = Some(parse_level_option(tok.arg.as_deref())?);
        } else if abbrev(&lower, "iterate", 4) {
            opts.max_iter = parse_iterate(tok.arg.as_deref())?;
        } else if abbrev(&lower, "noheader", 6) && tok.arg.is_none() {
            opts.noheader = true;
        } else if abbrev(&lower, "notable", 5) && tok.arg.is_none() {
            opts.notable = true;
        } else if abbrev(&lower, "coeflegend", 5) && tok.arg.is_none() {
            opts.coeflegend = true;
        } else if matches!(lower.as_str(), "nolog" | "log" | "difficult" | "capslatent")
            && tok.arg.is_none()
        {
            // Accepted solver/display flags.
        } else if abbrev(&lower, "technique", 4) {
            let arg = tok.arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            if arg != "nr" {
                return Err(SessionError::not_implemented(format!(
                    "sem technique({arg})"
                )));
            }
        } else if abbrev(&lower, "covariance", 3) && !lower.starts_with("covs") {
            let arg = tok
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option cov() requires an argument"))?;
            parse_cov_option(arg, &mut opts.struct_ops)?;
        } else if abbrev(&lower, "variance", 3) {
            let arg = tok
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option var() requires an argument"))?;
            parse_var_option(arg, &mut opts.struct_ops)?;
        } else if matches!(lower.as_str(), "mean" | "means") {
            let arg = tok
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option mean() requires an argument"))?;
            parse_mean_option(arg, &mut opts.mean_specs)?;
        } else if abbrev(&lower, "covstructure", 6) {
            let arg = tok.arg.as_deref().ok_or_else(|| {
                SessionError::runtime(198, "option covstructure() requires an argument")
            })?;
            parse_covstructure_option(arg, &mut opts.struct_ops)?;
        } else if matches!(
            lower.as_str(),
            "from"
                | "svalues"
                | "reliability"
                | "satopts"
                | "baseopts"
                | "select"
                | "noestimate"
                | "nm1"
                | "nocnsreport"
                | "cformat"
                | "sformat"
                | "pformat"
        ) || abbrev(&lower, "group", 2)
            || abbrev(&lower, "constraints", 4)
            || abbrev(&lower, "ginvariant", 4)
            || abbrev(&lower, "tolerance", 3)
            || abbrev(&lower, "ltolerance", 4)
            || abbrev(&lower, "nrtolerance", 5)
        {
            return Err(SessionError::not_implemented(format!(
                "sem option {}",
                tok.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&tok.name));
        }
    }
    if opts.standardized && opts.coeflegend {
        return Err(SessionError::runtime(
            198,
            "options standardized and coeflegend may not be combined",
        ));
    }
    if opts.xconditional && opts.noxconditional {
        return Err(SessionError::runtime(
            198,
            "options xconditional and noxconditional may not be combined",
        ));
    }
    Ok(opts)
}

fn parse_constraint_token(raw: &str) -> Result<(String, ParamConstraint), SessionError> {
    let Some((lhs, rhs)) = raw.split_once('@') else {
        return Ok((raw.trim().to_string(), ParamConstraint::Free));
    };
    let (name, rhs) = (lhs.trim(), rhs.trim());
    if name.is_empty() || rhs.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("invalid @ constraint `{raw}`"),
        ));
    }
    // Only finite numeric literals are fixed values; identifiers like `@inf` and `@nan` are
    // symbolic equality constraint labels in Stata.
    let c = if let Ok(v) = rhs.parse::<f64>()
        && v.is_finite()
    {
        ParamConstraint::Fixed(v)
    } else if rhs
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && rhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        ParamConstraint::Named(rhs.to_string())
    } else {
        return Err(SessionError::runtime(
            198,
            format!("invalid @ constraint `{raw}`"),
        ));
    };
    Ok((name.to_string(), c))
}

fn parse_cov_option(arg: &str, out: &mut Vec<StructOp>) -> Result<(), SessionError> {
    let mut any = false;
    for tok in arg.split_whitespace() {
        any = true;
        let (pair_part, cns) = parse_constraint_token(tok)?;
        let Some((lhs, rhs)) = pair_part.split_once('*') else {
            return Err(SessionError::runtime(
                198,
                format!("invalid cov() specification `{tok}`"),
            ));
        };
        let (lhs, rhs) = (lhs.trim(), rhs.trim());
        if lhs.is_empty() || rhs.is_empty() {
            return Err(SessionError::runtime(
                198,
                format!("invalid cov() specification `{tok}`"),
            ));
        }
        out.push(StructOp::CovPair(lhs.to_string(), rhs.to_string(), cns));
    }
    if !any {
        return Err(SessionError::runtime(
            198,
            "option cov() requires an argument",
        ));
    }
    Ok(())
}

fn parse_var_option(arg: &str, out: &mut Vec<StructOp>) -> Result<(), SessionError> {
    let mut any = false;
    for tok in arg.split_whitespace() {
        any = true;
        let (var_part, cns) = parse_constraint_token(tok)?;
        out.push(StructOp::Var(var_part, cns));
    }
    if !any {
        return Err(SessionError::runtime(
            198,
            "option var() requires an argument",
        ));
    }
    Ok(())
}

fn parse_mean_option(
    arg: &str,
    out: &mut Vec<(String, ParamConstraint)>,
) -> Result<(), SessionError> {
    let mut any = false;
    for tok in arg.split_whitespace() {
        any = true;
        let (var_part, cns) = parse_constraint_token(tok)?;
        out.push((var_part, cns));
    }
    if !any {
        return Err(SessionError::runtime(
            198,
            "option mean() requires an argument",
        ));
    }
    Ok(())
}

fn parse_covstructure_option(arg: &str, out: &mut Vec<StructOp>) -> Result<(), SessionError> {
    let Some((target, kind)) = arg.split_once(',') else {
        return Err(SessionError::runtime(
            198,
            format!("invalid covstructure({arg})"),
        ));
    };
    let (target_t, kind_t) = (target.trim(), kind.trim());
    let target_l = target_t.to_ascii_lowercase();
    let cov_target = match target_t {
        "e._OEn" | "e._oen" => CovStructTarget::ObsEndogErr,
        "e._LEn" | "e._len" => CovStructTarget::LatEndogErr,
        "e._En" | "e._en" => CovStructTarget::AllEndogErr,
        "_OEx" | "_oex" => CovStructTarget::ObsExog,
        "_LEx" | "_lex" => CovStructTarget::LatExog,
        "_Ex" | "_ex" => CovStructTarget::AllExog,
        _ if matches!(
            target_l.as_str(),
            "e._oen" | "e._len" | "e._en" | "_oex" | "_lex" | "_ex"
        ) =>
        {
            return Err(SessionError::runtime(
                111,
                format!("variable {target_t} not found"),
            ));
        }
        _ => {
            return Err(SessionError::not_implemented(format!(
                "sem covstructure({arg})"
            )));
        }
    };
    if kind_t.chars().any(|c| c.is_ascii_uppercase()) {
        return Err(SessionError::runtime(
            198,
            format!("invalid covstructure(..., {kind_t})"),
        ));
    }
    if abbrev(kind_t, "unstructured", 3) {
        out.push(StructOp::CovStructure {
            target: cov_target,
            unstructured: true,
        });
    } else if abbrev(kind_t, "diagonal", 4) {
        out.push(StructOp::CovStructure {
            target: cov_target,
            unstructured: false,
        });
    } else {
        return Err(SessionError::not_implemented(format!(
            "sem covstructure(..., {kind_t})"
        )));
    }
    Ok(())
}

fn split_error_prefix(s: &str) -> (bool, &str) {
    if let Some(rest) = s.strip_prefix("e.").or_else(|| s.strip_prefix("E.")) {
        (true, rest)
    } else {
        (false, s)
    }
}

fn is_valid_stata_ident(s: &str) -> bool {
    !s.is_empty()
        && s != "_cons"
        && s.chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_latent_name(name: &str, opts: &SemOptions) -> bool {
    opts.latent_vars.iter().any(|l| l == name)
        || (!opts.nocapslatent && name.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
}

fn resolve_sem_var_token(
    session: &StataSession,
    raw: &str,
    opts: &SemOptions,
) -> Result<Vec<(String, bool)>, SessionError> {
    // Stata `sem` accepts continuous `c.var` notation on observed and latent variables.
    let raw = raw
        .strip_prefix("c.")
        .or_else(|| raw.strip_prefix("C."))
        .unwrap_or(raw);
    if raw.contains('#') || raw.contains('.') || raw.starts_with("i(") {
        return Err(SessionError::runtime(
            101,
            "factor variables and time-series operators not allowed",
        ));
    }
    if !raw.contains(['*', '?', '~', '-']) && is_latent_name(raw, opts) {
        if !is_valid_stata_ident(raw) {
            return Err(SessionError::runtime(
                198,
                format!("invalid latent variable name `{raw}`"),
            ));
        }
        return Ok(vec![(raw.to_string(), true)]);
    }
    let expanded = if raw.contains(['*', '?', '~', '-']) {
        expand_varlist(
            session,
            raw,
            VarlistRules {
                ts: false,
                fv: false,
            },
        )?
    } else {
        vec![resolve_var_abbrev(session, raw)?]
    };
    Ok(expanded
        .into_iter()
        .map(|v| {
            let is_lat = is_latent_name(&v, opts);
            (v, is_lat)
        })
        .collect())
}

#[allow(clippy::too_many_lines)]
fn parse_sem_paths(
    session: &StataSession,
    paths_text: &str,
    opts: &SemOptions,
) -> Result<ParsedSemPaths, SessionError> {
    let mut chunks: Vec<String> = Vec::new();
    let trimmed = paths_text.trim();
    if trimmed.contains('(') {
        let (mut depth, mut start) = (0i32, 0usize);
        let mut outside = String::new();
        for (i, ch) in trimmed.char_indices() {
            match ch {
                '(' => {
                    if depth == 0 {
                        if !outside.trim().is_empty() {
                            return Err(SessionError::runtime(
                                198,
                                format!("invalid sem path token `{}`", outside.trim()),
                            ));
                        }
                        outside.clear();
                        start = i + 1;
                    }
                    depth += 1;
                }
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        chunks.push(trimmed[start..i].trim().to_string());
                    }
                }
                _ if depth == 0 => outside.push(ch),
                _ => {}
            }
        }
        if !outside.trim().is_empty() {
            return Err(SessionError::runtime(
                198,
                format!("invalid sem path token `{}`", outside.trim()),
            ));
        }
    } else if !trimmed.is_empty() {
        chunks.push(trimmed.to_string());
    }
    if chunks.is_empty() {
        return Err(SessionError::runtime(198, "path specification required"));
    }

    let mut first_seen: Vec<String> = Vec::new();
    let mut latent_set: BTreeSet<String> = BTreeSet::new();
    let mut target_set: BTreeSet<String> = BTreeSet::new();
    let mut source_set: BTreeSet<String> = BTreeSet::new();
    let mut eq_map: HashMap<String, SemEquationSpec> = HashMap::new();
    let mut record_seen = |v: &str, is_lat: bool| {
        if !first_seen.iter().any(|x| x == v) {
            first_seen.push(v.to_string());
        }
        if is_lat {
            latent_set.insert(v.to_string());
        }
    };

    for chunk in chunks {
        let (path_body, path_opts_raw) = split_options(&chunk);
        if path_body.contains('(') || path_body.contains(')') {
            return Err(SessionError::not_implemented(
                "sem grouped path specification",
            ));
        }
        let mut path_nocons = false;
        for pt in split_option_tokens(path_opts_raw) {
            if abbrev(&pt.name.to_ascii_lowercase(), "noconstant", 5) && pt.arg.is_none() {
                path_nocons = true;
            } else {
                return Err(SessionError::not_implemented(format!(
                    "sem path option {}",
                    pt.name
                )));
            }
        }
        let n_left = path_body.matches("<-").count();
        let n_right = path_body.matches("->").count();
        if (n_left + n_right) != 1 {
            return Err(SessionError::runtime(
                198,
                format!("invalid path specification `{chunk}`"),
            ));
        }
        let is_left_arrow = n_left == 1;
        let (targets_raw, sources_raw) = if let Some((l, r)) = path_body.split_once("<-") {
            (l, r)
        } else {
            let (l, r) = path_body.split_once("->").expect("checked");
            (r, l)
        };
        let target_toks: Vec<&str> = targets_raw.split_whitespace().collect();
        let source_toks: Vec<&str> = sources_raw.split_whitespace().collect();
        if target_toks.is_empty() {
            return Err(SessionError::runtime(
                198,
                format!("target variable required in `{chunk}`"),
            ));
        }
        let mut targets: Vec<(String, bool, ParamConstraint)> = Vec::new();
        for t in &target_toks {
            let (name_raw, cns) = parse_constraint_token(t)?;
            for (v, is_lat) in resolve_sem_var_token(session, &name_raw, opts)? {
                targets.push((v, is_lat, cns.clone()));
            }
        }
        let mut parsed_sources: Vec<(String, bool, ParamConstraint)> = Vec::new();
        let mut cons_cns: Option<ParamConstraint> = None;
        for s in &source_toks {
            let (name_raw, cns) = parse_constraint_token(s)?;
            if name_raw == "_cons" {
                cons_cns = Some(cns);
            } else {
                for (v, is_lat) in resolve_sem_var_token(session, &name_raw, opts)? {
                    parsed_sources.push((v, is_lat, cns.clone()));
                }
            }
        }
        // Record exact left-to-right textual appearance order across all paths (Stata's
        // canonical ordering rule for e(oyvars), e(lyvars), e(oxvars), e(lxvars), and columns).
        if is_left_arrow {
            for (tgt, is_lat, _) in &targets {
                record_seen(tgt, *is_lat);
            }
            for (src, is_lat, _) in &parsed_sources {
                record_seen(src, *is_lat);
            }
        } else {
            for (src, is_lat, _) in &parsed_sources {
                record_seen(src, *is_lat);
            }
            for (tgt, is_lat, _) in &targets {
                record_seen(tgt, *is_lat);
            }
        }

        for (tgt, tgt_lat, tgt_cns) in targets {
            target_set.insert(tgt.clone());
            let eq = eq_map
                .entry(tgt.clone())
                .or_insert_with(|| SemEquationSpec {
                    target: tgt.clone(),
                    endog_idx: 0,
                    is_latent: tgt_lat,
                    sources: Vec::new(),
                    cons_override: None,
                });
            // Explicit `_cons` wins over `nocons` on the same path (and target-side `@` overrides
            // source-side `@` on explicit `_cons`, matching Stata 19.5); a later path with `nocons`
            // and no explicit `_cons` overrides an earlier explicit `_cons`.
            if let Some(ref cc) = cons_cns {
                let eff_cons = if !matches!(tgt_cns, ParamConstraint::Free) {
                    tgt_cns.clone()
                } else {
                    cc.clone()
                };
                eq.cons_override = Some(eff_cons);
            } else if path_nocons {
                eq.cons_override = Some(ParamConstraint::Fixed(0.0));
            }
            for (src, _, src_cns) in &parsed_sources {
                if src == &tgt {
                    return Err(SessionError::runtime(
                        198,
                        format!("self-loop path `{tgt} <- {tgt}` not allowed"),
                    ));
                }
                source_set.insert(src.clone());
                // Target-side `@` constraint takes precedence over source-side `@` constraint
                // (matching Stata 19.5 on both `(F1 -> x1@1 x2)` and `(F1@2 -> x1@1 x2)`).
                let eff_cns = if !matches!(tgt_cns, ParamConstraint::Free) {
                    tgt_cns.clone()
                } else {
                    src_cns.clone()
                };
                if let Some((_, existing_cns)) = eq.sources.iter_mut().find(|(v, _)| v == src) {
                    *existing_cns = eff_cns;
                } else {
                    eq.sources.push((src.clone(), eff_cns));
                }
            }
        }
    }

    // Verify every variable explicitly declared in `latent(...)` appears in the path model.
    for lv in &opts.latent_vars {
        if !latent_set.contains(lv) {
            return Err(SessionError::runtime(
                198,
                format!("latent variable {lv} not found in model"),
            ));
        }
    }

    let oyvars: Vec<String> = first_seen
        .iter()
        .filter(|v| !latent_set.contains(*v) && target_set.contains(*v))
        .cloned()
        .collect();
    let lyvars: Vec<String> = first_seen
        .iter()
        .filter(|v| latent_set.contains(*v) && target_set.contains(*v))
        .cloned()
        .collect();
    let oxvars: Vec<String> = first_seen
        .iter()
        .filter(|v| !latent_set.contains(*v) && !target_set.contains(*v))
        .cloned()
        .collect();
    let lxvars: Vec<String> = first_seen
        .iter()
        .filter(|v| latent_set.contains(*v) && !target_set.contains(*v))
        .cloned()
        .collect();

    // Every latent variable must have a directed path reaching at least one observed endogenous
    // variable in `oyvars` (catching both sinks and disconnected latent cycles); Stata 19.5 fails
    // with r(503) otherwise.
    if oyvars.is_empty() {
        return Err(SessionError::runtime(
            503,
            "conformability error: no observed endogenous variables in model",
        ));
    }
    let mut can_reach_oy: BTreeSet<&str> = oyvars.iter().map(String::as_str).collect();
    let mut reach_queue: std::collections::VecDeque<&str> =
        oyvars.iter().map(String::as_str).collect();
    while let Some(node) = reach_queue.pop_front() {
        if let Some(eq) = eq_map.get(node) {
            for (src, _) in &eq.sources {
                if can_reach_oy.insert(src.as_str()) {
                    reach_queue.push_back(src.as_str());
                }
            }
        }
    }
    for lv in lyvars.iter().chain(lxvars.iter()) {
        if !can_reach_oy.contains(lv.as_str()) {
            return Err(SessionError::runtime(
                503,
                format!(
                    "conformability error: latent variable {lv} does not reach any observed endogenous variable"
                ),
            ));
        }
    }

    let obs_ivars: Vec<String> = oyvars
        .iter()
        .filter(|v| source_set.contains(*v))
        .cloned()
        .collect();
    let mut ivars: Vec<String> = lyvars
        .iter()
        .filter(|v| source_set.contains(*v))
        .cloned()
        .collect();
    ivars.extend(obs_ivars.iter().cloned());

    // Measurement variables (`e(mvars)`): observed endogenous leaves whose predictors are all
    // latent variables.
    let mvars: Vec<String> = oyvars
        .iter()
        .filter(|y| {
            !source_set.contains(*y)
                && eq_map.get(*y).is_some_and(|eq| {
                    !eq.sources.is_empty()
                        && eq.sources.iter().all(|(src, _)| latent_set.contains(src))
                })
        })
        .cloned()
        .collect();
    let mvar_set: BTreeSet<&str> = mvars.iter().map(String::as_str).collect();

    let p_o = oyvars.len();
    let sort_sources = |eq: &mut SemEquationSpec| {
        eq.sources.sort_by_key(|(src, _)| {
            if let Some(sy) = oyvars.iter().position(|v| v == src) {
                (0usize, sy)
            } else if let Some(sly) = lyvars.iter().position(|v| v == src) {
                (1usize, sly)
            } else if let Some(sx) = oxvars.iter().position(|v| v == src) {
                (2usize, sx)
            } else {
                let slx = lxvars.iter().position(|v| v == src).expect("in lxvars");
                (3usize, slx)
            }
        });
    };

    // Canonical Stata 19.5 equation display/stripe order:
    // 1. Structural observed equations (`oyvars` not in `mvars`, in `oyvars` order)
    // 2. Structural latent equations (`lyvars`, in `lyvars` order)
    // 3. Measurement equations (`oyvars` in `mvars`, in `oyvars` order)
    let mut eqs = Vec::with_capacity(p_o + lyvars.len());
    for (idx, y) in oyvars.iter().enumerate() {
        if !mvar_set.contains(y.as_str()) {
            let mut eq = eq_map.remove(y).expect("present");
            eq.endog_idx = idx;
            sort_sources(&mut eq);
            eqs.push(eq);
        }
    }
    for (idx, y) in lyvars.iter().enumerate() {
        let mut eq = eq_map.remove(y).expect("present");
        eq.endog_idx = p_o + idx;
        sort_sources(&mut eq);
        eqs.push(eq);
    }
    for (idx, y) in oyvars.iter().enumerate() {
        if mvar_set.contains(y.as_str()) {
            let mut eq = eq_map.remove(y).expect("present");
            eq.endog_idx = idx;
            sort_sources(&mut eq);
            eqs.push(eq);
        }
    }

    Ok(ParsedSemPaths {
        oyvars,
        lyvars,
        oxvars,
        lxvars,
        ivars,
        obs_ivars,
        mvars,
        eqs,
    })
}

/// Apply Stata 19.5's automatic `@1` scaling constraint to each unconstrained latent variable:
/// - Skips auto-`@1` for `L` if `var(L)` / `var(e.L)` has a nonzero fixed numeric constraint or a
///   multi-use symbolic `@label` (occurring >= 2 times across active model parameters), or if any
///   outgoing path from `L` has a nonzero fixed numeric constraint.
/// - Otherwise finds the first non-`@0` outgoing path from `L` (scanning `oyvars` in `oyvars`
///   order, then `lyvars` in `lyvars` order): if that first path is `Free`, constrains it to `@1`;
///   if it already carries a symbolic `@label`, leaves it untouched without falling through.
fn apply_latent_auto_constraints(
    parsed: &mut ParsedSemPaths,
    resolved: &ResolvedStructure,
    opts: &SemOptions,
) {
    let (p_o, q_o) = (parsed.oyvars.len(), parsed.oxvars.len());
    let mut named_counts: HashMap<String, usize> = HashMap::new();
    let mut count_cns = |cns: &ParamConstraint| {
        if let ParamConstraint::Named(lbl) = cns {
            *named_counts.entry(lbl.clone()).or_insert(0) += 1;
        }
    };
    for eq in &parsed.eqs {
        for (_, cns) in &eq.sources {
            count_cns(cns);
        }
        if !opts.nomeans {
            if !eq.is_latent {
                if let Some(ref cc) = eq.cons_override {
                    count_cns(cc);
                }
            } else if let Some(ref cc) = eq.cons_override
                && !matches!(cc, ParamConstraint::Fixed(v) if *v == 0.0)
            {
                count_cns(cc);
            }
        }
    }
    if !opts.nomeans {
        if resolved.noxconditional {
            for cns in resolved.exog_mean.iter().take(q_o) {
                count_cns(cns);
            }
        }
        for (l, &explicit) in resolved.lx_mean_explicit.iter().enumerate() {
            if explicit {
                count_cns(&resolved.exog_mean[q_o + l]);
            }
        }
    }
    for cns in &resolved.err_var {
        count_cns(cns);
    }
    for (_, _, cns) in &resolved.err_cov {
        count_cns(cns);
    }
    for (k, cns) in resolved.exog_var.iter().enumerate() {
        if k >= q_o || resolved.noxconditional {
            count_cns(cns);
        }
    }
    for &(a, b, ref cns) in &resolved.exog_cov {
        if resolved.noxconditional || a >= q_o || b >= q_o {
            count_cns(cns);
        }
    }

    let var_releases_anchor = |cns: &ParamConstraint| match cns {
        ParamConstraint::Free => false,
        ParamConstraint::Fixed(_) => true,
        ParamConstraint::Named(lbl) => named_counts.get(lbl).copied().unwrap_or(0) >= 2,
    };

    let latent_entries: Vec<(String, bool)> = parsed
        .lyvars
        .iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name.clone(),
                var_releases_anchor(&resolved.err_var[p_o + i]),
            )
        })
        .chain(parsed.lxvars.iter().enumerate().map(|(i, name)| {
            (
                name.clone(),
                var_releases_anchor(&resolved.exog_var[q_o + i]),
            )
        }))
        .collect();

    for (lv, var_constrained) in latent_entries {
        if var_constrained {
            continue;
        }
        let fixed_path_constrained = parsed.eqs.iter().any(|eq| {
            eq.sources.iter().any(|(src, cns)| {
                src == &lv && matches!(cns, ParamConstraint::Fixed(v) if *v != 0.0)
            })
        });
        if fixed_path_constrained {
            continue;
        }
        // Scan `oyvars` in `oyvars` order first, then `lyvars` in `lyvars` order, stopping at the
        // first non-`@0` outgoing path.
        for target_name in parsed.oyvars.iter().chain(parsed.lyvars.iter()) {
            if let Some(eq) = parsed.eqs.iter_mut().find(|e| &e.target == target_name)
                && let Some((_, cns)) = eq.sources.iter_mut().find(|(s, _)| s == &lv)
            {
                if matches!(cns, ParamConstraint::Fixed(v) if *v == 0.0) {
                    continue;
                }
                if matches!(cns, ParamConstraint::Free) {
                    *cns = ParamConstraint::Fixed(1.0);
                }
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn resolve_model_structure(
    session: &StataSession,
    oyvars: &[String],
    lyvars: &[String],
    oxvars: &[String],
    lxvars: &[String],
    opts: &SemOptions,
    vce: &SemVce,
    force_noxconditional: bool,
) -> Result<ResolvedStructure, SessionError> {
    let (p_o, p_l, q_o, q_l) = (oyvars.len(), lyvars.len(), oxvars.len(), lxvars.len());
    let (p, q) = (p_o + p_l, q_o + q_l);
    let has_latents = p_l > 0 || q_l > 0;

    let find_endog = |raw: &str| -> Result<usize, SessionError> {
        let bare = raw
            .trim()
            .strip_prefix("c.")
            .or_else(|| raw.trim().strip_prefix("C."))
            .unwrap_or(raw.trim());
        if let Some(i) = lyvars.iter().position(|y| y == bare) {
            return Ok(p_o + i);
        }
        if lxvars.iter().any(|x| x == bare) {
            return Err(SessionError::runtime(
                198,
                format!("endogenous variable {raw} not found"),
            ));
        }
        if is_latent_name(bare, opts) {
            return Err(SessionError::runtime(
                111,
                format!("variable {bare} not found"),
            ));
        }
        let resolved = resolve_var_abbrev(session, bare)?;
        oyvars.iter().position(|y| y == &resolved).ok_or_else(|| {
            SessionError::runtime(198, format!("endogenous variable {raw} not found"))
        })
    };
    let find_exog = |raw: &str| -> Result<usize, SessionError> {
        let (is_err, bare) = split_error_prefix(raw.trim());
        if is_err {
            return Err(SessionError::runtime(
                498,
                format!("error variable {raw} not allowed in exogenous specification"),
            ));
        }
        let bare = bare
            .strip_prefix("c.")
            .or_else(|| bare.strip_prefix("C."))
            .unwrap_or(bare);
        if let Some(i) = lxvars.iter().position(|x| x == bare) {
            return Ok(q_o + i);
        }
        if lyvars.iter().any(|y| y == bare) {
            return Err(SessionError::runtime(
                498,
                format!("option not allowed on endogenous variable {bare}"),
            ));
        }
        if is_latent_name(bare, opts) {
            return Err(SessionError::runtime(
                111,
                format!("variable {bare} not found"),
            ));
        }
        let resolved = resolve_var_abbrev(session, bare)?;
        if oyvars.iter().any(|y| y == &resolved) {
            return Err(SessionError::runtime(
                498,
                format!("option not allowed on endogenous variable {resolved}"),
            ));
        }
        oxvars
            .iter()
            .position(|x| x == &resolved)
            .ok_or_else(|| SessionError::runtime(198, format!("variable {resolved} not in model")))
    };

    let mut err_var = vec![ParamConstraint::Free; p];
    let mut err_cov: BTreeMap<(usize, usize), ParamConstraint> = BTreeMap::new();
    let mut exog_var = vec![ParamConstraint::Free; q];
    let mut exog_cov: BTreeMap<(usize, usize), ParamConstraint> = BTreeMap::new();
    for a in 0..q {
        for b in (a + 1)..q {
            exog_cov.insert((a, b), ParamConstraint::Free);
        }
    }
    let mut exog_mean = Vec::with_capacity(q);
    exog_mean.resize(q_o, ParamConstraint::Free);
    exog_mean.resize(q, ParamConstraint::Fixed(0.0));
    let mut lx_mean_explicit = vec![false; q_l];
    let mut ox_cov_explicit = false;
    let mut ox_mean_explicit = false;

    // Replay `var()`, `cov()`, and `covstructure()` strictly in written option order (last wins).
    for op in &opts.struct_ops {
        match op {
            StructOp::Var(raw, cns) => {
                let (is_err, bare) = split_error_prefix(raw.trim());
                if is_err {
                    let idx = find_endog(bare)?;
                    err_var[idx] = cns.clone();
                } else {
                    let idx = find_exog(bare)?;
                    exog_var[idx] = cns.clone();
                    if idx < q_o {
                        ox_cov_explicit = true;
                    }
                }
            }
            StructOp::CovPair(l_raw, r_raw, cns) => {
                let (l_err, l_var) = split_error_prefix(l_raw.trim());
                let (r_err, r_var) = split_error_prefix(r_raw.trim());
                match (l_err, r_err) {
                    (true, true) => {
                        let (i1, i2) = (find_endog(l_var)?, find_endog(r_var)?);
                        if i1 == i2 {
                            err_var[i1] = cns.clone();
                        } else {
                            let key = if i1 < i2 { (i1, i2) } else { (i2, i1) };
                            if matches!(cns, ParamConstraint::Fixed(v) if *v == 0.0) {
                                err_cov.remove(&key);
                            } else {
                                err_cov.insert(key, cns.clone());
                            }
                        }
                    }
                    (false, false) => {
                        let (i1, i2) = (find_exog(l_var)?, find_exog(r_var)?);
                        if i1 < q_o && i2 < q_o {
                            ox_cov_explicit = true;
                        }
                        if i1 == i2 {
                            exog_var[i1] = cns.clone();
                        } else {
                            let key = if i1 < i2 { (i1, i2) } else { (i2, i1) };
                            if matches!(cns, ParamConstraint::Fixed(v) if *v == 0.0) {
                                exog_cov.remove(&key);
                            } else {
                                exog_cov.insert(key, cns.clone());
                            }
                        }
                    }
                    _ => {
                        return Err(SessionError::runtime(
                            498,
                            format!(
                                "covariance between error and exogenous variable ({l_raw}*{r_raw}) not allowed"
                            ),
                        ));
                    }
                }
            }
            StructOp::CovStructure {
                target,
                unstructured,
            } => match target {
                CovStructTarget::ObsEndogErr => {
                    err_var[..p_o].fill(ParamConstraint::Free);
                    for i in 0..p_o {
                        for j in (i + 1)..p_o {
                            if *unstructured {
                                err_cov.insert((i, j), ParamConstraint::Free);
                            } else {
                                err_cov.remove(&(i, j));
                            }
                        }
                    }
                }
                CovStructTarget::LatEndogErr => {
                    err_var[p_o..p].fill(ParamConstraint::Free);
                    for i in p_o..p {
                        for j in (i + 1)..p {
                            if *unstructured {
                                err_cov.insert((i, j), ParamConstraint::Free);
                            } else {
                                err_cov.remove(&(i, j));
                            }
                        }
                    }
                }
                CovStructTarget::AllEndogErr => {
                    err_var.fill(ParamConstraint::Free);
                    if *unstructured {
                        for i in 0..p {
                            for j in (i + 1)..p {
                                err_cov.insert((i, j), ParamConstraint::Free);
                            }
                        }
                    } else {
                        err_cov.clear();
                    }
                }
                CovStructTarget::ObsExog => {
                    exog_var[..q_o].fill(ParamConstraint::Free);
                    for a in 0..q_o {
                        for b in (a + 1)..q_o {
                            if *unstructured {
                                exog_cov.insert((a, b), ParamConstraint::Free);
                            } else {
                                exog_cov.remove(&(a, b));
                            }
                        }
                    }
                    ox_cov_explicit = !*unstructured;
                }
                CovStructTarget::LatExog => {
                    exog_var[q_o..q].fill(ParamConstraint::Free);
                    for a in q_o..q {
                        for b in (a + 1)..q {
                            if *unstructured {
                                exog_cov.insert((a, b), ParamConstraint::Free);
                            } else {
                                exog_cov.remove(&(a, b));
                            }
                        }
                    }
                }
                CovStructTarget::AllExog => {
                    exog_var.fill(ParamConstraint::Free);
                    if *unstructured {
                        for a in 0..q {
                            for b in (a + 1)..q {
                                exog_cov.insert((a, b), ParamConstraint::Free);
                            }
                        }
                        ox_cov_explicit = false;
                    } else {
                        exog_cov.clear();
                        ox_cov_explicit = true;
                    }
                }
            },
        }
    }

    // Always validate `mean()` variable names even under `nomeans`, matching Stata 19.5.
    for (raw, cns) in &opts.mean_specs {
        let idx = find_exog(raw)?;
        if !opts.nomeans {
            exog_mean[idx] = cns.clone();
            if idx < q_o {
                ox_mean_explicit = true;
            } else {
                lx_mean_explicit[idx - q_o] =
                    !matches!(cns, ParamConstraint::Fixed(v) if *v == 0.0);
            }
        }
    }

    // Feasibility checks on final fixed variances after option-order resolution.
    for cns in &err_var {
        if let ParamConstraint::Fixed(v) = *cns
            && (v < 0.0 || (v == 0.0 && !has_latents))
        {
            return Err(SessionError::runtime(
                1400,
                "initial values not feasible: fixed error variance must be positive",
            ));
        }
    }
    let noxconditional = q_o > 0
        && (force_noxconditional
            || opts.noxconditional
            || matches!(vce, SemVce::Sbentler)
            || ox_cov_explicit
            || ox_mean_explicit);
    for (k, cns) in exog_var.iter().enumerate() {
        let active = if k < q_o { noxconditional } else { true };
        if active && let ParamConstraint::Fixed(v) = *cns {
            if v < 0.0 {
                return Err(SessionError::runtime(
                    1400,
                    "initial values not feasible: fixed variance must be positive",
                ));
            }
            if v == 0.0 && k < q_o {
                return Err(SessionError::runtime(
                    430,
                    "fixed exogenous variance of 0; convergence not achieved",
                ));
            }
        }
    }

    // When a variable's variance or error variance is fixed to `@0`, Stata 19.5 automatically
    // omits any *free* covariance pairing involving that variable and fails with `r(430)` if a
    // nonzero fixed or symbolic covariance was requested.
    let is_fixed_zero =
        |cns: &ParamConstraint| matches!(cns, ParamConstraint::Fixed(v) if *v == 0.0);
    let mut err_cov_clean = Vec::with_capacity(err_cov.len());
    for ((i, j), cns) in err_cov {
        if is_fixed_zero(&err_var[i]) || is_fixed_zero(&err_var[j]) {
            match cns {
                ParamConstraint::Free | ParamConstraint::Fixed(0.0) => continue,
                _ => {
                    return Err(SessionError::runtime(
                        430,
                        "covariance with zero-variance error cannot be nonzero; convergence not achieved",
                    ));
                }
            }
        }
        err_cov_clean.push((i, j, cns));
    }
    let mut exog_cov_clean = Vec::with_capacity(exog_cov.len());
    for ((a, b), cns) in exog_cov {
        let pair_active = noxconditional || a >= q_o || b >= q_o;
        if pair_active && (is_fixed_zero(&exog_var[a]) || is_fixed_zero(&exog_var[b])) {
            match cns {
                ParamConstraint::Free | ParamConstraint::Fixed(0.0) => continue,
                _ => {
                    return Err(SessionError::runtime(
                        430,
                        "covariance with zero-variance exogenous variable cannot be nonzero; convergence not achieved",
                    ));
                }
            }
        }
        exog_cov_clean.push((a, b, cns));
    }

    Ok(ResolvedStructure {
        err_var,
        err_cov: err_cov_clean,
        exog_var,
        exog_cov: exog_cov_clean,
        exog_mean,
        lx_mean_explicit,
        noxconditional,
    })
}

// ---------------------------------------------------------------------------------------------
// Parameter layout & constraint projection
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum ParamRole {
    Beta { eq: usize, src_y: usize },
    Gamma { eq: usize, src_x: usize },
    Intercept { eq: usize },
    ExogMean { x: usize },
    ErrVar { eq: usize },
    ExogVar { x: usize },
    ErrCov { i: usize, j: usize },
    ExogCov { i: usize, j: usize },
}

#[derive(Debug, Clone)]
enum SlotKind {
    Fixed(f64),
    Free(usize),
}

struct SemUnpacked {
    b_mat: Vec<f64>,
    g_mat: Vec<f64>,
    alpha: Vec<f64>,
    psi: Vec<f64>,
    mu_x: Vec<f64>,
    phi: Vec<f64>,
}

struct SemParamLayout {
    p: usize,
    p_o: usize,
    q: usize,
    q_o: usize,
    noxconditional: bool,
    free_err_var: Vec<bool>,
    free_exog_var: Vec<bool>,
    stripes: Vec<(String, String)>,
    roles: Vec<ParamRole>,
    slots: Vec<SlotKind>,
    n_free: usize,
}

impl SemParamLayout {
    fn has_latents(&self) -> bool {
        self.p > self.p_o || self.q > self.q_o
    }

    fn expand_params(&self, phi: &[f64]) -> Vec<f64> {
        self.slots
            .iter()
            .map(|s| match *s {
                SlotKind::Fixed(v) => v,
                SlotKind::Free(fi) => phi[fi],
            })
            .collect()
    }

    fn project_grad(&self, g_full: &[f64]) -> Vec<f64> {
        let mut g_free = vec![0.0; self.n_free];
        for (slot, &gf) in self.slots.iter().zip(g_full) {
            if let SlotKind::Free(fi) = *slot {
                g_free[fi] += gf;
            }
        }
        g_free
    }

    fn expand_vce(&self, v_free: &[f64]) -> Vec<f64> {
        let (k, nf) = (self.slots.len(), self.n_free);
        let mut v_full = vec![0.0; k * k];
        for a in 0..k {
            let SlotKind::Free(fa) = self.slots[a] else {
                continue;
            };
            for b in 0..k {
                let SlotKind::Free(fb) = self.slots[b] else {
                    continue;
                };
                v_full[a * k + b] = v_free[fa * nf + fb];
            }
        }
        symmetrize(&mut v_full, k);
        v_full
    }

    /// Canonical Stata 19.5 internal RAM-matrix order for `e(Cns)` row ordering and `@label`
    /// anchor elimination: `Beta (eq, src_y)` -> `Gamma (eq, src_x)` -> `Psi (min(i,j), max(i,j))`
    /// -> `Phi (min(i,j), max(i,j))` -> `alpha (eq)` -> `kappa (x)`.
    fn cns_order_key(role: ParamRole) -> (u8, usize, usize) {
        match role {
            ParamRole::Beta { eq, src_y } => (0, eq, src_y),
            ParamRole::Gamma { eq, src_x } => (1, eq, src_x),
            ParamRole::ErrVar { eq } => (2, eq, eq),
            ParamRole::ErrCov { i, j } => (2, i.min(j), i.max(j)),
            ParamRole::ExogVar { x } => (3, x, x),
            ParamRole::ExogCov { i, j } => (3, i.min(j), i.max(j)),
            ParamRole::Intercept { eq } => (4, eq, 0),
            ParamRole::ExogMean { x } => (5, x, 0),
        }
    }

    /// Build Stata's `e(Cns)` constraint matrix (`nr x (k + 1)`) encoding all equality
    /// (`@label`) and fixed (`@val`, auto-`@1`, `nocons`) constraints, or `None` when the model
    /// has no constraints. Both `@label` anchor selection (last member in canonical order) and
    /// final interleaved row ordering follow StataNow/SE 19.5's exact RAM-matrix block order.
    fn build_cns_matrix(&self) -> Option<StataMatrix> {
        let k = self.slots.len();
        let mut eq_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (j, slot) in self.slots.iter().enumerate() {
            if let SlotKind::Free(fi) = *slot {
                eq_groups.entry(fi).or_default().push(j);
            }
        }
        let mut keyed_rows: Vec<((u8, usize, usize), Vec<f64>)> = Vec::new();
        for mut cols in eq_groups.into_values() {
            if cols.len() >= 2 {
                cols.sort_by_key(|&j| Self::cns_order_key(self.roles[j]));
                let anchor = *cols.last().expect("len >= 2");
                for &j in &cols[..cols.len() - 1] {
                    let mut row = vec![0.0; k + 1];
                    row[j] = 1.0;
                    row[anchor] = -1.0;
                    keyed_rows.push((Self::cns_order_key(self.roles[j]), row));
                }
            }
        }
        for (j, slot) in self.slots.iter().enumerate() {
            if let SlotKind::Fixed(val) = *slot {
                let mut row = vec![0.0; k + 1];
                row[j] = 1.0;
                row[k] = val;
                keyed_rows.push((Self::cns_order_key(self.roles[j]), row));
            }
        }
        if keyed_rows.is_empty() {
            return None;
        }
        keyed_rows.sort_by_key(|(key, _)| *key);
        let nr = keyed_rows.len();
        let nc = k + 1;
        let mut values = Vec::with_capacity(nr * nc);
        for (_, row) in keyed_rows {
            values.extend(row.into_iter().map(MatrixCell::Finite));
        }
        let row_stripes = (1..=nr).map(|r| (String::new(), format!("r{r}"))).collect();
        let mut col_stripes = self.stripes.clone();
        col_stripes.push(("_Cns".to_string(), "_r".to_string()));
        Some(StataMatrix::new(nr, nc, row_stripes, col_stripes, values))
    }

    fn unpack_matrices(&self, theta: &[f64]) -> SemUnpacked {
        let (p, q) = (self.p, self.q);
        let mut u = SemUnpacked {
            b_mat: vec![0.0; p * p],
            g_mat: vec![0.0; p * q],
            alpha: vec![0.0; p],
            psi: vec![0.0; p * p],
            mu_x: vec![0.0; q],
            phi: vec![0.0; q * q],
        };
        for (role, &val) in self.roles.iter().zip(theta) {
            match *role {
                ParamRole::Beta { eq, src_y } => u.b_mat[eq * p + src_y] = val,
                ParamRole::Gamma { eq, src_x } => u.g_mat[eq * q + src_x] = val,
                ParamRole::Intercept { eq } => u.alpha[eq] = val,
                ParamRole::ExogMean { x } => u.mu_x[x] = val,
                ParamRole::ErrVar { eq } => u.psi[eq * p + eq] = val,
                ParamRole::ExogVar { x } => u.phi[x * q + x] = val,
                ParamRole::ErrCov { i, j } => {
                    u.psi[i * p + j] = val;
                    u.psi[j * p + i] = val;
                }
                ParamRole::ExogCov { i, j } => {
                    u.phi[i * q + j] = val;
                    u.phi[j * q + i] = val;
                }
            }
        }
        u
    }
}

fn build_param_layout(
    parsed: &ParsedSemPaths,
    resolved: &ResolvedStructure,
    opts: &SemOptions,
) -> SemParamLayout {
    let (p_o, p_l) = (parsed.oyvars.len(), parsed.lyvars.len());
    let (q_o, q_l) = (parsed.oxvars.len(), parsed.lxvars.len());
    let (p, q) = (p_o + p_l, q_o + q_l);
    let endog: Vec<&str> = parsed
        .oyvars
        .iter()
        .chain(parsed.lyvars.iter())
        .map(String::as_str)
        .collect();
    let exog: Vec<&str> = parsed
        .oxvars
        .iter()
        .chain(parsed.lxvars.iter())
        .map(String::as_str)
        .collect();

    let (mut stripes, mut roles, mut slots) = (Vec::new(), Vec::new(), Vec::new());
    let mut named_map: HashMap<String, usize> = HashMap::new();
    let mut n_free = 0usize;

    let mut alloc = |cns: &ParamConstraint| match cns {
        ParamConstraint::Fixed(v) => SlotKind::Fixed(*v),
        ParamConstraint::Free => {
            let idx = n_free;
            n_free += 1;
            SlotKind::Free(idx)
        }
        ParamConstraint::Named(lbl) => {
            SlotKind::Free(*named_map.entry(lbl.clone()).or_insert_with(|| {
                let idx = n_free;
                n_free += 1;
                idx
            }))
        }
    };

    for eq in &parsed.eqs {
        for (src, cns) in &eq.sources {
            // Stata drops `@0` structural slopes from `e(b)` / `e(V)` while retaining the
            // variable in `e(oxvars)` / estimation sample.
            if matches!(cns, ParamConstraint::Fixed(v) if *v == 0.0) {
                continue;
            }
            stripes.push((eq.target.clone(), src.clone()));
            if let Some(sy) = endog.iter().position(|&y| y == src) {
                roles.push(ParamRole::Beta {
                    eq: eq.endog_idx,
                    src_y: sy,
                });
            } else {
                let sx = exog.iter().position(|&x| x == src).expect("in exog");
                roles.push(ParamRole::Gamma {
                    eq: eq.endog_idx,
                    src_x: sx,
                });
            }
            slots.push(alloc(cns));
        }
        if !opts.nomeans {
            if !eq.is_latent {
                stripes.push((eq.target.clone(), "_cons".to_string()));
                roles.push(ParamRole::Intercept { eq: eq.endog_idx });
                let cc = eq.cons_override.clone().unwrap_or(if opts.noconstant {
                    ParamConstraint::Fixed(0.0)
                } else {
                    ParamConstraint::Free
                });
                slots.push(alloc(&cc));
            } else if let Some(ref cc) = eq.cons_override
                && !matches!(cc, ParamConstraint::Fixed(v) if *v == 0.0)
            {
                stripes.push((eq.target.clone(), "_cons".to_string()));
                roles.push(ParamRole::Intercept { eq: eq.endog_idx });
                slots.push(alloc(cc));
            }
        }
    }
    if !opts.nomeans {
        if resolved.noxconditional {
            for (k, x) in parsed.oxvars.iter().enumerate() {
                stripes.push(("/".to_string(), format!("mean({x})")));
                roles.push(ParamRole::ExogMean { x: k });
                slots.push(alloc(&resolved.exog_mean[k]));
            }
        }
        for (l, x) in parsed.lxvars.iter().enumerate() {
            if resolved.lx_mean_explicit[l] {
                stripes.push(("/".to_string(), format!("mean({x})")));
                roles.push(ParamRole::ExogMean { x: q_o + l });
                slots.push(alloc(&resolved.exog_mean[q_o + l]));
            }
        }
    }
    let mut free_err_var = vec![false; p];
    for (i, y) in endog.iter().enumerate() {
        stripes.push(("/".to_string(), format!("var(e.{y})")));
        roles.push(ParamRole::ErrVar { eq: i });
        let sl = alloc(&resolved.err_var[i]);
        free_err_var[i] = matches!(sl, SlotKind::Free(_));
        slots.push(sl);
    }
    let mut free_exog_var = vec![false; q];
    if resolved.noxconditional {
        for (k, x) in parsed.oxvars.iter().enumerate() {
            stripes.push(("/".to_string(), format!("var({x})")));
            roles.push(ParamRole::ExogVar { x: k });
            let sl = alloc(&resolved.exog_var[k]);
            free_exog_var[k] = matches!(sl, SlotKind::Free(_));
            slots.push(sl);
        }
    }
    for (l, x) in parsed.lxvars.iter().enumerate() {
        stripes.push(("/".to_string(), format!("var({x})")));
        roles.push(ParamRole::ExogVar { x: q_o + l });
        let sl = alloc(&resolved.exog_var[q_o + l]);
        free_exog_var[q_o + l] = matches!(sl, SlotKind::Free(_));
        slots.push(sl);
    }
    for &(i, j, ref cns) in &resolved.err_cov {
        stripes.push((
            "/".to_string(),
            format!("cov(e.{},e.{})", endog[i], endog[j]),
        ));
        roles.push(ParamRole::ErrCov { i, j });
        slots.push(alloc(cns));
    }
    for &(a, b, ref cns) in &resolved.exog_cov {
        if !resolved.noxconditional && a < q_o && b < q_o {
            continue;
        }
        stripes.push(("/".to_string(), format!("cov({},{})", exog[a], exog[b])));
        roles.push(ParamRole::ExogCov { i: a, j: b });
        slots.push(alloc(cns));
    }
    SemParamLayout {
        p,
        p_o,
        q,
        q_o,
        noxconditional: resolved.noxconditional,
        free_err_var,
        free_exog_var,
        stripes,
        roles,
        slots,
        n_free,
    }
}

// ---------------------------------------------------------------------------------------------
// Sufficient-statistics ML engine, analytical gradient, scores, SB VCE & standardized Delta
// ---------------------------------------------------------------------------------------------

struct SemProblem<'a> {
    layout: &'a SemParamLayout,
    z_mean: &'a [f64],
    s_zz: &'a [f64],
    s_xx: &'a [f64],
    d_scale: &'a [f64],
    centered_eq: &'a [bool],
    centered_exog: &'a [bool],
    w_sum: f64,
    ll_x: f64,
    nomeans: bool,
}

/// Identifies dedicated unshared free intercepts and exogenous means so optimization runs in
/// mean-centered coordinates (100% invariant to arbitrary location shifts).
#[allow(clippy::type_complexity)]
fn identify_centered_means(
    layout: &SemParamLayout,
    nomeans: bool,
) -> (Vec<bool>, Vec<Option<usize>>, Vec<bool>, Vec<Option<usize>>) {
    let mut centered_eq = vec![false; layout.p];
    let mut free_int_eq = vec![None; layout.n_free];
    let mut centered_exog = vec![false; layout.q];
    let mut free_exog_mean = vec![None; layout.n_free];
    if nomeans {
        return (centered_eq, free_int_eq, centered_exog, free_exog_mean);
    }
    let mut slot_counts = vec![0usize; layout.n_free];
    for slot in &layout.slots {
        if let SlotKind::Free(fi) = *slot {
            slot_counts[fi] += 1;
        }
    }
    for (role, slot) in layout.roles.iter().zip(&layout.slots) {
        let SlotKind::Free(fi) = *slot else {
            continue;
        };
        if slot_counts[fi] != 1 {
            continue;
        }
        match *role {
            ParamRole::Intercept { eq } if eq < layout.p_o => {
                centered_eq[eq] = true;
                free_int_eq[fi] = Some(eq);
            }
            ParamRole::ExogMean { x } if x < layout.q_o => {
                centered_exog[x] = true;
                free_exog_mean[fi] = Some(x);
            }
            _ => {}
        }
    }
    (centered_eq, free_int_eq, centered_exog, free_exog_mean)
}

fn uncenter_params_and_jacobian(
    layout: &SemParamLayout,
    psi_opt: &[f64],
    z_mean: &[f64],
    free_int_eq: &[Option<usize>],
    free_exog_mean: &[Option<usize>],
) -> (Vec<f64>, Vec<f64>) {
    let (p, p_o, q, q_o, nf) = (layout.p, layout.p_o, layout.q, layout.q_o, layout.n_free);
    let mut phi = psi_opt.to_vec();
    let mut j_unc = vec![0.0; nf * nf];
    for i in 0..nf {
        j_unc[i * nf + i] = 1.0;
    }
    let theta_c = layout.expand_params(psi_opt);
    let u_c = layout.unpack_matrices(&theta_c);
    let mut eq_to_fi = vec![None; p];
    for (fi, &eq_opt) in free_int_eq.iter().enumerate() {
        if let Some(eq) = eq_opt {
            eq_to_fi[eq] = Some(fi);
            let mut cz = z_mean[eq];
            for (j, &zm) in z_mean.iter().enumerate().take(p_o) {
                cz -= u_c.b_mat[eq * p + j] * zm;
            }
            for k in 0..q_o {
                cz -= u_c.g_mat[eq * q + k] * z_mean[p_o + k];
            }
            phi[fi] = psi_opt[fi] + cz;
        }
    }
    for (fi, &x_opt) in free_exog_mean.iter().enumerate() {
        if let Some(x) = x_opt {
            phi[fi] = psi_opt[fi] + z_mean[p_o + x];
        }
    }
    for (role, slot) in layout.roles.iter().zip(&layout.slots) {
        let SlotKind::Free(fi_src) = *slot else {
            continue;
        };
        match *role {
            ParamRole::Beta { eq, src_y } if src_y < p_o => {
                if let Some(fi_int) = eq_to_fi[eq] {
                    j_unc[fi_int * nf + fi_src] -= z_mean[src_y];
                }
            }
            ParamRole::Gamma { eq, src_x } if src_x < q_o => {
                if let Some(fi_int) = eq_to_fi[eq] {
                    j_unc[fi_int * nf + fi_src] -= z_mean[p_o + src_x];
                }
            }
            _ => {}
        }
    }
    (phi, j_unc)
}

fn compute_param_scales_and_latent_sds(
    layout: &SemParamLayout,
    s_zz: &[f64],
    d_o: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (p, p_o, q, q_o) = (layout.p, layout.p_o, layout.q, layout.q_o);
    let mut sd_all = vec![0.0; p + q];
    for i in 0..p_o {
        sd_all[i] = s_zz[i * d_o + i].max(1e-300).sqrt();
    }
    for k in 0..q_o {
        sd_all[p + k] = s_zz[(p_o + k) * d_o + (p_o + k)].max(1e-300).sqrt();
    }
    // Seed latent SDs from any fixed positive variance constraints first.
    let mut fixed_sd = vec![false; p + q];
    for (role, slot) in layout.roles.iter().zip(&layout.slots) {
        if let SlotKind::Fixed(v) = *slot
            && v > 0.0
        {
            match *role {
                ParamRole::ErrVar { eq } if eq >= p_o => {
                    sd_all[eq] = v.sqrt();
                    fixed_sd[eq] = true;
                }
                ParamRole::ExogVar { x } if x >= q_o => {
                    sd_all[p + x] = v.sqrt();
                    fixed_sd[p + x] = true;
                }
                _ => {}
            }
        }
    }
    // Propagate latent SDs bottom-up across measurement / higher-order latent paths.
    let lat_slots: Vec<usize> = (p_o..p).chain((q_o..q).map(|k| p + k)).collect();
    for _ in 0..6 {
        let mut changed = false;
        for &lslot in &lat_slots {
            if fixed_sd[lslot] || sd_all[lslot] > 0.0 {
                continue;
            }
            let mut from_fixed: Option<f64> = None;
            let (mut sum_free, mut cnt_free) = (0.0, 0usize);
            for (role, slot) in layout.roles.iter().zip(&layout.slots) {
                let target_opt = match *role {
                    ParamRole::Beta { eq, src_y } if src_y == lslot => Some(eq),
                    ParamRole::Gamma { eq, src_x } if p + src_x == lslot => Some(eq),
                    _ => None,
                };
                let Some(tgt) = target_opt else {
                    continue;
                };
                if sd_all[tgt] <= 0.0 {
                    continue;
                }
                match *slot {
                    SlotKind::Fixed(c) if c != 0.0 => {
                        if from_fixed.is_none() {
                            from_fixed = Some((0.7 * sd_all[tgt]) / c.abs());
                        }
                    }
                    SlotKind::Free(_) => {
                        sum_free += 0.7 * sd_all[tgt];
                        cnt_free += 1;
                    }
                    SlotKind::Fixed(_) => {}
                }
            }
            if let Some(sd) = from_fixed {
                sd_all[lslot] = sd.max(1e-150);
                changed = true;
            } else if cnt_free > 0 {
                sd_all[lslot] = (sum_free / cnt_free as f64).max(1e-150);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for &lslot in &lat_slots {
        if sd_all[lslot] <= 0.0 || !sd_all[lslot].is_finite() {
            sd_all[lslot] = 1.0;
        }
    }

    let mut sum_ln = vec![0.0; layout.n_free];
    let mut cnt = vec![0usize; layout.n_free];
    for (role, slot) in layout.roles.iter().zip(&layout.slots) {
        let SlotKind::Free(fi) = *slot else {
            continue;
        };
        let sc = match *role {
            ParamRole::Beta { eq, src_y } => sd_all[eq] / sd_all[src_y],
            ParamRole::Gamma { eq, src_x } => sd_all[eq] / sd_all[p + src_x],
            ParamRole::Intercept { eq } => sd_all[eq],
            ParamRole::ExogMean { x } => sd_all[p + x],
            ParamRole::ErrVar { eq } => sd_all[eq] * sd_all[eq],
            ParamRole::ExogVar { x } => sd_all[p + x] * sd_all[p + x],
            ParamRole::ErrCov { i, j } => sd_all[i] * sd_all[j],
            ParamRole::ExogCov { i, j } => sd_all[p + i] * sd_all[p + j],
        };
        if sc.is_finite() && sc > 0.0 {
            sum_ln[fi] += sc.ln();
            cnt[fi] += 1;
        }
    }
    let d_scale = (0..layout.n_free)
        .map(|fi| {
            if cnt[fi] > 0 {
                (sum_ln[fi] / cnt[fi] as f64).exp().clamp(1e-100, 1e100)
            } else {
                1.0
            }
        })
        .collect();
    (d_scale, sd_all)
}

fn identity_minus(b_mat: &[f64], p: usize) -> Vec<f64> {
    let mut ib = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            ib[i * p + j] = if i == j { 1.0 } else { 0.0 } - b_mat[i * p + j];
        }
    }
    ib
}

fn cov_block_trace(
    inv: &[f64],
    t_mat: &[f64],
    n: usize,
    e1: (usize, usize),
    e2: (usize, usize),
) -> f64 {
    let ((i1, j1), (i2, j2)) = (e1, e2);
    match (i1 == j1, i2 == j2) {
        (true, true) => inv[i1 * n + i2] * t_mat[i2 * n + i1],
        (true, false) => {
            inv[i1 * n + i2] * t_mat[j2 * n + i1] + inv[i1 * n + j2] * t_mat[i2 * n + i1]
        }
        (false, true) => {
            inv[i2 * n + i1] * t_mat[j1 * n + i2] + inv[i2 * n + j1] * t_mat[i1 * n + i2]
        }
        (false, false) => {
            inv[j1 * n + i2] * t_mat[j2 * n + i1]
                + inv[j1 * n + j2] * t_mat[i2 * n + i1]
                + inv[i1 * n + i2] * t_mat[j2 * n + j1]
                + inv[i1 * n + j2] * t_mat[i2 * n + j1]
        }
    }
}

impl SemProblem<'_> {
    #[allow(clippy::too_many_lines)]
    fn eval_core(&self, phi: &[f64], need_hess: bool) -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let (p, q) = (self.layout.p, self.layout.q);
        let (d, nf) = (p + q, self.layout.n_free);
        let theta = self.layout.expand_params(phi);
        let u = self.layout.unpack_matrices(&theta);

        let i_minus_b = identity_minus(&u.b_mat, p);
        let (a_inv, logabsdet_ib) = lu_inv_logabsdet(&i_minus_b, p)?;
        let (m_inv, logdet_psi) = cholesky_inv_logdet_scaled(&u.psi, p)?;

        // C = [I - B, -Gamma] (p x d)
        let mut c_mat = vec![0.0; p * d];
        for i in 0..p {
            c_mat[i * d..i * d + p].copy_from_slice(&i_minus_b[i * p..(i + 1) * p]);
            for k in 0..q {
                c_mat[i * d + p + k] = -u.g_mat[i * q + k];
            }
        }
        // Residual mean `r`: 0 under `nomeans`, `-alpha_tilde[eq]` for centered equations,
        // `(C * z_mean)[eq] - alpha[eq]` for constrained/uncentered equations.
        let mut r = vec![0.0; p];
        if !self.nomeans {
            for i in 0..p {
                r[i] = if self.centered_eq[i] {
                    -u.alpha[i]
                } else {
                    (0..d)
                        .map(|j| c_mat[i * d + j] * self.z_mean[j])
                        .sum::<f64>()
                        - u.alpha[i]
                };
            }
        }

        // CS = C * S_zz, Omega = CS * C' + r * r'
        let cs = matmul(&c_mat, self.s_zz, p, d, d);
        let c_t = transpose(&c_mat, p, d);
        let mut omega = matmul(&cs, &c_t, p, d, p);
        if !self.nomeans {
            for i in 0..p {
                for j in 0..p {
                    omega[i * p + j] += r[i] * r[j];
                }
            }
        }
        let tr_m_omega: f64 = (0..p)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| m_inv[i * p + j] * omega[j * p + i])
            .sum();

        // Exogenous block: constant `ll_x` under `xconditional`, or joint Gaussian log-likelihood
        // over `(mu_x, Phi)` under `noxconditional`.
        let (ll_x_val, p_inv, p_r, p_ox_p) = if self.layout.noxconditional && q > 0 {
            let (pinv, logdet_phi) = cholesky_inv_logdet_scaled(&u.phi, q)?;
            let mut r_x = vec![0.0; q];
            if !self.nomeans {
                for (k, rx_k) in r_x.iter_mut().enumerate().take(q) {
                    *rx_k = if self.centered_exog[k] {
                        -u.mu_x[k]
                    } else {
                        self.z_mean[p + k] - u.mu_x[k]
                    };
                }
            }
            let mut omega_x = self.s_xx.to_vec();
            if !self.nomeans {
                for a in 0..q {
                    for b in 0..q {
                        omega_x[a * q + b] += r_x[a] * r_x[b];
                    }
                }
            }
            let tr_p_ox: f64 = (0..q)
                .flat_map(|a| (0..q).map(move |b| (a, b)))
                .map(|(a, b)| pinv[a * q + b] * omega_x[b * q + a])
                .sum();
            let llx = -0.5 * self.w_sum * (q as f64 * LN_2PI + logdet_phi + tr_p_ox);
            let pr: Vec<f64> = (0..q)
                .map(|a| (0..q).map(|b| pinv[a * q + b] * r_x[b]).sum())
                .collect();
            let poxp = matmul(&matmul(&pinv, &omega_x, q, q, q), &pinv, q, q, q);
            (llx, pinv, pr, poxp)
        } else {
            (self.ll_x, Vec::new(), Vec::new(), Vec::new())
        };

        let ll = ll_x_val
            - 0.5 * self.w_sum * (p as f64 * LN_2PI - 2.0 * logabsdet_ib + logdet_psi + tr_m_omega);
        if !ll.is_finite() {
            return None;
        }

        // Exact analytical gradient in (centered) full coordinates, then projected onto free slots.
        let mcs = matmul(&m_inv, &cs, p, p, d);
        let m_r: Vec<f64> = (0..p)
            .map(|i| (0..p).map(|j| m_inv[i * p + j] * r[j]).sum())
            .collect();
        let m_omega_m = matmul(&matmul(&m_inv, &omega, p, p, p), &m_inv, p, p, p);
        let z_eff = |eq: usize, col: usize| {
            if self.nomeans || self.centered_eq[eq] {
                0.0
            } else {
                self.z_mean[col]
            }
        };

        let g_full: Vec<f64> = self
            .layout
            .roles
            .iter()
            .map(|role| match *role {
                ParamRole::Beta { eq, src_y } => {
                    self.w_sum
                        * (mcs[eq * d + src_y] + m_r[eq] * z_eff(eq, src_y) - a_inv[src_y * p + eq])
                }
                ParamRole::Gamma { eq, src_x } => {
                    self.w_sum * (mcs[eq * d + p + src_x] + m_r[eq] * z_eff(eq, p + src_x))
                }
                ParamRole::Intercept { eq } => self.w_sum * m_r[eq],
                ParamRole::ExogMean { x } => self.w_sum * p_r[x],
                ParamRole::ErrVar { eq } => {
                    -0.5 * self.w_sum * (m_inv[eq * p + eq] - m_omega_m[eq * p + eq])
                }
                ParamRole::ExogVar { x } => {
                    -0.5 * self.w_sum * (p_inv[x * q + x] - p_ox_p[x * q + x])
                }
                ParamRole::ErrCov { i, j } => {
                    -self.w_sum * (m_inv[i * p + j] - m_omega_m[i * p + j])
                }
                ParamRole::ExogCov { i, j } => -self.w_sum * (p_inv[i * q + j] - p_ox_p[i * q + j]),
            })
            .collect();
        let g_free = self.layout.project_grad(&g_full);
        if !need_hess {
            return Some((ll, g_free, Vec::new()));
        }

        // Exact analytical negative Hessian (-H) directly accumulated into free coordinates.
        let t_mat: Vec<f64> = (0..(p * p))
            .map(|idx| m_omega_m[idx] - 0.5 * m_inv[idx])
            .collect();
        let t_x: Vec<f64> = if self.layout.noxconditional && q > 0 {
            (0..(q * q))
                .map(|idx| p_ox_p[idx] - 0.5 * p_inv[idx])
                .collect()
        } else {
            Vec::new()
        };
        let mut neg_h = vec![0.0; nf * nf];
        let k_slots = self.layout.roles.len();
        let struct_info = |role: &ParamRole| -> Option<(usize, Option<usize>, f64, Option<usize>)> {
            match *role {
                ParamRole::Beta { eq, src_y } => {
                    Some((eq, Some(src_y), z_eff(eq, src_y), Some(src_y)))
                }
                ParamRole::Gamma { eq, src_x } => {
                    Some((eq, Some(p + src_x), z_eff(eq, p + src_x), None))
                }
                ParamRole::Intercept { eq } => Some((eq, None, 1.0, None)),
                _ => None,
            }
        };
        let err_pair = |role: &ParamRole| match *role {
            ParamRole::ErrVar { eq } => Some((eq, eq)),
            ParamRole::ErrCov { i, j } => Some((i, j)),
            _ => None,
        };
        let exog_cov_pair = |role: &ParamRole| match *role {
            ParamRole::ExogVar { x } => Some((x, x)),
            ParamRole::ExogCov { i, j } => Some((i, j)),
            _ => None,
        };
        for a in 0..k_slots {
            let SlotKind::Free(fa) = self.layout.slots[a] else {
                continue;
            };
            let ra = &self.layout.roles[a];
            for b in a..k_slots {
                let SlotKind::Free(fb) = self.layout.slots[b] else {
                    continue;
                };
                let rb = &self.layout.roles[b];
                let val = match (struct_info(ra), struct_info(rb)) {
                    (Some((eq1, c1, z1, b1)), Some((eq2, c2, z2, b2))) => {
                        let cov_part = match (c1, c2) {
                            (Some(i1), Some(i2)) => self.s_zz[i1 * d + i2],
                            _ => 0.0,
                        };
                        let mut h = self.w_sum * m_inv[eq1 * p + eq2] * (cov_part + z1 * z2);
                        if let (Some(j1), Some(j2)) = (b1, b2) {
                            h += self.w_sum * a_inv[j1 * p + eq2] * a_inv[j2 * p + eq1];
                        }
                        h
                    }
                    (Some((eq1, c1, z1, _)), None) => {
                        let mv =
                            |idx_p: usize| c1.map_or(0.0, |c| mcs[idx_p * d + c]) + m_r[idx_p] * z1;
                        match *rb {
                            ParamRole::ErrVar { eq: e } => self.w_sum * m_inv[eq1 * p + e] * mv(e),
                            ParamRole::ErrCov { i, j } => {
                                self.w_sum
                                    * (m_inv[eq1 * p + i] * mv(j) + m_inv[eq1 * p + j] * mv(i))
                            }
                            _ => 0.0,
                        }
                    }
                    (None, Some((eq2, c2, z2, _))) => {
                        let mv =
                            |idx_p: usize| c2.map_or(0.0, |c| mcs[idx_p * d + c]) + m_r[idx_p] * z2;
                        match *ra {
                            ParamRole::ErrVar { eq: e } => self.w_sum * m_inv[eq2 * p + e] * mv(e),
                            ParamRole::ErrCov { i, j } => {
                                self.w_sum
                                    * (m_inv[eq2 * p + i] * mv(j) + m_inv[eq2 * p + j] * mv(i))
                            }
                            _ => 0.0,
                        }
                    }
                    (None, None) => {
                        if let (Some(e1), Some(e2)) = (err_pair(ra), err_pair(rb)) {
                            self.w_sum * cov_block_trace(&m_inv, &t_mat, p, e1, e2)
                        } else if let (Some(x1), Some(x2)) = (exog_cov_pair(ra), exog_cov_pair(rb))
                        {
                            self.w_sum * cov_block_trace(&p_inv, &t_x, q, x1, x2)
                        } else {
                            match (*ra, *rb) {
                                (ParamRole::ExogMean { x: x1 }, ParamRole::ExogMean { x: x2 }) => {
                                    self.w_sum * p_inv[x1 * q + x2]
                                }
                                (ParamRole::ExogMean { x: xa }, ParamRole::ExogVar { x: e })
                                | (ParamRole::ExogVar { x: e }, ParamRole::ExogMean { x: xa }) => {
                                    self.w_sum * p_inv[xa * q + e] * p_r[e]
                                }
                                (ParamRole::ExogMean { x: xa }, ParamRole::ExogCov { i, j })
                                | (ParamRole::ExogCov { i, j }, ParamRole::ExogMean { x: xa }) => {
                                    self.w_sum
                                        * (p_inv[xa * q + i] * p_r[j] + p_inv[xa * q + j] * p_r[i])
                                }
                                _ => 0.0,
                            }
                        }
                    }
                };
                if a == b {
                    neg_h[fa * nf + fb] += val;
                } else {
                    neg_h[fa * nf + fb] += val;
                    neg_h[fb * nf + fa] += val;
                }
            }
        }
        symmetrize(&mut neg_h, nf);
        Some((ll, g_free, neg_h))
    }

    fn eval_ll_and_grad_free(&self, phi: &[f64]) -> Option<(f64, Vec<f64>)> {
        self.eval_core(phi, false).map(|(ll, g, _)| (ll, g))
    }

    fn eval_scaled(&self, u: &[f64], need_hess: bool) -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let nf = u.len();
        let phi: Vec<f64> = u
            .iter()
            .zip(self.d_scale)
            .map(|(&ui, &sc)| ui * sc)
            .collect();
        let (ll, g_phi, mut neg_h) = self.eval_core(&phi, need_hess)?;
        let g_u = g_phi
            .iter()
            .zip(self.d_scale)
            .map(|(&gi, &sc)| gi * sc)
            .collect();
        if need_hess {
            for a in 0..nf {
                for b in 0..nf {
                    neg_h[a * nf + b] *= self.d_scale[a] * self.d_scale[b];
                }
            }
            symmetrize(&mut neg_h, nf);
        }
        Some((ll, g_u, neg_h))
    }

    fn eval_neg_hessian_scaled(&self, u: &[f64]) -> Vec<f64> {
        self.eval_scaled(u, true)
            .map_or_else(|| vec![0.0; u.len() * u.len()], |(_, _, h)| h)
    }
}

impl MlProblem for SemProblem<'_> {
    fn dim(&self) -> usize {
        self.layout.n_free
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.eval_scaled(b, false)
            .map_or(f64::NEG_INFINITY, |(ll, _, _)| ll)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        match self.eval_scaled(b, true) {
            Some((ll, grad, neg_h)) => MlDerivs { ll, grad, neg_h },
            None => MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; self.layout.n_free],
                neg_h: vec![0.0; self.layout.n_free * self.layout.n_free],
            },
        }
    }
}

fn repair_spd_init(layout: &SemParamLayout, phi0: &mut [f64]) {
    for _ in 0..12 {
        let th = layout.expand_params(phi0);
        let u = layout.unpack_matrices(&th);
        if cholesky_inv_logdet_scaled(&u.psi, layout.p).is_some() {
            break;
        }
        let mut seen = BTreeSet::new();
        for (role, slot) in layout.roles.iter().zip(&layout.slots) {
            if matches!(*role, ParamRole::ErrVar { .. })
                && let SlotKind::Free(fi) = *slot
                && seen.insert(fi)
            {
                phi0[fi] = (phi0[fi].abs().max(1e-300)) * 2.0;
            }
        }
    }
    if layout.noxconditional && layout.q > 0 {
        for _ in 0..10 {
            let th = layout.expand_params(phi0);
            let u = layout.unpack_matrices(&th);
            if cholesky_inv_logdet_scaled(&u.phi, layout.q).is_some() {
                return;
            }
            let mut seen = BTreeSet::new();
            for (role, slot) in layout.roles.iter().zip(&layout.slots) {
                if matches!(*role, ParamRole::ExogCov { .. })
                    && let SlotKind::Free(fi) = *slot
                    && seen.insert(fi)
                {
                    phi0[fi] *= 0.5;
                }
            }
        }
        for _ in 0..12 {
            let th = layout.expand_params(phi0);
            let u = layout.unpack_matrices(&th);
            if cholesky_inv_logdet_scaled(&u.phi, layout.q).is_some() {
                break;
            }
            let mut seen = BTreeSet::new();
            for (role, slot) in layout.roles.iter().zip(&layout.slots) {
                if matches!(*role, ParamRole::ExogVar { .. })
                    && let SlotKind::Free(fi) = *slot
                    && seen.insert(fi)
                {
                    phi0[fi] = (phi0[fi].abs().max(1e-300)) * 2.0;
                }
            }
        }
    }
}

fn fallback_init_params(
    layout: &SemParamLayout,
    z_mean: &[f64],
    s_zz: &[f64],
    centered_exog: &[bool],
    d: usize,
) -> Vec<f64> {
    let p = layout.p;
    let mut phi0 = vec![0.0; layout.n_free];
    let mut counts = vec![0usize; layout.n_free];
    for (role, slot) in layout.roles.iter().zip(&layout.slots) {
        let SlotKind::Free(fi) = *slot else {
            continue;
        };
        match *role {
            ParamRole::ErrVar { eq } => {
                phi0[fi] += s_zz[eq * d + eq].max(1e-300);
                counts[fi] += 1;
            }
            ParamRole::ExogVar { x } => {
                phi0[fi] += s_zz[(p + x) * d + (p + x)].max(1e-300);
                counts[fi] += 1;
            }
            ParamRole::ExogMean { x } if !centered_exog[x] => {
                phi0[fi] += z_mean[p + x];
                counts[fi] += 1;
            }
            _ => {}
        }
    }
    for fi in 0..layout.n_free {
        if counts[fi] > 0 {
            phi0[fi] /= counts[fi] as f64;
        }
    }
    repair_spd_init(layout, &mut phi0);
    phi0
}

#[allow(clippy::too_many_arguments)]
fn initialize_sem_params(
    layout: &SemParamLayout,
    z_data: &[f64],
    w_vec: &[f64],
    w_sum: f64,
    z_mean: &[f64],
    s_zz: &[f64],
    centered_eq: &[bool],
    centered_exog: &[bool],
    nomeans: bool,
) -> Result<Vec<f64>, SessionError> {
    let (p, q) = (layout.p, layout.q);
    let (d, n) = (p + q, w_vec.len());
    let mut theta_init = vec![0.0; layout.roles.len()];

    for eq in 0..p {
        let use_centered = nomeans || centered_eq[eq];
        let cell_val = |row: &[f64], copt: Option<usize>| match copt {
            Some(col) if use_centered => row[col] - z_mean[col],
            Some(col) => row[col],
            None => 1.0,
        };
        let mut pred_slots: Vec<(usize, Option<usize>)> = Vec::new();
        let mut fixed_terms: Vec<(Option<usize>, f64)> = Vec::new();
        for (idx, role) in layout.roles.iter().enumerate() {
            let col_opt = match *role {
                ParamRole::Beta { eq: e, src_y } if e == eq => Some(Some(src_y)),
                ParamRole::Gamma { eq: e, src_x } if e == eq => Some(Some(p + src_x)),
                ParamRole::Intercept { eq: e } if e == eq && !centered_eq[eq] => Some(None),
                _ => None,
            };
            if let Some(copt) = col_opt {
                match layout.slots[idx] {
                    SlotKind::Fixed(v) => {
                        theta_init[idx] = v;
                        fixed_terms.push((copt, v));
                    }
                    SlotKind::Free(_) => pred_slots.push((idx, copt)),
                }
            }
        }
        let m = pred_slots.len();
        if m > 0 {
            let (mut xtx, mut xty) = (vec![0.0; m * m], vec![0.0; m]);
            for i in 0..n {
                let (wi, row) = (w_vec[i], &z_data[i * d..(i + 1) * d]);
                let mut y_adj = cell_val(row, Some(eq));
                for &(copt, fv) in &fixed_terms {
                    y_adj -= fv * cell_val(row, copt);
                }
                let x_row: Vec<f64> = pred_slots.iter().map(|&(_, c)| cell_val(row, c)).collect();
                for a in 0..m {
                    xty[a] += wi * x_row[a] * y_adj;
                    for b in a..m {
                        xtx[a * m + b] += wi * x_row[a] * x_row[b];
                    }
                }
            }
            symmetrize(&mut xtx, m);
            if let Some((inv_xtx, _)) = cholesky_inv_logdet_scaled(&xtx, m) {
                for a in 0..m {
                    let b_a: f64 = (0..m).map(|b| inv_xtx[a * m + b] * xty[b]).sum();
                    if b_a.is_finite() {
                        theta_init[pred_slots[a].0] = b_a;
                    }
                }
            }
        }
        let mut sse = 0.0;
        for i in 0..n {
            let row = &z_data[i * d..(i + 1) * d];
            let mut e_i = cell_val(row, Some(eq));
            for &(idx, copt) in &pred_slots {
                e_i -= theta_init[idx] * cell_val(row, copt);
            }
            for &(copt, fv) in &fixed_terms {
                e_i -= fv * cell_val(row, copt);
            }
            sse += w_vec[i] * e_i * e_i;
        }
        let s2 = (sse / w_sum).max(1e-6 * s_zz[eq * d + eq].max(1e-300));
        for (idx, role) in layout.roles.iter().enumerate() {
            if matches!(*role, ParamRole::ErrVar { eq: e } if e == eq) {
                theta_init[idx] = match layout.slots[idx] {
                    SlotKind::Fixed(v) => v,
                    SlotKind::Free(_) => s2,
                };
            }
        }
    }

    if layout.noxconditional {
        for (idx, role) in layout.roles.iter().enumerate() {
            match *role {
                ParamRole::ExogMean { x } => {
                    theta_init[idx] = match layout.slots[idx] {
                        SlotKind::Fixed(v) => v,
                        SlotKind::Free(_) => {
                            if centered_exog[x] {
                                0.0
                            } else {
                                z_mean[p + x]
                            }
                        }
                    };
                }
                ParamRole::ExogVar { x } => {
                    theta_init[idx] = match layout.slots[idx] {
                        SlotKind::Fixed(v) => v,
                        SlotKind::Free(_) => s_zz[(p + x) * d + (p + x)].max(1e-300),
                    };
                }
                ParamRole::ExogCov { i, j } => {
                    theta_init[idx] = match layout.slots[idx] {
                        SlotKind::Fixed(v) => v,
                        SlotKind::Free(_) => s_zz[(p + i) * d + (p + j)],
                    };
                }
                _ => {}
            }
        }
    }

    let (mut phi0, mut counts) = (vec![0.0; layout.n_free], vec![0usize; layout.n_free]);
    for (slot, &val) in layout.slots.iter().zip(&theta_init) {
        if let SlotKind::Free(fi) = *slot {
            phi0[fi] += val;
            counts[fi] += 1;
        }
    }
    for fi in 0..layout.n_free {
        if counts[fi] > 0 {
            phi0[fi] /= counts[fi] as f64;
        }
    }

    // Stata's start-feasibility check: if the initial exogenous covariance matrix (fixed
    // constraints + ML sample moments for free/tied entries) is not positive definite, fail with
    // `r(1400)` rather than repairing it silently.
    if layout.noxconditional && q > 0 {
        let th = layout.expand_params(&phi0);
        let u = layout.unpack_matrices(&th);
        if cholesky_inv_logdet_scaled(&u.phi, q).is_none() {
            return Err(SessionError::runtime(
                1400,
                "initial values not feasible: initial exogenous covariance matrix is not positive definite",
            ));
        }
    }

    // Ensure det(I - B0) != 0 and Psi0 is SPD.
    for _ in 0..10 {
        let th = layout.expand_params(&phi0);
        let u = layout.unpack_matrices(&th);
        if lu_inv_logabsdet(&identity_minus(&u.b_mat, p), p).is_some() {
            break;
        }
        let mut seen = BTreeSet::new();
        for (role, slot) in layout.roles.iter().zip(&layout.slots) {
            if matches!(*role, ParamRole::Beta { .. })
                && let SlotKind::Free(fi) = *slot
                && seen.insert(fi)
            {
                phi0[fi] *= 0.5;
            }
        }
    }
    repair_spd_init(layout, &mut phi0);
    Ok(phi0)
}

fn compute_obs_scores_centered(
    layout: &SemParamLayout,
    theta_full: &[f64],
    z_data: &[f64],
    z_mean: &[f64],
    centered_eq: &[bool],
) -> Result<Vec<f64>, SessionError> {
    let (p, q) = (layout.p, layout.q);
    let (d, nf) = (p + q, layout.n_free);
    let n = z_data.len() / d;
    let u = layout.unpack_matrices(theta_full);
    let (a_inv, _) = lu_inv_logabsdet(&identity_minus(&u.b_mat, p), p)
        .ok_or_else(|| SessionError::runtime(430, "singular structural matrix"))?;
    let (m_inv, _) = cholesky_inv_logdet_scaled(&u.psi, p)
        .ok_or_else(|| SessionError::runtime(430, "non-positive-definite error covariance"))?;
    let p_inv = if layout.noxconditional && q > 0 {
        cholesky_inv_logdet_scaled(&u.phi, q)
            .ok_or_else(|| {
                SessionError::runtime(430, "non-positive-definite exogenous covariance")
            })?
            .0
    } else {
        Vec::new()
    };

    let mut scores = vec![0.0; n * nf];
    let (mut e_n, mut u_n, mut e_x, mut u_x, mut g_full) = (
        vec![0.0; p],
        vec![0.0; p],
        vec![0.0; q],
        vec![0.0; q],
        vec![0.0; layout.roles.len()],
    );
    for i in 0..n {
        let row = &z_data[i * d..(i + 1) * d];
        for eq in 0..p {
            let mut val = row[eq] - u.alpha[eq];
            for (j, &rj) in row.iter().enumerate().take(p) {
                val -= u.b_mat[eq * p + j] * rj;
            }
            for k in 0..q {
                val -= u.g_mat[eq * q + k] * row[p + k];
            }
            e_n[eq] = val;
        }
        for eq in 0..p {
            u_n[eq] = (0..p).map(|j| m_inv[eq * p + j] * e_n[j]).sum();
        }
        if layout.noxconditional && q > 0 {
            for k in 0..q {
                e_x[k] = row[p + k] - u.mu_x[k];
            }
            for k in 0..q {
                u_x[k] = (0..q).map(|l| p_inv[k * q + l] * e_x[l]).sum();
            }
        }
        for (idx, role) in layout.roles.iter().enumerate() {
            g_full[idx] = match *role {
                ParamRole::Beta { eq, src_y } => {
                    let yj = if centered_eq[eq] {
                        row[src_y] - z_mean[src_y]
                    } else {
                        row[src_y]
                    };
                    u_n[eq] * yj - a_inv[src_y * p + eq]
                }
                ParamRole::Gamma { eq, src_x } => {
                    let xk = if centered_eq[eq] {
                        row[p + src_x] - z_mean[p + src_x]
                    } else {
                        row[p + src_x]
                    };
                    u_n[eq] * xk
                }
                ParamRole::Intercept { eq } => u_n[eq],
                ParamRole::ExogMean { x } => u_x[x],
                ParamRole::ErrVar { eq } => -0.5 * (m_inv[eq * p + eq] - u_n[eq] * u_n[eq]),
                ParamRole::ExogVar { x } => -0.5 * (p_inv[x * q + x] - u_x[x] * u_x[x]),
                ParamRole::ErrCov { i: ei, j: ej } => -(m_inv[ei * p + ej] - u_n[ei] * u_n[ej]),
                ParamRole::ExogCov { i: a, j: b } => -(p_inv[a * q + b] - u_x[a] * u_x[b]),
            };
        }
        scores[i * nf..(i + 1) * nf].copy_from_slice(&layout.project_grad(&g_full));
    }
    Ok(scores)
}

/// Exact scale- and shift-invariant Satorra-Bentler (1994) scaled VCE (`e(V)`) and scaled
/// model/baseline chi-square scaling factors (`e(sbc_ms)`, `e(sbc_bs)`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn compute_sbentler(
    layout: &SemParamLayout,
    theta_full: &[f64],
    z_data: &[f64],
    w_vec: &[f64],
    w_sum: f64,
    z_mean: &[f64],
    s_zz: &[f64],
    d_scale: &[f64],
    centered_eq: &[bool],
    j_unc: &[f64],
    nomeans: bool,
    df_ms: isize,
    df_bs: isize,
) -> Result<SbentlerResult, SessionError> {
    let (p_o, q_o, nf) = (layout.p_o, layout.q_o, layout.n_free);
    let d = p_o + q_o;
    let n = w_vec.len();
    let mut v_idx: Vec<(usize, usize)> = Vec::with_capacity(d * (d + 1) / 2);
    for col in 0..d {
        for row in col..d {
            v_idx.push((row, col));
        }
    }
    let mc = v_idx.len();
    let m = if nomeans { mc } else { mc + d };

    // Standardize moments by sample SDs `sd_z` so W(R), Gamma_tilde, and Delta_tilde are O(1)
    // regardless of variable units (exact cancellation leaves tr(U*Gamma) and V_SB unchanged).
    let sd_z: Vec<f64> = (0..d).map(|j| s_zz[j * d + j].max(1e-300).sqrt()).collect();
    let mut c_mom = vec![0.0; m];
    for (a, &(i, j)) in v_idx.iter().enumerate() {
        c_mom[a] = sd_z[i] * sd_z[j];
    }
    if !nomeans {
        c_mom[mc..m].copy_from_slice(&sd_z);
    }
    let mut corr = vec![0.0; d * d];
    for i in 0..d {
        corr[i * d + i] = 1.0;
        for j in (i + 1)..d {
            let v = s_zz[i * d + j] / (sd_z[i] * sd_z[j]);
            corr[i * d + j] = v;
            corr[j * d + i] = v;
        }
    }
    let (r_inv, _) = cholesky_inv_logdet(&corr, d)
        .ok_or_else(|| SessionError::runtime(430, "singular sample correlation matrix"))?;

    let mut w_mat = vec![0.0; m * m];
    for (a, &(i, j)) in v_idx.iter().enumerate() {
        let mi = if i == j { 1.0 } else { 2.0 };
        for (b, &(k, l)) in v_idx.iter().enumerate().skip(a) {
            let mk = if k == l { 1.0 } else { 2.0 };
            let val = 0.25
                * mi
                * mk
                * (r_inv[i * d + k] * r_inv[j * d + l] + r_inv[i * d + l] * r_inv[j * d + k]);
            w_mat[a * m + b] = val;
            w_mat[b * m + a] = val;
        }
    }
    if !nomeans {
        for i in 0..d {
            for j in 0..d {
                w_mat[(mc + i) * m + (mc + j)] = r_inv[i * d + j];
            }
        }
    }

    // Empirical moment covariance Gamma_tilde (divisor w_sum).
    let mut gamma = vec![0.0; m * m];
    let mut dz = vec![0.0; d];
    let mut u_row = vec![0.0; m];
    for r in 0..n {
        let (wi, row) = (w_vec[r], &z_data[r * d..(r + 1) * d]);
        for j in 0..d {
            dz[j] = (row[j] - z_mean[j]) / sd_z[j];
        }
        for (a, &(i, j)) in v_idx.iter().enumerate() {
            u_row[a] = dz[i] * dz[j] - corr[i * d + j];
        }
        if !nomeans {
            u_row[mc..m].copy_from_slice(&dz);
        }
        for a in 0..m {
            let wu = wi * u_row[a];
            for b in a..m {
                gamma[a * m + b] += wu * u_row[b];
            }
        }
    }
    for a in 0..m {
        for b in a..m {
            let v = gamma[a * m + b] / w_sum;
            gamma[a * m + b] = v;
            gamma[b * m + a] = v;
        }
    }

    // Exact analytical scaled moment Jacobian Delta_tilde (m x nf) in centered coordinates.
    let delta = eval_moment_jacobian_centered(
        layout,
        theta_full,
        z_mean,
        d_scale,
        centered_eq,
        &v_idx,
        &c_mom,
        nomeans,
    )?;

    let (v_free, u_model) = if nf == 0 {
        (Vec::new(), w_mat.clone())
    } else {
        let dt_w = matmul(&transpose(&delta, m, nf), &w_mat, nf, m, m);
        let mut a_mat = matmul(&dt_w, &delta, nf, m, nf);
        symmetrize(&mut a_mat, nf);
        let no_bnd = vec![false; nf];
        let (a_inv, _) = invert_oim_psd(&a_mat, nf, &no_bnd, 0);
        let w_d = matmul(&w_mat, &delta, m, m, nf);
        let proj = matmul(&matmul(&w_d, &a_inv, m, nf, nf), &dt_w, m, nf, m);
        let u_m: Vec<f64> = w_mat.iter().zip(&proj).map(|(w, pr)| w - pr).collect();

        let mid = matmul(&matmul(&dt_w, &gamma, nf, m, m), &w_d, nf, m, nf);
        let v_u = matmul(&matmul(&a_inv, &mid, nf, nf, nf), &a_inv, nf, nf, nf);
        let denom = (w_sum - 1.0).max(1.0);
        let mut v_c = vec![0.0; nf * nf];
        for a in 0..nf {
            for b in 0..nf {
                v_c[a * nf + b] = d_scale[a] * v_u[a * nf + b] * d_scale[b] / denom;
            }
        }
        symmetrize(&mut v_c, nf);
        let mut v_f = matmul(
            &matmul(j_unc, &v_c, nf, nf, nf),
            &transpose(j_unc, nf, nf),
            nf,
            nf,
            nf,
        );
        symmetrize(&mut v_f, nf);
        (v_f, u_m)
    };

    let sbc_ms = if df_ms > 0 {
        let tr: f64 = u_model
            .iter()
            .zip(&gamma)
            .map(|(u_ij, g_ij)| u_ij * g_ij)
            .sum();
        tr / (df_ms as f64)
    } else {
        0.0
    };

    // Baseline model Satorra-Bentler scaling factor `sbc_bs`.
    let sbc_bs = if df_bs > 0 {
        let mut base_cols: Vec<usize> = Vec::new();
        for (a, &(i, j)) in v_idx.iter().enumerate() {
            if (i < p_o && i == j) || (i >= p_o && j >= p_o) {
                base_cols.push(a);
            }
        }
        if !nomeans {
            for i in 0..d {
                base_cols.push(mc + i);
            }
        }
        let nb = base_cols.len();
        let mut w_bb = vec![0.0; nb * nb];
        let mut w_mb = vec![0.0; m * nb];
        for (ca, &ia) in base_cols.iter().enumerate() {
            for r in 0..m {
                w_mb[r * nb + ca] = w_mat[r * m + ia];
            }
            for (cb, &ib) in base_cols.iter().enumerate() {
                w_bb[ca * nb + cb] = w_mat[ia * m + ib];
            }
        }
        let no_bnd = vec![false; nb];
        let (w_bb_inv, _) = invert_oim_psd(&w_bb, nb, &no_bnd, 0);
        let proj_b = matmul(
            &matmul(&w_mb, &w_bb_inv, m, nb, nb),
            &transpose(&w_mb, m, nb),
            m,
            nb,
            m,
        );
        let tr_b: f64 = w_mat
            .iter()
            .zip(&proj_b)
            .zip(&gamma)
            .map(|((w, pr), g)| (w - pr) * g)
            .sum();
        tr_b / (df_bs as f64)
    } else {
        0.0
    };

    Ok(SbentlerResult {
        v_free,
        sbc_ms,
        sbc_bs,
    })
}

/// Exact analytical moment Jacobian `Delta_tilde = C_mom^{-1} * d(vech(Sigma), mu)/d(psi) * D_scale`
/// in centered intercept coordinates (zero finite differences).
#[allow(clippy::too_many_arguments)]
fn eval_moment_jacobian_centered(
    layout: &SemParamLayout,
    theta_full: &[f64],
    z_mean: &[f64],
    d_scale: &[f64],
    centered_eq: &[bool],
    v_idx: &[(usize, usize)],
    c_mom: &[f64],
    nomeans: bool,
) -> Result<Vec<f64>, SessionError> {
    let (p, p_o, q, q_o, nf) = (layout.p, layout.p_o, layout.q, layout.q_o, layout.n_free);
    let d_o = p_o + q_o;
    let mc = v_idx.len();
    let m = if nomeans { mc } else { mc + d_o };
    if nf == 0 {
        return Ok(Vec::new());
    }
    let u = layout.unpack_matrices(theta_full);
    let (a_inv, _) = lu_inv_logabsdet(&identity_minus(&u.b_mat, p), p)
        .ok_or_else(|| SessionError::runtime(430, "singular structural matrix"))?;
    let r_mat = if q > 0 {
        matmul(&a_inv, &u.g_mat, p, p, q)
    } else {
        Vec::new()
    };
    let sig_yx = if q > 0 {
        matmul(&r_mat, &u.phi, p, q, q)
    } else {
        Vec::new()
    };
    let mut inner = u.psi.clone();
    if q > 0 {
        let gphigt = matmul(
            &matmul(&u.g_mat, &u.phi, p, q, q),
            &transpose(&u.g_mat, p, q),
            p,
            q,
            p,
        );
        for (a, b) in inner.iter_mut().zip(&gphigt) {
            *a += *b;
        }
    }
    let sig_yy = matmul(
        &matmul(&a_inv, &inner, p, p, p),
        &transpose(&a_inv, p, p),
        p,
        p,
        p,
    );
    let mut mu_y = vec![0.0; p];
    if !nomeans {
        let rhs: Vec<f64> = (0..p)
            .map(|i| u.alpha[i] + (0..q).map(|k| u.g_mat[i * q + k] * u.mu_x[k]).sum::<f64>())
            .collect();
        for i in 0..p {
            mu_y[i] = (0..p).map(|j| a_inv[i * p + j] * rhs[j]).sum();
        }
    }

    let mut delta = vec![0.0; m * nf];
    for (role, slot) in layout.roles.iter().zip(&layout.slots) {
        let SlotKind::Free(fi) = *slot else {
            continue;
        };
        let sc = d_scale[fi];
        for (a, &(row_i, col_j)) in v_idx.iter().enumerate() {
            let d_cov = match *role {
                ParamRole::Beta { eq, src_y } => {
                    if row_i < p_o && col_j < p_o {
                        a_inv[row_i * p + eq] * sig_yy[src_y * p + col_j]
                            + sig_yy[row_i * p + src_y] * a_inv[col_j * p + eq]
                    } else if row_i >= p_o && col_j < p_o {
                        a_inv[col_j * p + eq] * sig_yx[src_y * q + (row_i - p_o)]
                    } else {
                        0.0
                    }
                }
                ParamRole::Gamma { eq, src_x } => {
                    if row_i < p_o && col_j < p_o {
                        a_inv[row_i * p + eq] * sig_yx[col_j * q + src_x]
                            + sig_yx[row_i * q + src_x] * a_inv[col_j * p + eq]
                    } else if row_i >= p_o && col_j < p_o {
                        a_inv[col_j * p + eq] * u.phi[src_x * q + (row_i - p_o)]
                    } else {
                        0.0
                    }
                }
                ParamRole::ErrVar { eq } => {
                    if row_i < p_o && col_j < p_o {
                        a_inv[row_i * p + eq] * a_inv[col_j * p + eq]
                    } else {
                        0.0
                    }
                }
                ParamRole::ErrCov { i, j } => {
                    if row_i < p_o && col_j < p_o {
                        a_inv[row_i * p + i] * a_inv[col_j * p + j]
                            + a_inv[row_i * p + j] * a_inv[col_j * p + i]
                    } else {
                        0.0
                    }
                }
                ParamRole::ExogVar { x } => {
                    if row_i < p_o && col_j < p_o {
                        r_mat[row_i * q + x] * r_mat[col_j * q + x]
                    } else if row_i >= p_o && col_j < p_o {
                        if row_i - p_o == x {
                            r_mat[col_j * q + x]
                        } else {
                            0.0
                        }
                    } else if row_i - p_o == x && col_j - p_o == x {
                        1.0
                    } else {
                        0.0
                    }
                }
                ParamRole::ExogCov { i, j } => {
                    if row_i < p_o && col_j < p_o {
                        r_mat[row_i * q + i] * r_mat[col_j * q + j]
                            + r_mat[row_i * q + j] * r_mat[col_j * q + i]
                    } else if row_i >= p_o && col_j < p_o {
                        let k = row_i - p_o;
                        (if k == j { r_mat[col_j * q + i] } else { 0.0 })
                            + (if k == i { r_mat[col_j * q + j] } else { 0.0 })
                    } else {
                        let (ra, rb) = (row_i - p_o, col_j - p_o);
                        if (ra == i && rb == j) || (ra == j && rb == i) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                }
                ParamRole::Intercept { .. } | ParamRole::ExogMean { .. } => 0.0,
            };
            if d_cov != 0.0 {
                delta[a * nf + fi] += d_cov * sc / c_mom[a];
            }
        }
        if !nomeans {
            match *role {
                ParamRole::Beta { eq, src_y } => {
                    let mult = if centered_eq[eq] && src_y < p_o {
                        mu_y[src_y] - z_mean[src_y]
                    } else {
                        mu_y[src_y]
                    };
                    for i in 0..p_o {
                        delta[(mc + i) * nf + fi] += a_inv[i * p + eq] * mult * sc / c_mom[mc + i];
                    }
                }
                ParamRole::Gamma { eq, src_x } => {
                    let mult = if centered_eq[eq] && src_x < q_o {
                        u.mu_x[src_x] - z_mean[p_o + src_x]
                    } else {
                        u.mu_x[src_x]
                    };
                    for i in 0..p_o {
                        delta[(mc + i) * nf + fi] += a_inv[i * p + eq] * mult * sc / c_mom[mc + i];
                    }
                }
                ParamRole::Intercept { eq } => {
                    for i in 0..p_o {
                        delta[(mc + i) * nf + fi] += a_inv[i * p + eq] * sc / c_mom[mc + i];
                    }
                }
                ParamRole::ExogMean { x } => {
                    for i in 0..p_o {
                        delta[(mc + i) * nf + fi] += r_mat[i * q + x] * sc / c_mom[mc + i];
                    }
                    if x < q_o {
                        delta[(mc + p_o + x) * nf + fi] += sc / c_mom[mc + p_o + x];
                    }
                }
                _ => {}
            }
        }
    }
    Ok(delta)
}

fn eval_std_components(
    layout: &SemParamLayout,
    theta: &[f64],
    s_xx: &[f64],
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let (p, q, q_o) = (layout.p, layout.q, layout.q_o);
    let u = layout.unpack_matrices(theta);
    let mut exog_cov = u.phi.clone();
    if !layout.noxconditional && q_o > 0 {
        for a in 0..q_o {
            for b in 0..q_o {
                exog_cov[a * q + b] = s_xx[a * q_o + b];
            }
        }
    }
    let (a_inv, _) = lu_inv_logabsdet(&identity_minus(&u.b_mat, p), p)?;
    // Sigma_yy = A * (Gamma * Phi * Gamma' + Psi) * A'
    let mut inner = u.psi.clone();
    if q > 0 {
        let gsg = matmul(
            &matmul(&u.g_mat, &exog_cov, p, q, q),
            &transpose(&u.g_mat, p, q),
            p,
            q,
            p,
        );
        for (a, b) in inner.iter_mut().zip(&gsg) {
            *a += *b;
        }
    }
    let sig_yy = matmul(
        &matmul(&a_inv, &inner, p, p, p),
        &transpose(&a_inv, p, p),
        p,
        p,
        p,
    );
    let sd_y: Vec<f64> = (0..p)
        .map(|i| {
            let v = sig_yy[i * p + i];
            if v > 0.0 { v.sqrt() } else { 0.0 }
        })
        .collect();
    let sd_x: Vec<f64> = (0..q)
        .map(|k| {
            let v = exog_cov[k * q + k];
            if v > 0.0 { v.sqrt() } else { 0.0 }
        })
        .collect();
    let b_std = layout
        .roles
        .iter()
        .zip(theta)
        .map(|(role, &val)| match *role {
            ParamRole::Beta { eq, src_y } => {
                if sd_y[eq] > 0.0 {
                    val * sd_y[src_y] / sd_y[eq]
                } else {
                    f64::NAN
                }
            }
            ParamRole::Gamma { eq, src_x } => {
                if sd_y[eq] > 0.0 {
                    val * sd_x[src_x] / sd_y[eq]
                } else {
                    f64::NAN
                }
            }
            ParamRole::Intercept { eq } => {
                if sd_y[eq] > 0.0 {
                    val / sd_y[eq]
                } else {
                    f64::NAN
                }
            }
            ParamRole::ExogMean { x } => {
                if sd_x[x] > 0.0 {
                    val / sd_x[x]
                } else {
                    f64::NAN
                }
            }
            ParamRole::ErrVar { eq } => {
                if sd_y[eq] > 0.0 {
                    val / (sd_y[eq] * sd_y[eq])
                } else {
                    f64::NAN
                }
            }
            ParamRole::ExogVar { x } => {
                if sd_x[x] > 0.0 {
                    1.0
                } else {
                    f64::NAN
                }
            }
            ParamRole::ErrCov { i, j } => {
                let prod = u.psi[i * p + i] * u.psi[j * p + j];
                if prod > 0.0 { val / prod.sqrt() } else { 0.0 }
            }
            ParamRole::ExogCov { i, j } => {
                let prod = exog_cov[i * q + i] * exog_cov[j * q + j];
                if prod > 0.0 { val / prod.sqrt() } else { 0.0 }
            }
        })
        .collect();
    Some((b_std, a_inv, sd_y))
}

fn compute_standardized_and_vce(
    layout: &SemParamLayout,
    theta_full: &[f64],
    v_full: &[f64],
    s_xx: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), SessionError> {
    let (p, k) = (layout.p, theta_full.len());
    let (b_std, a0, sd_y0) = eval_std_components(layout, theta_full, s_xx)
        .ok_or_else(|| SessionError::runtime(430, "failed to standardize sem estimates"))?;
    // Total effects matrix T0 = (I - B0)^{-1} - I used by Stata 19.5 in the scale-ratio
    // derivative term of standardized endogenous-to-endogenous Jacobian rows.
    let mut t0 = a0;
    for i in 0..p {
        t0[i * p + i] -= 1.0;
    }

    let mut jac = vec![0.0; k * k];
    let (mut tp, mut tm) = (theta_full.to_vec(), theta_full.to_vec());
    for j in 0..k {
        if v_full[j * k + j] <= 0.0 {
            continue;
        }
        let base = theta_full[j].abs().max(v_full[j * k + j].sqrt());
        let h = 1e-7 * if base > 0.0 { base } else { 1.0 };
        tp[j] = theta_full[j] + h;
        tm[j] = theta_full[j] - h;
        if let (Some((sp, _, sdyp)), Some((sm, _, sdym))) = (
            eval_std_components(layout, &tp, s_xx),
            eval_std_components(layout, &tm, s_xx),
        ) {
            let inv2h = 0.5 / h;
            for (i, role) in layout.roles.iter().enumerate() {
                let d_ij = match *role {
                    ParamRole::Beta { eq, src_y } => {
                        if sd_y0[eq] > 0.0 && sdyp[eq] > 0.0 && sdym[eq] > 0.0 {
                            let direct = if i == j {
                                sd_y0[src_y] / sd_y0[eq]
                            } else {
                                0.0
                            };
                            let dratio = (sdyp[src_y] / sdyp[eq] - sdym[src_y] / sdym[eq]) * inv2h;
                            direct + t0[eq * p + src_y] * dratio
                        } else {
                            0.0
                        }
                    }
                    _ => {
                        if sp[i].is_finite() && sm[i].is_finite() {
                            (sp[i] - sm[i]) * inv2h
                        } else {
                            0.0
                        }
                    }
                };
                jac[i * k + j] = if d_ij.is_finite() { d_ij } else { 0.0 };
            }
        }
        tp[j] = theta_full[j];
        tm[j] = theta_full[j];
    }
    let mut v_std = matmul(
        &matmul(&jac, v_full, k, k, k),
        &transpose(&jac, k, k),
        k,
        k,
        k,
    );
    symmetrize(&mut v_std, k);
    Ok((b_std, v_std))
}

// ---------------------------------------------------------------------------------------------
// Small-matrix statistics, Cholesky & LU utilities
// ---------------------------------------------------------------------------------------------

fn weighted_mean_and_cov(
    z_data: &[f64],
    w_vec: &[f64],
    w_sum: f64,
    d: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = w_vec.len();
    if n == 0 {
        return (vec![0.0; d], vec![0.0; d * d]);
    }
    // Shift by row 0 before accumulating so variables with huge location offsets and tiny
    // variance (e.g. `1e6 + 1e-8 * x`) suffer zero catastrophic cancellation.
    let z0 = &z_data[..d];
    let mut d_mean = vec![0.0; d];
    for i in 0..n {
        let (wi, row) = (w_vec[i], &z_data[i * d..(i + 1) * d]);
        for j in 0..d {
            d_mean[j] += wi * (row[j] - z0[j]);
        }
    }
    for dm in &mut d_mean {
        *dm /= w_sum;
    }
    let mean: Vec<f64> = (0..d).map(|j| z0[j] + d_mean[j]).collect();
    let mut cov = vec![0.0; d * d];
    for i in 0..n {
        let (wi, row) = (w_vec[i], &z_data[i * d..(i + 1) * d]);
        for a in 0..d {
            let da = (row[a] - z0[a]) - d_mean[a];
            for b in a..d {
                cov[a * d + b] += wi * da * ((row[b] - z0[b]) - d_mean[b]);
            }
        }
    }
    for a in 0..d {
        for b in a..d {
            let v = cov[a * d + b] / w_sum;
            cov[a * d + b] = v;
            cov[b * d + a] = v;
        }
    }
    (mean, cov)
}

fn sym_matrix(n: usize, stripes: &[(String, String)], vals: &[f64]) -> StataMatrix {
    StataMatrix {
        rows: n,
        cols: n,
        row_stripes: stripes.to_vec(),
        col_stripes: stripes.to_vec(),
        values: vals.iter().copied().map(MatrixCell::Finite).collect(),
        notes: Default::default(),
    }
}

fn row_vec_matrix(row_name: &str, col_stripes: &[(String, String)], vals: &[f64]) -> StataMatrix {
    StataMatrix {
        rows: 1,
        cols: vals.len(),
        row_stripes: vec![(String::new(), row_name.to_string())],
        col_stripes: col_stripes.to_vec(),
        values: vals
            .iter()
            .copied()
            .map(|v| {
                if v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
        notes: Default::default(),
    }
}

fn cholesky_inv_logdet_scaled(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    if n == 0 {
        return Some((Vec::new(), 0.0));
    }
    let mut sd = vec![0.0; n];
    let mut log_sd_sum = 0.0;
    for i in 0..n {
        let d_ii = a[i * n + i];
        if !d_ii.is_finite() || d_ii <= 0.0 {
            return None;
        }
        sd[i] = d_ii.sqrt();
        log_sd_sum += sd[i].ln();
    }
    let mut r = vec![0.0; n * n];
    for i in 0..n {
        r[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let v = a[i * n + j] / (sd[i] * sd[j]);
            if !v.is_finite() {
                return None;
            }
            r[i * n + j] = v;
            r[j * n + i] = v;
        }
    }
    let (r_inv, r_logdet) = cholesky_inv_logdet(&r, n)?;
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let v = r_inv[i * n + j] / (sd[i] * sd[j]);
            inv[i * n + j] = v;
            inv[j * n + i] = v;
        }
    }
    Some((inv, r_logdet + 2.0 * log_sd_sum))
}

fn cholesky_inv_logdet(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    if n == 0 {
        return Some((Vec::new(), 0.0));
    }
    let mut l = vec![0.0; n * n];
    let mut logdet = 0.0;
    for i in 0..n {
        for j in 0..=i {
            let sum = a[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            if i == j {
                if sum <= 1e-14 || !sum.is_finite() {
                    return None;
                }
                let diag = sum.sqrt();
                l[i * n + i] = diag;
                logdet += 2.0 * diag.ln();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut linv = vec![0.0; n * n];
    for i in 0..n {
        linv[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let s: f64 = (j..i).map(|k| l[i * n + k] * linv[k * n + j]).sum();
            linv[i * n + j] = -s / l[i * n + i];
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let s: f64 = (j..n).map(|k| linv[k * n + i] * linv[k * n + j]).sum();
            inv[i * n + j] = s;
            inv[j * n + i] = s;
        }
    }
    Some((inv, logdet))
}

fn lu_inv_logabsdet(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    if n == 0 {
        return Some((Vec::new(), 0.0));
    }
    let mut aug = vec![0.0; n * 2 * n];
    for i in 0..n {
        aug[i * 2 * n..i * 2 * n + n].copy_from_slice(&a[i * n..(i + 1) * n]);
        aug[i * 2 * n + n + i] = 1.0;
    }
    let mut logabsdet = 0.0;
    for col in 0..n {
        let (mut piv_row, mut piv_abs) = (col, aug[col * 2 * n + col].abs());
        for r in (col + 1)..n {
            let v = aug[r * 2 * n + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if piv_abs < 1e-12 || !piv_abs.is_finite() {
            return None;
        }
        if piv_row != col {
            for c in 0..(2 * n) {
                aug.swap(col * 2 * n + c, piv_row * 2 * n + c);
            }
        }
        let diag = aug[col * 2 * n + col];
        logabsdet += diag.abs().ln();
        let inv_d = 1.0 / diag;
        for c in col..(2 * n) {
            aug[col * 2 * n + c] *= inv_d;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = aug[r * 2 * n + col];
            if f != 0.0 {
                for c in col..(2 * n) {
                    aug[r * 2 * n + c] -= f * aug[col * 2 * n + c];
                }
            }
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n..(i + 1) * n].copy_from_slice(&aug[i * 2 * n + n..(i + 1) * 2 * n]);
    }
    Some((inv, logabsdet))
}

// ---------------------------------------------------------------------------------------------
// Full-Information Maximum Likelihood (`method(mlmv)`) engine for missing-value SEM
// ---------------------------------------------------------------------------------------------

struct MlmvPattern {
    obs_idx: Vec<usize>,
    mis_idx: Vec<usize>,
    w_sum: f64,
    mean: Vec<f64>,
    scatter: Vec<f64>,
    row_indices: Vec<usize>,
}

fn build_mlmv_patterns(
    z_opt: &[Option<f64>],
    w_vec: &[f64],
    d: usize,
) -> Result<Vec<MlmvPattern>, SessionError> {
    let n = w_vec.len();
    let mut groups: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let mut obs = Vec::with_capacity(d);
        for j in 0..d {
            if z_opt[i * d + j].is_some() {
                obs.push(j);
            }
        }
        if !obs.is_empty() {
            groups.entry(obs).or_default().push(i);
        }
    }
    if groups.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let mut out = Vec::with_capacity(groups.len());
    for (obs_idx, row_indices) in groups {
        let k = obs_idx.len();
        let mis_idx: Vec<usize> = (0..d).filter(|j| !obs_idx.contains(j)).collect();
        let w_sum: f64 = row_indices.iter().map(|&i| w_vec[i]).sum();
        let i0 = row_indices[0];
        let z0: Vec<f64> = obs_idx
            .iter()
            .map(|&col| z_opt[i0 * d + col].expect("observed in pattern"))
            .collect();
        let mut d_mean = vec![0.0; k];
        for &i in &row_indices {
            let wi = w_vec[i];
            for (a, &col) in obs_idx.iter().enumerate() {
                d_mean[a] += wi * (z_opt[i * d + col].expect("observed in pattern") - z0[a]);
            }
        }
        for dm in &mut d_mean {
            *dm /= w_sum;
        }
        let mean: Vec<f64> = (0..k).map(|a| z0[a] + d_mean[a]).collect();
        let mut scatter = vec![0.0; k * k];
        let mut dev = vec![0.0; k];
        for &i in &row_indices {
            let wi = w_vec[i];
            for (a, &col) in obs_idx.iter().enumerate() {
                dev[a] = (z_opt[i * d + col].expect("observed in pattern") - z0[a]) - d_mean[a];
            }
            for a in 0..k {
                let wda = wi * dev[a];
                for b in a..k {
                    scatter[a * k + b] += wda * dev[b];
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                scatter[b * k + a] = scatter[a * k + b];
            }
        }
        out.push(MlmvPattern {
            obs_idx,
            mis_idx,
            w_sum,
            mean,
            scatter,
            row_indices,
        });
    }
    Ok(out)
}

/// Fit saturated multivariate normal `(mu_sat, S_sat, ll_sat)` under FIML via scale- and
/// shift-invariant pattern-grouped EM (closed form when there are no missing values).
#[allow(clippy::too_many_lines)]
fn fit_mvn_fiml_em(
    patterns: &[MlmvPattern],
    z_opt: &[Option<f64>],
    w_vec: &[f64],
    d: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64), SessionError> {
    let n = w_vec.len();
    let w_tot: f64 = patterns.iter().map(|p| p.w_sum).sum();
    if w_tot <= 0.0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if patterns.len() == 1 && patterns[0].obs_idx.len() == d {
        let pat = &patterns[0];
        let s_mat: Vec<f64> = pat.scatter.iter().map(|&v| v / w_tot).collect();
        let Some((_, logdet)) = cholesky_inv_logdet_scaled(&s_mat, d) else {
            return Err(SessionError::runtime(
                430,
                "observed covariance matrix is singular; convergence not achieved",
            ));
        };
        let ll = -0.5 * w_tot * (d as f64 * LN_2PI + logdet + d as f64);
        return Ok((pat.mean.clone(), s_mat, ll));
    }

    // Marginal observed weighted means and SDs for exact coordinate standardization.
    let mut w_obs = vec![0.0; d];
    let mut obs_mean = vec![0.0; d];
    for i in 0..n {
        let wi = w_vec[i];
        for j in 0..d {
            if let Some(v) = z_opt[i * d + j] {
                w_obs[j] += wi;
                obs_mean[j] += wi * v;
            }
        }
    }
    for j in 0..d {
        if w_obs[j] <= 0.0 {
            return Err(SessionError::not_implemented(
                "sem, method(mlmv) with completely unobserved variable",
            ));
        }
        obs_mean[j] /= w_obs[j];
    }
    let mut obs_var = vec![0.0; d];
    for i in 0..n {
        let wi = w_vec[i];
        for j in 0..d {
            if let Some(v) = z_opt[i * d + j] {
                let diff = v - obs_mean[j];
                obs_var[j] += wi * diff * diff;
            }
        }
    }
    let mut obs_sd = vec![0.0; d];
    for j in 0..d {
        let v = obs_var[j] / w_obs[j];
        if v <= 0.0 || !v.is_finite() {
            return Err(SessionError::runtime(
                430,
                "observed variable has zero variance",
            ));
        }
        obs_sd[j] = v.sqrt();
    }

    // Pre-standardize pattern sufficient statistics.
    let std_pats: Vec<(Vec<f64>, Vec<f64>)> = patterns
        .iter()
        .map(|pat| {
            let k = pat.obs_idx.len();
            let mut m = vec![0.0; k];
            for (a, &col) in pat.obs_idx.iter().enumerate() {
                m[a] = (pat.mean[a] - obs_mean[col]) / obs_sd[col];
            }
            let mut sc = vec![0.0; k * k];
            for a in 0..k {
                let sa = obs_sd[pat.obs_idx[a]];
                for b in 0..k {
                    let sb = obs_sd[pat.obs_idx[b]];
                    sc[a * k + b] = pat.scatter[a * k + b] / (sa * sb);
                }
            }
            (m, sc)
        })
        .collect();

    let mut mu = vec![0.0; d];
    let mut sig = vec![0.0; d * d];
    for j in 0..d {
        sig[j * d + j] = 1.0;
    }

    let mut prev_ll = f64::NEG_INFINITY;
    let mut final_ll_std = f64::NEG_INFINITY;
    for iter in 0..4000 {
        let mut sum1 = vec![0.0; d];
        let mut sum2 = vec![0.0; d * d];
        let mut ll_std = 0.0;
        for (pat, (m_std, sc_std)) in patterns.iter().zip(&std_pats) {
            let k = pat.obs_idx.len();
            let m_len = pat.mis_idx.len();
            let w_m = pat.w_sum;

            let mut s_oo = vec![0.0; k * k];
            for a in 0..k {
                let ca = pat.obs_idx[a];
                for b in 0..k {
                    s_oo[a * k + b] = sig[ca * d + pat.obs_idx[b]];
                }
            }
            let Some((k_oo, logdet_oo)) = cholesky_inv_logdet(&s_oo, k) else {
                return Err(SessionError::runtime(
                    430,
                    "saturated covariance matrix is singular; convergence not achieved",
                ));
            };
            let mut r_o = vec![0.0; k];
            for a in 0..k {
                r_o[a] = m_std[a] - mu[pat.obs_idx[a]];
            }
            let mut tr_kt = 0.0;
            for a in 0..k {
                for b in 0..k {
                    let t_ba = sc_std[b * k + a] + w_m * r_o[b] * r_o[a];
                    tr_kt += k_oo[a * k + b] * t_ba;
                }
            }
            ll_std += -0.5 * (w_m * k as f64 * LN_2PI + w_m * logdet_oo + tr_kt);

            let mut z_imp = vec![0.0; d];
            let mut sc_imp = vec![0.0; d * d];
            for a in 0..k {
                z_imp[pat.obs_idx[a]] = m_std[a];
                for b in 0..k {
                    sc_imp[pat.obs_idx[a] * d + pat.obs_idx[b]] = sc_std[a * k + b];
                }
            }
            if m_len > 0 {
                let mut s_mo = vec![0.0; m_len * k];
                for a in 0..m_len {
                    let ma = pat.mis_idx[a];
                    for b in 0..k {
                        s_mo[a * k + b] = sig[ma * d + pat.obs_idx[b]];
                    }
                }
                let b_mo = matmul(&s_mo, &k_oo, m_len, k, k);
                for a in 0..m_len {
                    let ma = pat.mis_idx[a];
                    let shift: f64 = (0..k).map(|b| b_mo[a * k + b] * r_o[b]).sum();
                    z_imp[ma] = mu[ma] + shift;
                }
                let b_sc = matmul(&b_mo, sc_std, m_len, k, k);
                let b_mo_t = transpose(&b_mo, m_len, k);
                let b_sc_bt = matmul(&b_sc, &b_mo_t, m_len, k, m_len);
                let s_om = transpose(&s_mo, m_len, k);
                let b_som = matmul(&b_mo, &s_om, m_len, k, m_len);
                for a in 0..m_len {
                    let ma = pat.mis_idx[a];
                    for b in 0..k {
                        let ob = pat.obs_idx[b];
                        let v = b_sc[a * k + b];
                        sc_imp[ma * d + ob] = v;
                        sc_imp[ob * d + ma] = v;
                    }
                    for b in 0..m_len {
                        let mb = pat.mis_idx[b];
                        let cov_cond = sig[ma * d + mb] - b_som[a * m_len + b];
                        sc_imp[ma * d + mb] = b_sc_bt[a * m_len + b] + w_m * cov_cond;
                    }
                }
            }
            for i in 0..d {
                sum1[i] += w_m * z_imp[i];
                for j in i..d {
                    sum2[i * d + j] += sc_imp[i * d + j] + w_m * z_imp[i] * z_imp[j];
                }
            }
        }
        let mut mu_new = vec![0.0; d];
        for i in 0..d {
            mu_new[i] = sum1[i] / w_tot;
        }
        let mut sig_new = vec![0.0; d * d];
        for i in 0..d {
            for j in i..d {
                let v = sum2[i * d + j] / w_tot - mu_new[i] * mu_new[j];
                sig_new[i * d + j] = v;
                sig_new[j * d + i] = v;
            }
        }
        let mut max_diff = 0.0_f64;
        for i in 0..d {
            max_diff = max_diff.max((mu_new[i] - mu[i]).abs());
            for j in i..d {
                max_diff = max_diff.max((sig_new[i * d + j] - sig[i * d + j]).abs());
            }
        }
        mu = mu_new;
        sig = sig_new;
        final_ll_std = ll_std;
        if iter >= 5
            && (ll_std - prev_ll).abs() <= 1e-13 * (1.0 + ll_std.abs())
            && max_diff <= 1e-10
        {
            break;
        }
        prev_ll = ll_std;
    }

    let mut mu_orig = vec![0.0; d];
    let mut s_orig = vec![0.0; d * d];
    let mut log_jac = 0.0;
    for i in 0..d {
        mu_orig[i] = obs_mean[i] + obs_sd[i] * mu[i];
        log_jac += w_obs[i] * obs_sd[i].ln();
        for j in 0..d {
            s_orig[i * d + j] = obs_sd[i] * obs_sd[j] * sig[i * d + j];
        }
    }
    symmetrize(&mut s_orig, d);
    let ll_orig = final_ll_std - log_jac;
    Ok((mu_orig, s_orig, ll_orig))
}

struct MlmvImplied {
    a_inv: Vec<f64>,
    r_mat: Vec<f64>,
    mu_x_rel: Vec<f64>,
    mu_y_rel: Vec<f64>,
    phi_eff: Vec<f64>,
    sig_yy: Vec<f64>,
    sig_yx: Vec<f64>,
    mu_full_rel: Vec<f64>,
    sig_full: Vec<f64>,
}

/// Check that symmetric covariance matrix `mat` (`n x n`) is admissible: every free diagonal
/// entry is strictly positive, every fixed diagonal entry is non-negative, any zero diagonal
/// has zero off-diagonal entries, and the active submatrix over positive diagonals is SPD.
fn is_psd_valid_cov(mat: &[f64], n: usize, free_diag: &[bool]) -> bool {
    if n == 0 {
        return true;
    }
    let mut active = Vec::with_capacity(n);
    for i in 0..n {
        let d_ii = mat[i * n + i];
        if !d_ii.is_finite() || d_ii < 0.0 {
            return false;
        }
        if d_ii == 0.0 {
            if free_diag[i] {
                return false;
            }
            for j in 0..n {
                if mat[i * n + j] != 0.0 {
                    return false;
                }
            }
        } else {
            active.push(i);
        }
    }
    let m = active.len();
    if m == 0 {
        return true;
    }
    if m == n {
        return cholesky_inv_logdet_scaled(mat, n).is_some();
    }
    let mut sub = vec![0.0; m * m];
    for (a, &ia) in active.iter().enumerate() {
        for (b, &ib) in active.iter().enumerate() {
            sub[a * m + b] = mat[ia * n + ib];
        }
    }
    cholesky_inv_logdet_scaled(&sub, m).is_some()
}

#[allow(clippy::too_many_arguments)]
fn eval_mlmv_implied(
    layout: &SemParamLayout,
    u: &SemUnpacked,
    z_mean: &[f64],
    fixed_mu_x: &[f64],
    fixed_phi: &[f64],
    centered_eq: &[bool],
    centered_exog: &[bool],
    nomeans: bool,
) -> Option<MlmvImplied> {
    let (p, p_o, q, q_o) = (layout.p, layout.p_o, layout.q, layout.q_o);
    let d_o = p_o + q_o;
    let (a_inv, _) = lu_inv_logabsdet(&identity_minus(&u.b_mat, p), p)?;

    let mut phi_eff = u.phi.clone();
    if !layout.noxconditional && q_o > 0 {
        for a in 0..q_o {
            for b in 0..q_o {
                phi_eff[a * q + b] = fixed_phi[a * q_o + b];
            }
        }
    }

    if layout.has_latents() {
        if !is_psd_valid_cov(&u.psi, p, &layout.free_err_var) {
            return None;
        }
        if q > 0 && !is_psd_valid_cov(&phi_eff, q, &layout.free_exog_var) {
            return None;
        }
    } else {
        cholesky_inv_logdet_scaled(&u.psi, p)?;
        if q > 0 {
            cholesky_inv_logdet_scaled(&phi_eff, q)?;
        }
    }

    let r_mat = if q > 0 {
        matmul(&a_inv, &u.g_mat, p, p, q)
    } else {
        Vec::new()
    };
    let sig_yx = if q > 0 {
        matmul(&r_mat, &phi_eff, p, q, q)
    } else {
        Vec::new()
    };
    let a_psi_at = matmul(
        &matmul(&a_inv, &u.psi, p, p, p),
        &transpose(&a_inv, p, p),
        p,
        p,
        p,
    );
    let mut sig_yy = a_psi_at;
    if q > 0 {
        let r_phi_rt = matmul(&sig_yx, &transpose(&r_mat, p, q), p, q, p);
        for (a, b) in sig_yy.iter_mut().zip(&r_phi_rt) {
            *a += *b;
        }
    }
    symmetrize(&mut sig_yy, p);

    let mut sig_full = vec![0.0; d_o * d_o];
    for i in 0..p_o {
        for j in 0..p_o {
            sig_full[i * d_o + j] = sig_yy[i * p + j];
        }
        for k in 0..q_o {
            let v = sig_yx[i * q + k];
            sig_full[i * d_o + (p_o + k)] = v;
            sig_full[(p_o + k) * d_o + i] = v;
        }
    }
    for a in 0..q_o {
        for b in 0..q_o {
            sig_full[(p_o + a) * d_o + (p_o + b)] = phi_eff[a * q + b];
        }
    }

    // Compute implied means directly relative to `z_mean` (`mu_y_rel = mu_y - [ybar_o; 0]`,
    // `mu_x_rel = mu_x - [xbar_o; 0]`) so centered free intercepts/means never add and subtract
    // huge location offsets (preserving full IEEE-754 precision even at `1e6 + 1e-8 * x`).
    let mut mu_x_rel = vec![0.0; q];
    let mut mu_y_rel = vec![0.0; p];
    if !nomeans {
        for k in 0..q_o {
            mu_x_rel[k] = if !layout.noxconditional {
                fixed_mu_x[k] - z_mean[p_o + k]
            } else if centered_exog[k] {
                u.mu_x[k]
            } else {
                u.mu_x[k] - z_mean[p_o + k]
            };
        }
        mu_x_rel[q_o..q].copy_from_slice(&u.mu_x[q_o..q]);
        let mut rhs = vec![0.0; p];
        for i in 0..p {
            let mut a_rel = u.alpha[i];
            if !(i < p_o && centered_eq[i]) {
                if i < p_o {
                    a_rel -= z_mean[i];
                }
                for (j, &zm_j) in z_mean.iter().enumerate().take(p_o) {
                    a_rel += u.b_mat[i * p + j] * zm_j;
                }
                for k in 0..q_o {
                    a_rel += u.g_mat[i * q + k] * z_mean[p_o + k];
                }
            }
            let gx: f64 = (0..q).map(|k| u.g_mat[i * q + k] * mu_x_rel[k]).sum();
            rhs[i] = a_rel + gx;
        }
        for i in 0..p {
            mu_y_rel[i] = (0..p).map(|j| a_inv[i * p + j] * rhs[j]).sum();
        }
    }
    let mut mu_full_rel = Vec::with_capacity(d_o);
    mu_full_rel.extend_from_slice(&mu_y_rel[..p_o]);
    mu_full_rel.extend_from_slice(&mu_x_rel[..q_o]);

    Some(MlmvImplied {
        a_inv,
        r_mat,
        mu_x_rel,
        mu_y_rel,
        phi_eff,
        sig_yy,
        sig_yx,
        mu_full_rel,
        sig_full,
    })
}

/// Exact reverse-mode backpropagation from `(g_mu, g_sig)` on the observed MVN moments
/// `(\mu_{z_o}, \Sigma_{z_o})` to every free SEM parameter (observed or latent) in centered
/// coordinates via zero-padding over latent indices.
fn backprop_mlmv_grad(
    layout: &SemParamLayout,
    imp: &MlmvImplied,
    g_mu: &[f64],
    g_sig: &[f64],
    z_mean: &[f64],
    centered_eq: &[bool],
    nomeans: bool,
) -> Vec<f64> {
    let (p, p_o, q, q_o) = (layout.p, layout.p_o, layout.q, layout.q_o);
    let d_o = p_o + q_o;

    let mut g_yy = vec![0.0; p * p];
    let mut g_yx = vec![0.0; p * q];
    let mut g_xx = vec![0.0; q * q];
    for i in 0..p_o {
        for j in 0..p_o {
            g_yy[i * p + j] = g_sig[i * d_o + j];
        }
        for k in 0..q_o {
            g_yx[i * q + k] = g_sig[i * d_o + (p_o + k)];
        }
    }
    for a in 0..q_o {
        for b in 0..q_o {
            g_xx[a * q + b] = g_sig[(p_o + a) * d_o + (p_o + b)];
        }
    }

    let at = transpose(&imp.a_inv, p, p);
    let at_gyy = matmul(&at, &g_yy, p, p, p);
    let u_y = matmul(&at_gyy, &imp.a_inv, p, p, p);
    let mut w_y = matmul(&at_gyy, &imp.sig_yy, p, p, p);
    let mut w_x = if q > 0 {
        matmul(&at_gyy, &imp.sig_yx, p, p, q)
    } else {
        Vec::new()
    };
    let mut u_x = Vec::new();
    if q > 0 {
        let at_gyx = matmul(&at, &g_yx, p, p, q);
        let b_cross = matmul(&at_gyx, &transpose(&imp.sig_yx, p, q), p, q, p);
        for (a, b) in w_y.iter_mut().zip(&b_cross) {
            *a += *b;
        }
        let g_cross = matmul(&at_gyx, &imp.phi_eff, p, q, q);
        for (a, b) in w_x.iter_mut().zip(&g_cross) {
            *a += *b;
        }
        let rt = transpose(&imp.r_mat, p, q);
        let rt_gyy_r = matmul(&matmul(&rt, &g_yy, q, p, p), &imp.r_mat, q, p, q);
        let rt_gyx = matmul(&rt, &g_yx, q, p, q);
        u_x = vec![0.0; q * q];
        for a in 0..q {
            for b in 0..q {
                u_x[a * q + b] =
                    rt_gyy_r[a * q + b] + rt_gyx[a * q + b] + rt_gyx[b * q + a] + g_xx[a * q + b];
            }
        }
    }
    for v in &mut w_y {
        *v *= 2.0;
    }
    for v in &mut w_x {
        *v *= 2.0;
    }

    let mut v_mu = vec![0.0; p];
    let mut rt_gmu_y = vec![0.0; q];
    if !nomeans {
        for (eq, v_eq) in v_mu.iter_mut().enumerate().take(p) {
            *v_eq = (0..p_o).map(|i| imp.a_inv[i * p + eq] * g_mu[i]).sum();
        }
        for (k, r_k) in rt_gmu_y.iter_mut().enumerate().take(q) {
            *r_k = (0..p_o).map(|i| imp.r_mat[i * q + k] * g_mu[i]).sum();
        }
    }

    let g_full: Vec<f64> = layout
        .roles
        .iter()
        .map(|role| match *role {
            ParamRole::Beta { eq, src_y } => {
                let mean_part = if nomeans {
                    0.0
                } else {
                    let y_eff = if centered_eq[eq] || src_y >= p_o {
                        imp.mu_y_rel[src_y]
                    } else {
                        imp.mu_y_rel[src_y] + z_mean[src_y]
                    };
                    v_mu[eq] * y_eff
                };
                w_y[eq * p + src_y] + mean_part
            }
            ParamRole::Gamma { eq, src_x } => {
                let mean_part = if nomeans {
                    0.0
                } else {
                    let x_eff = if centered_eq[eq] || src_x >= q_o {
                        imp.mu_x_rel[src_x]
                    } else {
                        imp.mu_x_rel[src_x] + z_mean[p_o + src_x]
                    };
                    v_mu[eq] * x_eff
                };
                w_x[eq * q + src_x] + mean_part
            }
            ParamRole::Intercept { eq } => {
                if nomeans {
                    0.0
                } else {
                    v_mu[eq]
                }
            }
            ParamRole::ExogMean { x } => {
                if nomeans {
                    0.0
                } else {
                    rt_gmu_y[x] + if x < q_o { g_mu[p_o + x] } else { 0.0 }
                }
            }
            ParamRole::ErrVar { eq } => u_y[eq * p + eq],
            ParamRole::ErrCov { i, j } => 2.0 * u_y[i * p + j],
            ParamRole::ExogVar { x } => u_x[x * q + x],
            ParamRole::ExogCov { i, j } => 2.0 * u_x[i * q + j],
        })
        .collect();
    layout.project_grad(&g_full)
}

struct MlmvProblem<'a> {
    layout: &'a SemParamLayout,
    patterns: &'a [MlmvPattern],
    z_mean: &'a [f64],
    fixed_mu_x: &'a [f64],
    fixed_phi: &'a [f64],
    d_scale: &'a [f64],
    centered_eq: &'a [bool],
    centered_exog: &'a [bool],
    nomeans: bool,
}

impl MlmvProblem<'_> {
    fn eval_ll_and_grad_free(&self, phi: &[f64]) -> Option<(f64, Vec<f64>)> {
        let d = self.layout.p_o + self.layout.q_o;
        let theta = self.layout.expand_params(phi);
        let u = self.layout.unpack_matrices(&theta);
        let imp = eval_mlmv_implied(
            self.layout,
            &u,
            self.z_mean,
            self.fixed_mu_x,
            self.fixed_phi,
            self.centered_eq,
            self.centered_exog,
            self.nomeans,
        )?;

        let mut ll = 0.0;
        let mut g_mu = vec![0.0; d];
        let mut g_sig = vec![0.0; d * d];
        for pat in self.patterns {
            let k = pat.obs_idx.len();
            let w_m = pat.w_sum;
            let mut sig_m = vec![0.0; k * k];
            for a in 0..k {
                let ca = pat.obs_idx[a];
                for b in 0..k {
                    sig_m[a * k + b] = imp.sig_full[ca * d + pat.obs_idx[b]];
                }
            }
            let (k_m, logdet_m) = cholesky_inv_logdet_scaled(&sig_m, k)?;
            let mut r_m = vec![0.0; k];
            if !self.nomeans {
                for (a, r_a) in r_m.iter_mut().enumerate().take(k) {
                    let col = pat.obs_idx[a];
                    *r_a = (pat.mean[a] - self.z_mean[col]) - imp.mu_full_rel[col];
                }
            }
            let mut t_m = pat.scatter.clone();
            if !self.nomeans {
                for a in 0..k {
                    for b in 0..k {
                        t_m[a * k + b] += w_m * r_m[a] * r_m[b];
                    }
                }
            }
            let tr_kt: f64 = (0..k)
                .flat_map(|a| (0..k).map(move |b| (a, b)))
                .map(|(a, b)| k_m[a * k + b] * t_m[b * k + a])
                .sum();
            ll += -0.5 * (w_m * k as f64 * LN_2PI + w_m * logdet_m + tr_kt);

            if !self.nomeans {
                for a in 0..k {
                    let kr: f64 = (0..k).map(|b| k_m[a * k + b] * r_m[b]).sum();
                    g_mu[pat.obs_idx[a]] += w_m * kr;
                }
            }
            let ktk = matmul(&matmul(&k_m, &t_m, k, k, k), &k_m, k, k, k);
            for a in 0..k {
                let ca = pat.obs_idx[a];
                for b in 0..k {
                    let cb = pat.obs_idx[b];
                    g_sig[ca * d + cb] += 0.5 * (ktk[a * k + b] - w_m * k_m[a * k + b]);
                }
            }
        }
        if !ll.is_finite() {
            return None;
        }
        symmetrize(&mut g_sig, d);
        let g_free = backprop_mlmv_grad(
            self.layout,
            &imp,
            &g_mu,
            &g_sig,
            self.z_mean,
            self.centered_eq,
            self.nomeans,
        );
        Some((ll, g_free))
    }

    fn eval_scaled_ll_grad(&self, u: &[f64]) -> Option<(f64, Vec<f64>)> {
        let phi: Vec<f64> = u
            .iter()
            .zip(self.d_scale)
            .map(|(&ui, &sc)| ui * sc)
            .collect();
        let (ll, g_phi) = self.eval_ll_and_grad_free(&phi)?;
        let g_u = g_phi
            .iter()
            .zip(self.d_scale)
            .map(|(&gi, &sc)| gi * sc)
            .collect();
        Some((ll, g_u))
    }

    fn eval_neg_hessian_scaled(&self, u: &[f64]) -> Vec<f64> {
        let nf = u.len();
        let mut neg_h = vec![0.0; nf * nf];
        let Some((_, g0)) = self.eval_scaled_ll_grad(u) else {
            return neg_h;
        };
        let mut work = u.to_vec();
        for j in 0..nf {
            let mut h = 1e-6 * (1.0 + u[j].abs());
            let mut filled = false;
            for _ in 0..5 {
                work[j] = u[j] + h;
                let gp = self.eval_scaled_ll_grad(&work).map(|(_, g)| g);
                work[j] = u[j] - h;
                let gm = self.eval_scaled_ll_grad(&work).map(|(_, g)| g);
                work[j] = u[j];
                match (gp, gm) {
                    (Some(g_plus), Some(g_minus)) => {
                        for i in 0..nf {
                            neg_h[i * nf + j] = -(g_plus[i] - g_minus[i]) / (2.0 * h);
                        }
                        filled = true;
                        break;
                    }
                    (Some(g_plus), None) => {
                        for i in 0..nf {
                            neg_h[i * nf + j] = -(g_plus[i] - g0[i]) / h;
                        }
                        filled = true;
                        break;
                    }
                    (None, Some(g_minus)) => {
                        for i in 0..nf {
                            neg_h[i * nf + j] = -(g0[i] - g_minus[i]) / h;
                        }
                        filled = true;
                        break;
                    }
                    (None, None) => {
                        h *= 0.1;
                    }
                }
            }
            if !filled {
                neg_h[j * nf + j] = 1.0;
            }
        }
        symmetrize(&mut neg_h, nf);
        neg_h
    }
}

impl MlProblem for MlmvProblem<'_> {
    fn dim(&self) -> usize {
        self.layout.n_free
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.eval_scaled_ll_grad(b)
            .map_or(f64::NEG_INFINITY, |(ll, _)| ll)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        match self.eval_scaled_ll_grad(b) {
            Some((ll, grad)) => {
                let neg_h = self.eval_neg_hessian_scaled(b);
                MlDerivs { ll, grad, neg_h }
            }
            None => MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; self.layout.n_free],
                neg_h: vec![0.0; self.layout.n_free * self.layout.n_free],
            },
        }
    }
}

/// Moment-based starting values for `method(mlmv)` using the saturated FIML mean `z_mean` and
/// covariance `s_zz` (works even with zero complete cases and arbitrary variable scales).
fn initialize_sem_params_from_moments(
    layout: &SemParamLayout,
    z_mean: &[f64],
    s_zz: &[f64],
    centered_eq: &[bool],
    centered_exog: &[bool],
    nomeans: bool,
) -> Result<Vec<f64>, SessionError> {
    let (p, q) = (layout.p, layout.q);
    let d = p + q;
    let mut theta_init = vec![0.0; layout.roles.len()];

    for eq in 0..p {
        let use_centered = nomeans || centered_eq[eq];
        let mut pred_slots: Vec<(usize, Option<usize>)> = Vec::new();
        let mut fixed_terms: Vec<(Option<usize>, f64)> = Vec::new();
        for (idx, role) in layout.roles.iter().enumerate() {
            let col_opt = match *role {
                ParamRole::Beta { eq: e, src_y } if e == eq => Some(Some(src_y)),
                ParamRole::Gamma { eq: e, src_x } if e == eq => Some(Some(p + src_x)),
                ParamRole::Intercept { eq: e } if e == eq && !centered_eq[eq] => Some(None),
                _ => None,
            };
            if let Some(copt) = col_opt {
                match layout.slots[idx] {
                    SlotKind::Fixed(v) => {
                        theta_init[idx] = v;
                        fixed_terms.push((copt, v));
                    }
                    SlotKind::Free(_) => pred_slots.push((idx, copt)),
                }
            }
        }
        let moment2 = |a: Option<usize>, b: Option<usize>| match (a, b) {
            (Some(i), Some(j)) => {
                if use_centered {
                    s_zz[i * d + j]
                } else {
                    s_zz[i * d + j] + z_mean[i] * z_mean[j]
                }
            }
            (Some(i), None) | (None, Some(i)) => {
                if use_centered {
                    0.0
                } else {
                    z_mean[i]
                }
            }
            (None, None) => 1.0,
        };
        let m = pred_slots.len();
        if m > 0 {
            let (mut xtx, mut xty) = (vec![0.0; m * m], vec![0.0; m]);
            for a in 0..m {
                let ca = pred_slots[a].1;
                let mut rhs = moment2(ca, Some(eq));
                for &(cf, fv) in &fixed_terms {
                    rhs -= fv * moment2(ca, cf);
                }
                xty[a] = rhs;
                for b in a..m {
                    let v = moment2(ca, pred_slots[b].1);
                    xtx[a * m + b] = v;
                    xtx[b * m + a] = v;
                }
            }
            if let Some((inv_xtx, _)) = cholesky_inv_logdet_scaled(&xtx, m) {
                for a in 0..m {
                    let b_a: f64 = (0..m).map(|b| inv_xtx[a * m + b] * xty[b]).sum();
                    if b_a.is_finite() {
                        theta_init[pred_slots[a].0] = b_a;
                    }
                }
            }
        }
        // Compute residual variance E[(y - sum c_k z_k)^2] from saturated moments.
        let mut lin: Vec<(Option<usize>, f64)> = vec![(Some(eq), 1.0)];
        for &(idx, copt) in &pred_slots {
            lin.push((copt, -theta_init[idx]));
        }
        for &(copt, fv) in &fixed_terms {
            lin.push((copt, -fv));
        }
        let mut s2 = 0.0;
        for &(ca, wa) in &lin {
            for &(cb, wb) in &lin {
                s2 += wa * wb * moment2(ca, cb);
            }
        }
        s2 = s2.max(1e-6 * s_zz[eq * d + eq].max(1e-300));
        for (idx, role) in layout.roles.iter().enumerate() {
            if matches!(*role, ParamRole::ErrVar { eq: e } if e == eq) {
                theta_init[idx] = match layout.slots[idx] {
                    SlotKind::Fixed(v) => v,
                    SlotKind::Free(_) => s2,
                };
            }
        }
    }

    if layout.noxconditional {
        for (idx, role) in layout.roles.iter().enumerate() {
            match *role {
                ParamRole::ExogMean { x } => {
                    theta_init[idx] = match layout.slots[idx] {
                        SlotKind::Fixed(v) => v,
                        SlotKind::Free(_) => {
                            if centered_exog[x] {
                                0.0
                            } else {
                                z_mean[p + x]
                            }
                        }
                    };
                }
                ParamRole::ExogVar { x } => {
                    theta_init[idx] = match layout.slots[idx] {
                        SlotKind::Fixed(v) => v,
                        SlotKind::Free(_) => s_zz[(p + x) * d + (p + x)].max(1e-300),
                    };
                }
                ParamRole::ExogCov { i, j } => {
                    theta_init[idx] = match layout.slots[idx] {
                        SlotKind::Fixed(v) => v,
                        SlotKind::Free(_) => s_zz[(p + i) * d + (p + j)],
                    };
                }
                _ => {}
            }
        }
    }

    let (mut phi0, mut counts) = (vec![0.0; layout.n_free], vec![0usize; layout.n_free]);
    for (slot, &val) in layout.slots.iter().zip(&theta_init) {
        if let SlotKind::Free(fi) = *slot {
            phi0[fi] += val;
            counts[fi] += 1;
        }
    }
    for fi in 0..layout.n_free {
        if counts[fi] > 0 {
            phi0[fi] /= counts[fi] as f64;
        }
    }
    if layout.noxconditional && q > 0 {
        let th = layout.expand_params(&phi0);
        let u = layout.unpack_matrices(&th);
        if cholesky_inv_logdet_scaled(&u.phi, q).is_none() {
            return Err(SessionError::runtime(
                1400,
                "initial values not feasible: initial exogenous covariance matrix is not positive definite",
            ));
        }
    }
    for _ in 0..10 {
        let th = layout.expand_params(&phi0);
        let u = layout.unpack_matrices(&th);
        if lu_inv_logabsdet(&identity_minus(&u.b_mat, p), p).is_some() {
            break;
        }
        let mut seen = BTreeSet::new();
        for (role, slot) in layout.roles.iter().zip(&layout.slots) {
            if matches!(*role, ParamRole::Beta { .. })
                && let SlotKind::Free(fi) = *slot
                && seen.insert(fi)
            {
                phi0[fi] *= 0.5;
            }
        }
    }
    repair_spd_init(layout, &mut phi0);
    Ok(phi0)
}

/// Scale-invariant, sign-aware starting values for latent-variable SEM (`method(ml)` &
/// `method(mlmv)`) using observed sufficient/saturated moments `(z_mean, s_zz)`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn initialize_latent_sem_params(
    layout: &SemParamLayout,
    z_mean: &[f64],
    s_zz: &[f64],
    sd_all: &[f64],
    centered_eq: &[bool],
    centered_exog: &[bool],
    nomeans: bool,
) -> Result<Vec<f64>, SessionError> {
    let (p, p_o, q, q_o) = (layout.p, layout.p_o, layout.q, layout.q_o);
    let d_o = p_o + q_o;
    let is_latent_slot = |slot: usize| (slot >= p_o && slot < p) || slot >= p + q_o;

    // Assign each latent variable an anchor observed index (`0..d_o`) and sign (+1/-1) bottom-up.
    let mut anchor_obs: Vec<Option<(usize, f64)>> = vec![None; p + q];
    for (i, slot) in anchor_obs.iter_mut().enumerate().take(p_o) {
        *slot = Some((i, 1.0));
    }
    for (k, slot) in anchor_obs.iter_mut().skip(p).enumerate().take(q_o) {
        *slot = Some((p_o + k, 1.0));
    }
    let mut has_fixed_out = vec![false; p + q];
    let mut first_free_out_role: Vec<Option<usize>> = vec![None; p + q];
    for (idx, (role, slot)) in layout.roles.iter().zip(&layout.slots).enumerate() {
        let src_opt = match *role {
            ParamRole::Beta { src_y, .. } if is_latent_slot(src_y) => Some(src_y),
            ParamRole::Gamma { src_x, .. } if is_latent_slot(p + src_x) => Some(p + src_x),
            _ => None,
        };
        if let Some(src) = src_opt {
            match *slot {
                SlotKind::Fixed(v) if v != 0.0 => has_fixed_out[src] = true,
                SlotKind::Free(_) => {
                    if first_free_out_role[src].is_none() {
                        first_free_out_role[src] = Some(idx);
                    }
                }
                SlotKind::Fixed(_) => {}
            }
        }
    }
    for _ in 0..6 {
        let mut changed = false;
        for lslot in (p_o..p).chain((q_o..q).map(|k| p + k)) {
            if anchor_obs[lslot].is_some() {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for (role, slot) in layout.roles.iter().zip(&layout.slots) {
                let tgt_opt = match *role {
                    ParamRole::Beta { eq, src_y } if src_y == lslot => Some(eq),
                    ParamRole::Gamma { eq, src_x } if p + src_x == lslot => Some(eq),
                    _ => None,
                };
                let Some(tgt) = tgt_opt else {
                    continue;
                };
                if let Some((obs_idx, sgn)) = anchor_obs[tgt] {
                    match *slot {
                        SlotKind::Fixed(c) if c != 0.0 => {
                            best = Some((obs_idx, sgn * c.signum()));
                            break;
                        }
                        SlotKind::Free(_) if best.is_none() => {
                            best = Some((obs_idx, sgn));
                        }
                        _ => {}
                    }
                }
            }
            if let Some(a) = best {
                anchor_obs[lslot] = Some(a);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut fixed_zero_var = vec![false; p + q];
    for (role, slot) in layout.roles.iter().zip(&layout.slots) {
        if matches!(*slot, SlotKind::Fixed(v) if v == 0.0) {
            match *role {
                ParamRole::ErrVar { eq } => fixed_zero_var[eq] = true,
                ParamRole::ExogVar { x } => fixed_zero_var[p + x] = true,
                _ => {}
            }
        }
    }
    let obs_sd = |j: usize| s_zz[j * d_o + j].max(1e-300).sqrt();
    let mut theta_init = vec![0.0; layout.roles.len()];
    for (idx, (role, slot)) in layout.roles.iter().zip(&layout.slots).enumerate() {
        if let SlotKind::Fixed(v) = *slot {
            theta_init[idx] = v;
            continue;
        }
        theta_init[idx] = match *role {
            ParamRole::Beta { eq, src_y } => {
                let scale = sd_all[eq] / sd_all[src_y];
                if is_latent_slot(src_y)
                    && !has_fixed_out[src_y]
                    && first_free_out_role[src_y] == Some(idx)
                {
                    if fixed_zero_var[src_y] {
                        1.0
                    } else {
                        0.7 * scale
                    }
                } else if let (Some((oa, sa)), Some((ob, sb))) = (anchor_obs[eq], anchor_obs[src_y])
                {
                    let r = if oa == ob {
                        0.7 * sa * sb
                    } else {
                        (s_zz[oa * d_o + ob] / (obs_sd(oa) * obs_sd(ob))) * sa * sb
                    };
                    if is_latent_slot(src_y) && eq < p_o {
                        let sgn = if r < -0.05 { -1.0 } else { 1.0 };
                        sgn * (r.abs() / 0.7).clamp(0.25, 1.5) * scale
                    } else if is_latent_slot(src_y) && is_latent_slot(eq) && r.abs() < 0.05 {
                        0.3 * scale
                    } else {
                        r.clamp(-0.7, 0.7) * scale
                    }
                } else {
                    0.5 * scale
                }
            }
            ParamRole::Gamma { eq, src_x } => {
                let s_slot = p + src_x;
                let scale = sd_all[eq] / sd_all[s_slot];
                if is_latent_slot(s_slot)
                    && !has_fixed_out[s_slot]
                    && first_free_out_role[s_slot] == Some(idx)
                {
                    if fixed_zero_var[s_slot] {
                        1.0
                    } else {
                        0.7 * scale
                    }
                } else if let (Some((oa, sa)), Some((ob, sb))) =
                    (anchor_obs[eq], anchor_obs[s_slot])
                {
                    let r = if oa == ob {
                        0.7 * sa * sb
                    } else {
                        (s_zz[oa * d_o + ob] / (obs_sd(oa) * obs_sd(ob))) * sa * sb
                    };
                    if is_latent_slot(s_slot) && eq < p_o {
                        let sgn = if r < -0.05 { -1.0 } else { 1.0 };
                        sgn * (r.abs() / 0.7).clamp(0.25, 1.5) * scale
                    } else if is_latent_slot(s_slot) && is_latent_slot(eq) && r.abs() < 0.05 {
                        0.3 * scale
                    } else {
                        r.clamp(-0.7, 0.7) * scale
                    }
                } else {
                    0.5 * scale
                }
            }
            ParamRole::Intercept { eq } => {
                if !nomeans && eq < p_o && !centered_eq[eq] {
                    z_mean[eq]
                } else {
                    0.0
                }
            }
            ParamRole::ExogMean { x } => {
                if !nomeans && x < q_o && !centered_exog[x] {
                    z_mean[p_o + x]
                } else {
                    0.0
                }
            }
            ParamRole::ErrVar { eq } => 0.5 * sd_all[eq] * sd_all[eq],
            ParamRole::ExogVar { x } => {
                if x < q_o {
                    s_zz[(p_o + x) * d_o + (p_o + x)].max(1e-300)
                } else {
                    0.5 * sd_all[p + x] * sd_all[p + x]
                }
            }
            ParamRole::ErrCov { .. } => 0.0,
            ParamRole::ExogCov { i, j } => {
                if i < q_o && j < q_o {
                    s_zz[(p_o + i) * d_o + (p_o + j)]
                } else {
                    0.0
                }
            }
        };
    }

    let (mut phi0, mut counts) = (vec![0.0; layout.n_free], vec![0usize; layout.n_free]);
    for (slot, &val) in layout.slots.iter().zip(&theta_init) {
        if let SlotKind::Free(fi) = *slot {
            phi0[fi] += val;
            counts[fi] += 1;
        }
    }
    for fi in 0..layout.n_free {
        if counts[fi] > 0 {
            phi0[fi] /= counts[fi] as f64;
        }
    }

    // Check feasibility of fixed observed exogenous covariance entries before repair.
    if layout.noxconditional && q_o > 0 {
        let th = layout.expand_params(&phi0);
        let u = layout.unpack_matrices(&th);
        let mut phi_oo = vec![0.0; q_o * q_o];
        for a in 0..q_o {
            for b in 0..q_o {
                phi_oo[a * q_o + b] = u.phi[a * q + b];
            }
        }
        if cholesky_inv_logdet_scaled(&phi_oo, q_o).is_none() {
            return Err(SessionError::runtime(
                1400,
                "initial values not feasible: initial exogenous covariance matrix is not positive definite",
            ));
        }
    }

    // Ensure det(I - B0) != 0 and admissible Psi0, Phi0.
    for _ in 0..10 {
        let th = layout.expand_params(&phi0);
        let u = layout.unpack_matrices(&th);
        if lu_inv_logabsdet(&identity_minus(&u.b_mat, p), p).is_some() {
            break;
        }
        let mut seen = BTreeSet::new();
        for (role, slot) in layout.roles.iter().zip(&layout.slots) {
            if matches!(*role, ParamRole::Beta { .. })
                && let SlotKind::Free(fi) = *slot
                && seen.insert(fi)
            {
                phi0[fi] *= 0.5;
            }
        }
    }
    repair_latent_spd_init(layout, &mut phi0);
    Ok(phi0)
}

fn repair_latent_spd_init(layout: &SemParamLayout, phi0: &mut [f64]) {
    for _ in 0..12 {
        let th = layout.expand_params(phi0);
        let u = layout.unpack_matrices(&th);
        if is_psd_valid_cov(&u.psi, layout.p, &layout.free_err_var) {
            break;
        }
        let mut seen = BTreeSet::new();
        for (role, slot) in layout.roles.iter().zip(&layout.slots) {
            if matches!(*role, ParamRole::ErrVar { .. })
                && let SlotKind::Free(fi) = *slot
                && seen.insert(fi)
            {
                phi0[fi] = (phi0[fi].abs().max(1e-300)) * 2.0;
            }
        }
    }
    if layout.q > 0 {
        for _ in 0..10 {
            let th = layout.expand_params(phi0);
            let u = layout.unpack_matrices(&th);
            if is_psd_valid_cov(&u.phi, layout.q, &layout.free_exog_var) {
                return;
            }
            let mut seen = BTreeSet::new();
            for (role, slot) in layout.roles.iter().zip(&layout.slots) {
                if matches!(*role, ParamRole::ExogCov { .. })
                    && let SlotKind::Free(fi) = *slot
                    && seen.insert(fi)
                {
                    phi0[fi] *= 0.5;
                }
            }
        }
        for _ in 0..12 {
            let th = layout.expand_params(phi0);
            let u = layout.unpack_matrices(&th);
            if is_psd_valid_cov(&u.phi, layout.q, &layout.free_exog_var) {
                break;
            }
            let mut seen = BTreeSet::new();
            for (role, slot) in layout.roles.iter().zip(&layout.slots) {
                if matches!(*role, ParamRole::ExogVar { .. })
                    && let SlotKind::Free(fi) = *slot
                    && seen.insert(fi)
                {
                    phi0[fi] = (phi0[fi].abs().max(1e-300)) * 2.0;
                }
            }
        }
    }
}

fn fallback_init_params_latent(
    layout: &SemParamLayout,
    z_mean: &[f64],
    s_zz: &[f64],
    sd_all: &[f64],
    centered_exog: &[bool],
) -> Vec<f64> {
    let (p, p_o, q_o) = (layout.p, layout.p_o, layout.q_o);
    let d_o = p_o + q_o;
    let is_latent_slot = |slot: usize| (slot >= p_o && slot < p) || slot >= p + q_o;
    let mut phi0 = vec![0.0; layout.n_free];
    let mut counts = vec![0usize; layout.n_free];
    for (role, slot) in layout.roles.iter().zip(&layout.slots) {
        let SlotKind::Free(fi) = *slot else {
            continue;
        };
        match *role {
            ParamRole::Beta { eq, src_y } if is_latent_slot(src_y) => {
                phi0[fi] += 0.5 * sd_all[eq] / sd_all[src_y];
                counts[fi] += 1;
            }
            ParamRole::Gamma { eq, src_x } if is_latent_slot(p + src_x) => {
                phi0[fi] += 0.5 * sd_all[eq] / sd_all[p + src_x];
                counts[fi] += 1;
            }
            ParamRole::ErrVar { eq } => {
                phi0[fi] += 0.5 * sd_all[eq] * sd_all[eq];
                counts[fi] += 1;
            }
            ParamRole::ExogVar { x } => {
                phi0[fi] += if x < q_o {
                    s_zz[(p_o + x) * d_o + (p_o + x)].max(1e-300)
                } else {
                    0.5 * sd_all[p + x] * sd_all[p + x]
                };
                counts[fi] += 1;
            }
            ParamRole::ExogMean { x } if x < q_o && !centered_exog[x] => {
                phi0[fi] += z_mean[p_o + x];
                counts[fi] += 1;
            }
            _ => {}
        }
    }
    for fi in 0..layout.n_free {
        if counts[fi] > 0 {
            phi0[fi] /= counts[fi] as f64;
        }
    }
    repair_latent_spd_init(layout, &mut phi0);
    phi0
}

#[allow(clippy::too_many_arguments)]
fn compute_latent_ml_obs_scores_centered(
    layout: &SemParamLayout,
    theta_centered: &[f64],
    z_data: &[f64],
    z_mean: &[f64],
    fixed_phi: &[f64],
    centered_eq: &[bool],
    centered_exog: &[bool],
    nomeans: bool,
) -> Result<Vec<f64>, SessionError> {
    let (p_o, q_o, nf) = (layout.p_o, layout.q_o, layout.n_free);
    let d_o = p_o + q_o;
    let n = z_data.len() / d_o;
    let u = layout.unpack_matrices(theta_centered);
    let fixed_mu_x: Vec<f64> = z_mean[p_o..d_o].to_vec();
    let imp = eval_mlmv_implied(
        layout,
        &u,
        z_mean,
        &fixed_mu_x,
        fixed_phi,
        centered_eq,
        centered_exog,
        nomeans,
    )
    .ok_or_else(|| SessionError::runtime(430, "singular covariance matrix"))?;
    let (k_m, _) = cholesky_inv_logdet_scaled(&imp.sig_full, d_o)
        .ok_or_else(|| SessionError::runtime(430, "singular implied covariance matrix"))?;

    let mut scores = vec![0.0; n * nf];
    let mut r_i = vec![0.0; d_o];
    let mut kr_i = vec![0.0; d_o];
    let mut g_mu = vec![0.0; d_o];
    let mut g_sig = vec![0.0; d_o * d_o];
    for obs_row in 0..n {
        let row = &z_data[obs_row * d_o..(obs_row + 1) * d_o];
        for a in 0..d_o {
            r_i[a] = if nomeans {
                row[a] - z_mean[a]
            } else {
                (row[a] - z_mean[a]) - imp.mu_full_rel[a]
            };
        }
        for a in 0..d_o {
            kr_i[a] = (0..d_o).map(|b| k_m[a * d_o + b] * r_i[b]).sum();
            g_mu[a] = if nomeans { 0.0 } else { kr_i[a] };
        }
        for a in 0..d_o {
            for b in 0..d_o {
                g_sig[a * d_o + b] = 0.5 * (kr_i[a] * kr_i[b] - k_m[a * d_o + b]);
            }
        }
        let sc = backprop_mlmv_grad(layout, &imp, &g_mu, &g_sig, z_mean, centered_eq, nomeans);
        scores[obs_row * nf..(obs_row + 1) * nf].copy_from_slice(&sc);
    }
    Ok(scores)
}

#[allow(clippy::too_many_arguments)]
fn compute_mlmv_obs_scores_centered(
    layout: &SemParamLayout,
    theta_centered: &[f64],
    z_opt: &[Option<f64>],
    patterns: &[MlmvPattern],
    z_mean: &[f64],
    fixed_mu_x: &[f64],
    fixed_phi: &[f64],
    centered_eq: &[bool],
    centered_exog: &[bool],
    nomeans: bool,
) -> Result<Vec<f64>, SessionError> {
    let (p_o, q_o, nf) = (layout.p_o, layout.q_o, layout.n_free);
    let d = p_o + q_o;
    let n = z_opt.len() / d;
    let u = layout.unpack_matrices(theta_centered);
    let imp = eval_mlmv_implied(
        layout,
        &u,
        z_mean,
        fixed_mu_x,
        fixed_phi,
        centered_eq,
        centered_exog,
        nomeans,
    )
    .ok_or_else(|| SessionError::runtime(430, "singular covariance matrix"))?;

    let mut scores = vec![0.0; n * nf];
    for pat in patterns {
        let k = pat.obs_idx.len();
        let mut sig_m = vec![0.0; k * k];
        for a in 0..k {
            let ca = pat.obs_idx[a];
            for b in 0..k {
                sig_m[a * k + b] = imp.sig_full[ca * d + pat.obs_idx[b]];
            }
        }
        let (k_m, _) = cholesky_inv_logdet_scaled(&sig_m, k)
            .ok_or_else(|| SessionError::runtime(430, "singular pattern covariance matrix"))?;
        let mut r_i = vec![0.0; k];
        let mut kr_i = vec![0.0; k];
        let mut g_mu = vec![0.0; d];
        let mut g_sig = vec![0.0; d * d];
        for &obs_row in &pat.row_indices {
            g_mu.fill(0.0);
            g_sig.fill(0.0);
            for (a, r_a) in r_i.iter_mut().enumerate().take(k) {
                let col = pat.obs_idx[a];
                let val = z_opt[obs_row * d + col].expect("observed");
                *r_a = if nomeans {
                    val - z_mean[col]
                } else {
                    (val - z_mean[col]) - imp.mu_full_rel[col]
                };
            }
            for a in 0..k {
                kr_i[a] = (0..k).map(|b| k_m[a * k + b] * r_i[b]).sum();
                if !nomeans {
                    g_mu[pat.obs_idx[a]] = kr_i[a];
                }
            }
            for a in 0..k {
                let ca = pat.obs_idx[a];
                for b in 0..k {
                    let cb = pat.obs_idx[b];
                    g_sig[ca * d + cb] = 0.5 * (kr_i[a] * kr_i[b] - k_m[a * k + b]);
                }
            }
            let sc = backprop_mlmv_grad(layout, &imp, &g_mu, &g_sig, z_mean, centered_eq, nomeans);
            scores[obs_row * nf..(obs_row + 1) * nf].copy_from_slice(&sc);
        }
    }
    Ok(scores)
}

/// Validate that a latent-SEM optimum is a genuine interior stationary point (`nrtol < 1e-5`,
/// per-observation scaled gradient `< 1e-5`) with a strictly positive-definite active OIM Hessian
/// after separating structurally inert (`|g| <= 1e-12*W`, `|H[:, j]| <= 1e-12*W`) parameters such
/// as loadings on a `var(L@0)` factor or `var(L)` when all outgoing paths are `@0`. Returns
/// `(bread_u, oim_rank)` on success, or `None` if unconverged or locally underidentified.
fn validate_and_invert_latent_oim(
    problem: &MlmvProblem<'_>,
    u_opt: &[f64],
    w_sum: f64,
) -> Option<(Vec<f64>, usize)> {
    let nf = u_opt.len();
    if nf == 0 {
        return Some((Vec::new(), 0));
    }
    let (ll, g_u) = problem.eval_scaled_ll_grad(u_opt)?;
    if !ll.is_finite() || !g_u.iter().all(|v| v.is_finite()) {
        return None;
    }
    let neg_h_u = problem.eval_neg_hessian_scaled(u_opt);
    if !neg_h_u.iter().all(|v| v.is_finite()) {
        return None;
    }
    let w_scale = w_sum.max(1.0);
    let inert_tol = 1e-12 * w_scale;
    let mut active = Vec::with_capacity(nf);
    for j in 0..nf {
        let max_col_h = (0..nf)
            .map(|i| neg_h_u[i * nf + j].abs())
            .fold(0.0_f64, f64::max);
        if g_u[j].abs() <= inert_tol && max_col_h <= inert_tol {
            continue;
        }
        active.push(j);
    }
    let n_act = active.len();
    if n_act == 0 {
        return Some((vec![0.0; nf * nf], 0));
    }
    let mut neg_h_act = vec![0.0; n_act * n_act];
    let mut g_act = vec![0.0; n_act];
    let mut g_act_inf = 0.0_f64;
    for (a, &ia) in active.iter().enumerate() {
        g_act[a] = g_u[ia];
        g_act_inf = g_act_inf.max(g_u[ia].abs());
        for (b, &ib) in active.iter().enumerate() {
            neg_h_act[a * n_act + b] = neg_h_u[ia * nf + ib];
        }
    }
    let (h_act_inv, _) = cholesky_inv_logdet_scaled(&neg_h_act, n_act)?;
    let mut q = 0.0;
    for a in 0..n_act {
        let step_a: f64 = (0..n_act)
            .map(|b| h_act_inv[a * n_act + b] * g_act[b])
            .sum();
        q += g_act[a] * step_a;
    }
    if !(0.0..1e-5).contains(&q) || (g_act_inf / w_scale) >= 1e-5 {
        return None;
    }
    let mut bread_u = vec![0.0; nf * nf];
    for (a, &ia) in active.iter().enumerate() {
        for (b, &ib) in active.iter().enumerate() {
            bread_u[ia * nf + ib] = h_act_inv[a * n_act + b];
        }
    }
    Some((bread_u, n_act))
}

fn format_level(level: f64) -> String {
    if (level - level.round()).abs() < 1e-9 {
        format!("{:.0}", level.round())
    } else {
        format!("{level:.2}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}
