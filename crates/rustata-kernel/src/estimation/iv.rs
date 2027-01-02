//! Pure-Rust `ivreg2` and `ivreghdfe` (2SLS) via `fixreg-core`'s Stata-oriented
//! [`fixreg_core::Session::iv`] API.
//!
//! Explicit Stata defaults (never silently inheriting `fixreg-core` defaults):
//! - `ivreg2` defaults to large-sample (`small = false`, Z/chi² inference) and reports `_cons`
//!   (`report_constant = true`) unless `small` / `noconstant` is passed.
//! - `ivreghdfe` with `absorb(...)` defaults to `small = true`, `noconstant = true` (FEs +
//!   constant partialled out, `sdofminus = max(df_a, 1)`), and iterative singleton dropping,
//!   matching installed `ivreghdfe 1.1.4`. With `noabsorb`, it follows `ivreg2` defaults.
//!
//! Supports unadjusted, `robust`, 1-way/2-way `cluster(...)`, Newey–West HAC (`robust bw(#)`),
//! autocorrelation-consistent (`bw(#)`), `kernel(...)`, `dkraay(#)` on `tsset`/`xtset` data,
//! `psd0`/`psda`, factor variables, `[fw|aw|pw]` weights (`[iw]` -> `_rc = 199`), `absorb(..., savefe)`
//! / `absorb(fe1=...)`, `resid[(var)]`, and postestimation `predict`.
//!
//! `gmm2s` runs a second step after the 2SLS fit, and so do `liml`, `fuller(#)` and `kclass(#)`
//! (`iv/kclass.rs`).
//!
//! Not supported (`_rc = 199`): `cue`, `conley`.

mod kclass;
mod moment_sums;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use fixreg_core::Session as FrSession;
use fixreg_core::api::{
    AbsorbTerm, Bandwidth, DofOptions, Family, IvOptions, KernelVce, Layout, Prep, Psd, Spec,
    TimeVars, Vce,
};
use fixreg_core::hac::Kernel;
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor};

use crate::commands::{extract_if_in, is_valid_stata_varname, parse_options, split_options};
use crate::dataset::ts_ops::{
    canonical_term, is_ts_column_name, materialize_ts_columns, parse_op_chunk, ts_delta,
    with_ts_columns,
};
use crate::dataset::types::stata_f64_sort_key;
use crate::dataset::{
    ColumnData, StataDataset, StataNum, StataStorageType, StataValue, StataVariable,
};
use crate::estimation::factor::{
    BaseSpec, ExpandedDesignMatrix, FactorAtom, FittedColumnSpec, FittedComponent,
    FittedDesignSpec, LevelTag, parse_factor_varlist, split_varlist_tokens,
};
use crate::estimation::fixreg_bridge::{
    OwnedFactorValues, extract_factor_values, extract_numeric_cow, extract_numeric_vec,
    is_identity_rows, make_ctx, map_fixreg_error, to_fixreg_weight_kind, with_interrupt_rollback,
};
use crate::estimation::gram::{canonical_correlation_cross_matrix, project_columns_via_tsqr};
use crate::estimation::iv::kclass::{KClass, KClassVce, Lags};
use crate::estimation::iv::moment_sums::{
    Cells, ClusterSets, ONES, Table, add_products, column_products, copied, fitted, fitted_columns,
    inverse_deviations, mirror_upper, products, robust_moments, weighted,
};
use crate::estimation::ml_common::in_key_order;
use crate::estimation::pair_sums::{PairSums, WeightOrder};
use crate::estimation::reghdfe::{ParsedAbsorbTerm, parse_absorb_clause, resolve_absorb_abbrevs};
use crate::estimation::result::{EstimationResult, PredictionLink};
use crate::estimation::sample::{
    SampleRoleSpec, WeightKind, build_estimation_sample, extract_weight_clause,
};
use crate::estimation::timeseries::{DeclaredSeries, SeriesKey};
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
    StoredEstimateSlot,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IvCommand {
    Ivreg2,
    Ivreghdfe,
}

impl IvCommand {
    fn name(self) -> &'static str {
        match self {
            Self::Ivreg2 => "ivreg2",
            Self::Ivreghdfe => "ivreghdfe",
        }
    }
}

/// Execute `ivreg2 depvar [exog] [(endog = instruments)] [if] [in] [fw|aw|pw] [, ...]`.
pub fn exec_ivreg2(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    exec_iv_impl(session, rest, IvCommand::Ivreg2)
}

/// Execute `ivreghdfe depvar [exog] [(endog = instruments)] [if] [in] [fw|aw|pw], absorb(...) [...]`.
pub fn exec_ivreghdfe(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    exec_iv_impl(session, rest, IvCommand::Ivreghdfe)
}

fn exec_iv_impl(
    session: &mut StataSession,
    rest: &str,
    cmd: IvCommand,
) -> Result<(), SessionError> {
    with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| exec_iv_inner(session, rest, cmd))
    })
}

fn exec_iv_inner(
    session: &mut StataSession,
    rest: &str,
    cmd: IvCommand,
) -> Result<(), SessionError> {
    let cmd_name = cmd.name();
    let (main_raw, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;

    let mut absorb_raw: Option<String> = None;
    let mut noabsorb = false;
    let mut opt_small = false;
    let mut opt_noconstant = false;
    let mut opt_robust = false;
    let mut cluster_vars: Vec<String> = Vec::new();
    let mut opt_bw: Option<Bandwidth> = None;
    let mut opt_kernel: Option<Kernel> = None;
    let mut opt_dkraay: Option<f64> = None;
    let mut opt_psd = Psd::None;
    let mut resid_var: Option<String> = None;
    let mut resid_is_auto = false;
    let mut tol = 1e-8f64;
    let mut maxiter = 16_000usize;
    let mut explicit_unadjusted = false;
    let mut opt_first = false;
    let mut opt_ffirst = false;
    let mut opt_sfirst = false;
    let mut opt_gmm2s = false;
    let mut kclass_options = kclass::KClassOptions::default();
    let mut opt_nofooter = false;
    let mut opt_noheader = false;
    let mut save_first = false;
    let mut savefprefix: Option<String> = None;
    let mut opt_keepsingletons = false;
    let mut partial_raw: Vec<String> = Vec::new();
    let mut endog_test: Vec<String> = Vec::new();
    let mut orthog_test: Vec<String> = Vec::new();
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;

    for opt in opts {
        let lower = opt.name.to_ascii_lowercase();
        // IV estimators and VCEs without support -> explicit `_rc = 199`.
        if matches!(lower.as_str(), "cue" | "conley") {
            return Err(SessionError::not_implemented(format!(
                "option `{}` on {cmd_name} is not supported",
                opt.name
            )));
        }

        if opt.raw_name.len() >= 4 && "gmm2s".starts_with(&opt.raw_name) {
            if opt.arg.is_some() {
                return Err(SessionError::syntax(format!(
                    "option {}() not allowed",
                    opt.raw_name
                )));
            }
            if opt_gmm2s {
                return Err(SessionError::syntax(
                    "option gmm2s may not be specified more than once",
                ));
            }
            opt_gmm2s = true;
        } else if kclass_options.take(&opt)? {
            // Kept there.
        } else if opt.raw_name == "sfirst" {
            if opt.arg.is_some() {
                return Err(SessionError::syntax("option sfirst() not allowed"));
            }
            if opt_sfirst {
                return Err(SessionError::syntax(
                    "option sfirst may not be specified more than once",
                ));
            }
            opt_sfirst = true;
        } else if opt.raw_name.len() >= 4 && "nofooter".starts_with(&opt.raw_name) {
            if opt.arg.is_some() {
                return Err(SessionError::syntax(format!(
                    "option {}() not allowed",
                    opt.raw_name
                )));
            }
            if opt_nofooter {
                return Err(SessionError::syntax(
                    "option nofooter may not be specified more than once",
                ));
            }
            opt_nofooter = true;
        } else if opt.raw_name.len() >= 4 && "noheader".starts_with(&opt.raw_name) {
            if opt.arg.is_some() {
                return Err(SessionError::syntax(format!(
                    "option {}() not allowed",
                    opt.raw_name
                )));
            }
            if opt_noheader {
                return Err(SessionError::syntax(
                    "option noheader may not be specified more than once",
                ));
            }
            opt_noheader = true;
        } else if cmd == IvCommand::Ivreghdfe && "absorb".starts_with(&lower) && !lower.is_empty() {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("absorb() requires fixed-effect variables"))?;
            if absorb_raw.is_some() {
                return Err(SessionError::syntax(
                    "multiple absorb() options not allowed",
                ));
            }
            absorb_raw = Some(arg.to_string());
        } else if cmd == IvCommand::Ivreghdfe && (lower == "noabsorb" || lower == "noa") {
            opt.no_arg()?;
            noabsorb = true;
        } else if lower == "small" {
            opt.no_arg()?;
            opt_small = true;
        } else if "noconstant".starts_with(&lower) && lower.len() >= 3 {
            opt.no_arg()?;
            opt_noconstant = true;
        } else if "robust".starts_with(&lower) && !lower.is_empty() {
            opt.no_arg()?;
            opt_robust = true;
        } else if "cluster".starts_with(&lower) && lower.len() >= 2 {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires cluster variable(s)"))?;
            let vars: Vec<String> = arg.split_whitespace().map(str::to_string).collect();
            if vars.len() > 2 {
                return Err(SessionError::runtime(
                    198,
                    format!("{cmd_name} supports at most two cluster variables"),
                ));
            }
            cluster_vars = vars;
        } else if lower == "vce" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            let tokens: Vec<&str> = arg.split_whitespace().collect();
            if tokens.is_empty() {
                continue;
            }
            let kind = tokens[0].to_ascii_lowercase();
            if kind == "conley" {
                return Err(SessionError::not_implemented("Conley VCE is not supported"));
            } else if kind == "ols" || ("unadjusted".starts_with(&kind) && kind.len() >= 2) {
                if tokens.len() != 1 {
                    return Err(SessionError::syntax("vce(unadjusted) takes no arguments"));
                }
                explicit_unadjusted = true;
            } else if "robust".starts_with(&kind) && !kind.is_empty() {
                if tokens.len() != 1 {
                    return Err(SessionError::syntax("vce(robust) takes no arguments"));
                }
                opt_robust = true;
            } else if "cluster".starts_with(&kind) && kind.len() >= 2 {
                if tokens.len() < 2 || tokens.len() > 3 {
                    return Err(SessionError::runtime(
                        198,
                        format!("{cmd_name} vce(cluster ...) requires 1 or 2 cluster variables"),
                    ));
                }
                cluster_vars = tokens[1..].iter().map(|s| (*s).to_string()).collect();
            } else {
                return Err(SessionError::syntax(format!(
                    "vce({arg}) is not supported on {cmd_name}"
                )));
            }
        } else if lower == "bw" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("bw() requires a positive number or auto"))?;
            if arg.eq_ignore_ascii_case("auto") {
                opt_bw = Some(Bandwidth::Auto);
            } else {
                let v: f64 = arg
                    .parse()
                    .map_err(|_| SessionError::syntax(format!("invalid bandwidth bw({arg})")))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid bandwidth bw({arg}); must be positive"),
                    ));
                }
                opt_bw = Some(Bandwidth::Fixed(v));
            }
        } else if "kernel".starts_with(&lower) && lower.len() >= 4 {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .ok_or_else(|| SessionError::syntax("kernel() requires a kernel name"))?;
            let k = Kernel::parse(arg)
                .ok_or_else(|| SessionError::runtime(198, format!("invalid kernel `{arg}`")))?;
            opt_kernel = Some(k);
        } else if lower == "dkraay" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("dkraay() requires a positive bandwidth"))?;
            let v: f64 = arg
                .parse()
                .map_err(|_| SessionError::syntax(format!("invalid dkraay({arg})")))?;
            if !v.is_finite() || v <= 0.0 {
                return Err(SessionError::runtime(
                    198,
                    format!("invalid dkraay({arg}); bandwidth must be positive"),
                ));
            }
            opt_dkraay = Some(v);
        } else if lower == "psd0" {
            opt.no_arg()?;
            opt_psd = Psd::Zero;
        } else if lower == "psda" {
            opt.no_arg()?;
            opt_psd = Psd::Abs;
        } else if cmd == IvCommand::Ivreghdfe && "residuals".starts_with(&lower) && lower.len() >= 3
        {
            let (target, is_auto) =
                match opt.arg.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(name) => {
                        if !is_valid_stata_varname(name) {
                            return Err(SessionError::syntax(format!(
                                "invalid residual variable name `{name}`"
                            )));
                        }
                        (name.to_string(), false)
                    }
                    None => ("_reghdfe_resid".to_string(), true),
                };
            resid_var = Some(target);
            resid_is_auto = is_auto;
        } else if cmd == IvCommand::Ivreghdfe && "tolerance".starts_with(&lower) && lower.len() >= 3
        {
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("tolerance() requires a numeric value"))?;
            tol = arg
                .trim()
                .parse::<f64>()
                .map_err(|_| SessionError::syntax(format!("invalid tolerance({arg})")))?;
        } else if cmd == IvCommand::Ivreghdfe
            && "maxiterations".starts_with(&lower)
            && lower.len() >= 4
        {
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("maxiterations() requires an integer"))?;
            maxiter = arg
                .trim()
                .parse::<usize>()
                .map_err(|_| SessionError::syntax(format!("invalid maxiterations({arg})")))?;
        } else if cmd == IvCommand::Ivreghdfe
            && lower.len() >= 7
            && "keepsingletons".starts_with(&lower)
        {
            opt.no_arg()?;
            opt_keepsingletons = true;
        } else if matches!(lower.as_str(), "first" | "ffirst" | "savefirst") {
            if opt.arg.is_some() {
                return Err(SessionError::syntax(format!(
                    "option {}() not allowed",
                    opt.name
                )));
            }
            match lower.as_str() {
                "first" => opt_first = true,
                "ffirst" => opt_ffirst = true,
                _ => save_first = true,
            }
        } else if lower.len() >= 6 && "savefprefix".starts_with(&lower) {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("savefprefix() requires a prefix"))?;
            if !is_valid_stata_varname(arg) {
                return Err(SessionError::syntax(format!("invalid savefprefix({arg})")));
            }
            savefprefix = Some(arg.to_string());
            save_first = true;
        } else if matches!(lower.as_str(), "partial" | "fwl" | "endog" | "orthog") {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    SessionError::syntax(format!("{}() requires a varlist", opt.name))
                })?;
            match lower.as_str() {
                "endog" => endog_test.push(arg.to_string()),
                "orthog" => orthog_test.push(arg.to_string()),
                _ => partial_raw.push(arg.to_string()),
            }
        } else if crate::estimation::result::is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if cmd == IvCommand::Ivreg2
            && let Some(name) = ivreg2_unimplemented_option(&lower)
        {
            return Err(SessionError::not_implemented(format!(
                "ivreg2 option {name} is not implemented"
            )));
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on {cmd_name}",
                opt.name
            )));
        }
    }

    if cmd == IvCommand::Ivreghdfe {
        if absorb_raw.is_some() && noabsorb {
            return Err(SessionError::runtime(
                198,
                "options absorb() and noabsorb may not be combined",
            ));
        }
        if absorb_raw.is_none() && !noabsorb {
            return Err(SessionError::runtime(
                198,
                "option absorb() or noabsorb required",
            ));
        }
    }

    if opt_kernel.is_some() && opt_bw.is_none() && opt_dkraay.is_none() {
        return Err(SessionError::runtime(
            198,
            "kernel() requires bw() or dkraay()",
        ));
    }
    if opt_bw.is_some() && opt_dkraay.is_some() {
        return Err(SessionError::runtime(
            198,
            "options bw() and dkraay() may not be combined",
        ));
    }
    if cluster_vars
        .iter()
        .any(|c| c.contains('#') || c.contains('.'))
    {
        return Err(SessionError::runtime(
            101,
            "factor-variable and time-series operators not allowed",
        ));
    }
    if opt_dkraay.is_some() && !cluster_vars.is_empty() {
        return Err(SessionError::runtime(
            198,
            "options dkraay() and cluster() may not be combined",
        ));
    }

    let absorb_terms: Vec<ParsedAbsorbTerm> = match absorb_raw.as_deref() {
        Some(raw) => parse_absorb_clause(&resolve_absorb_abbrevs(session.dataset(), raw))?.0,
        None => Vec::new(),
    };

    let (body_no_weight, weight) = extract_weight_clause(main_raw)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_weight)?;
    let varlist_trimmed = varlist_raw.trim();
    if varlist_trimmed.is_empty() {
        return Err(SessionError::syntax(format!(
            "{cmd_name} requires a dependent variable"
        )));
    }

    // Weight compatibility:
    // - `[iw]` with `robust`, `cluster()`, `bw()`, or `dkraay()` -> `r(101)` (`iweights not
    //   allowed`), matching black-box Stata `ivreg2` / `ivreghdfe`.
    // - Unadjusted `[iw]` remains deferred (`r(199)`), matching `iv_exclusions.rs`.
    // - `[pw]` implies `robust` (rejecting explicit `vce(unadjusted)` with `r(198)`).
    if let Some(w) = &weight {
        match w.kind {
            WeightKind::Importance => {
                if opt_robust
                    || !cluster_vars.is_empty()
                    || opt_bw.is_some()
                    || opt_dkraay.is_some()
                {
                    return Err(SessionError::runtime(101, "iweights not allowed"));
                }
                return Err(SessionError::not_implemented(format!(
                    "{cmd_name} with iweights is not implemented"
                )));
            }
            WeightKind::Probability => {
                if explicit_unadjusted {
                    return Err(SessionError::runtime(
                        198,
                        "pweight not allowed with vce(unadjusted)",
                    ));
                }
                opt_robust = true;
            }
            WeightKind::Frequency | WeightKind::Analytic => {}
        }
    }

    // Check `tsset`/`xtset` declaration up front whenever kernel HAC/AC or `dkraay()` is requested.
    let need_time_vars = opt_bw.is_some() || opt_dkraay.is_some();
    let ts_info: Option<(String, Option<String>, f64)> = if need_time_vars {
        let tvar = session
            .dataset()
            .ts_var()
            .map(str::to_string)
            .ok_or_else(|| {
                SessionError::runtime(111, "must tsset data and specify timevar for bw()/dkraay()")
            })?;
        let pvar = session.dataset().ts_panel().map(str::to_string);
        let delta = ts_delta(session.dataset());
        if opt_dkraay.is_some() && pvar.is_none() {
            let text = "must tsset data and specify panelvar for dkraay()";
            return Err(SessionError::runtime(5, text));
        }
        Some((tvar, pvar, delta))
    } else {
        None
    };

    // Parse `depvar [exog] [(endog = inst)]`.
    let (depvar, rest_vars) = split_first_var_token(varlist_trimmed)?;
    let depvar =
        crate::estimation::factor::strip_depvar_continuous_ops(session.dataset(), &depvar)?;
    let (exog_raw, endog_raw, inst_raw, has_iv_paren) = split_iv_clauses(rest_vars)?;
    let kclass = kclass_options.estimator(opt_gmm2s)?;
    if let Some(estimator) = &kclass
        && (opt_dkraay.is_some()
            || opt_bw == Some(Bandwidth::Auto)
            || opt_bw.is_some() && !cluster_vars.is_empty())
    {
        return Err(SessionError::not_implemented(format!(
            "{cmd_name} with {} and dkraay(), bw(auto) or bw() beside cluster()",
            estimator.option()
        )));
    }
    if opt_gmm2s && !has_iv_paren {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    // Pre-sample pass: validate syntax / within-token / within-block base-policy conflicts and
    // gather all referenced variables for time-series materialization and `build_estimation_sample`.
    let pre_exog = fv_preparse_list(session.dataset(), &exog_raw)?;
    let pre_endog = fv_preparse_list(session.dataset(), &endog_raw)?;
    let pre_inst = fv_preparse_list(session.dataset(), &inst_raw)?;
    let mut ts_terms = vec![depvar.clone()];
    ts_terms.extend(pre_exog.referenced_vars.iter().cloned());
    ts_terms.extend(pre_endog.referenced_vars.iter().cloned());
    ts_terms.extend(pre_inst.referenced_vars.iter().cloned());
    materialize_ts_columns(session, &ts_terms)?;
    if let (Some((_, Some(_), _)), Some(Bandwidth::Auto)) = (&ts_info, opt_bw) {
        let text = "Automatic bandwidth selection not available for panel data";
        return Err(SessionError::runtime(198, text));
    }
    let declared = match ts_info {
        Some(_) => Some(kernel_series(session.dataset())?),
        None => None,
    };

    // Validate explicitly user-named output variables do not collide (`_rc = 110`).
    // Auto-generated `savefe` (`__hdfe#__`) and bare `resid` (`_reghdfe_resid`) are overwritten
    // on repeat fits, matching Stata `ivreghdfe`.
    let mut user_named_vars = Vec::new();
    for term in &absorb_terms {
        if let Some(base_name) = &term.save_name
            && !term.auto_generated_save
        {
            if term.intercept && term.slope_vars.is_empty() {
                user_named_vars.push(base_name.clone());
            } else {
                let mut slot = 0usize;
                if term.intercept {
                    user_named_vars.push(base_name.clone());
                    slot += 1;
                }
                for s_idx in 0..term.slope_vars.len() {
                    let sname = if slot == 0 && term.slope_vars.len() == 1 {
                        base_name.clone()
                    } else {
                        format!("{base_name}_slope{}", s_idx + 1)
                    };
                    user_named_vars.push(sname);
                    slot += 1;
                }
            }
        }
    }
    if let Some(rv) = &resid_var
        && !resid_is_auto
    {
        user_named_vars.push(rv.clone());
    }
    for vname in &user_named_vars {
        if session.dataset().variable_index(vname).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {vname} already defined"),
            ));
        }
    }

    // Assemble sample variable roles.
    let mut required_numeric_vars = vec![depvar.clone()];
    required_numeric_vars.extend(pre_exog.referenced_vars.iter().cloned());
    required_numeric_vars.extend(pre_endog.referenced_vars.iter().cloned());
    required_numeric_vars.extend(pre_inst.referenced_vars.iter().cloned());

    let mut required_any_type_vars = Vec::new();
    for term in &absorb_terms {
        for fv in &term.factor_vars {
            required_any_type_vars.push(fv.clone());
        }
        for sv in &term.slope_vars {
            required_numeric_vars.push(sv.clone());
        }
    }
    for cl in &cluster_vars {
        for part in cl.split('#') {
            required_any_type_vars.push(part.trim().to_string());
        }
    }
    // Black-box Stata 19.5: rows without a panel stay. Those without a time leave with `dkraay()`
    // or an operator such as `L.` in the lists, but not with `bw()`.
    if opt_dkraay.is_some() || required_numeric_vars.iter().any(|v| is_ts_column_name(v)) {
        required_numeric_vars.extend(session.dataset().ts_var().map(str::to_string));
    }

    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars,
            required_any_type_vars,
            weight: weight.clone(),
        },
    )?;

    // Explicit Stata defaults:
    // - `ivreghdfe` with `absorb(...)`: ALWAYS `small = true`, `noconstant = true` (FEs partialled
    //   out, no `_cons`), `drop_singletons = true`.
    // - `ivreg2` (or `ivreghdfe, noabsorb`): `small = opt_small` (default `false`),
    //   `report_constant = !opt_noconstant` (default `true`), `drop_singletons = false`.
    let has_absorb = !absorb_terms.is_empty();
    let effective_small = if has_absorb { true } else { opt_small };
    let effective_noconstant = if has_absorb { true } else { opt_noconstant };
    let report_constant = !has_absorb && !effective_noconstant;

    // Expand Stata varlist syntax (`*`, `?`, `~`, `v1-v2`, `_all` in `partial()`) in
    // `partial()`/`fwl()`, `endog()`, and `orthog()` before existence/role validation so
    // `xi: ivreg2 ..., partial(_IdatXran_*)` and `orthog(_Ia_*)` resolve cleanly (r(111) before
    // r(2000) when a pattern matches no variables).
    let partial_raw =
        expand_iv_opt_varlist(session.dataset(), &partial_raw, true, Some(&exog_raw))?;
    let endog_test = expand_iv_opt_varlist(session.dataset(), &endog_test, false, None)?;
    let orthog_test = expand_iv_opt_varlist(session.dataset(), &orthog_test, false, None)?;

    // Early validation of `partial()` / `endog()` / `orthog()` variable existence (`r(111)`) and
    // `partial(_cons)` with `noconstant` (`r(198)`) BEFORE `r(2000)` (`n_kept == 0`), matching
    // black-box Stata `ivreg2` error precedence.
    if !partial_raw.is_empty() || !endog_test.is_empty() || !orthog_test.is_empty() {
        let check_exists = |tokens: &[String], allow_cons: bool| -> Result<(), SessionError> {
            for tok in tokens {
                if allow_cons && tok == "_cons" {
                    if !report_constant {
                        return Err(SessionError::syntax(
                            "_cons listed in partial() but no constant",
                        ));
                    }
                    continue;
                }
                if tok.contains('.') || tok.contains('#') {
                    let pre = fv_preparse_list(session.dataset(), tok)?;
                    for v in &pre.referenced_vars {
                        if !iv_var_exists_or_ts(session.dataset(), v) {
                            return Err(SessionError::runtime(
                                111,
                                format!("variable {v} not found"),
                            ));
                        }
                    }
                } else {
                    let resolved = resolve_var_abbrev(session.dataset(), tok);
                    if session.dataset().variable_index(&resolved).is_none() {
                        return Err(SessionError::runtime(
                            111,
                            format!("variable {tok} not found"),
                        ));
                    }
                }
            }
            Ok(())
        };
        check_exists(&partial_raw, true)?;
        check_exists(&endog_test, false)?;
        check_exists(&orthog_test, false)?;
    }

    let n_kept = sample.n_kept();
    if n_kept == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    // Role validation of `partial()` and `endog()` BEFORE `r(2001)` (`n < 2` or rank exhaustion)
    // and `r(481)` (underidentification); `orthog()` role validation runs before `n_eff < 2`
    // (`in 1/1`) but after `i.t` rank exhaustion (`r(2001)`), matching live Stata 19.5 (A1).
    // `partial()` may also name an endogenous regressor that turns out to be exogenous
    // (`e(ecollin)`): that one is settled once the collinear regressors are known.
    let mut unsettled_partial: Option<SessionError> = None;
    if !partial_raw.is_empty() || !endog_test.is_empty() || !orthog_test.is_empty() {
        let exog_refs: Vec<&String> = pre_exog.referenced_vars.iter().collect();
        let endog_refs: Vec<&String> = pre_endog.referenced_vars.iter().collect();
        if let Err(err) = check_named_role(session.dataset(), &partial_raw, &exog_refs, "partial") {
            let either: Vec<&String> = exog_refs.iter().chain(&endog_refs).copied().collect();
            if n_kept < 2 {
                return Err(err);
            }
            check_named_role(session.dataset(), &partial_raw, &either, "partial")?;
            unsettled_partial = Some(err);
        }
        check_named_role(session.dataset(), &endog_test, &endog_refs, "endog")?;
        // Check `orthog()` role before `n_eff < 2` (`in 1/1`), while letting `i.t` rank
        // exhaustion (`n_kept >= 2`) report `r(2001)` first.
        let n_eff_pre: usize = match (sample.weight_kind(), sample.weights()) {
            (Some(WeightKind::Frequency), Some(ws)) => ws.iter().sum::<f64>().round() as usize,
            (Some(WeightKind::Importance), Some(ws)) => ws.iter().sum::<f64>().trunc() as usize,
            _ => n_kept,
        };
        if n_eff_pre < 2 {
            let orthog_refs: Vec<&String> = pre_exog
                .referenced_vars
                .iter()
                .chain(pre_inst.referenced_vars.iter())
                .collect();
            check_named_role(session.dataset(), &orthog_test, &orthog_refs, "orthog")?;
        }
    }

    let n_eff_kept: usize = match (sample.weight_kind(), sample.weights()) {
        (Some(WeightKind::Frequency), Some(ws)) => ws.iter().sum::<f64>().round() as usize,
        (Some(WeightKind::Importance), Some(ws)) => ws.iter().sum::<f64>().trunc() as usize,
        _ => n_kept,
    };
    if n_eff_kept < 2 || (has_absorb && n_kept < 2) {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    // Single physical row with `[fw >= 2]` and no `absorb(...)`: Stata `ivreg2`
    // accepts IID fits with `e(N) = fw` while robust/cluster fail with `r(504)`. Split the 1
    // physical row into 2 identical solver rows with frequency weights `[1, fw - 1]` so
    // `fixreg-core` (`n >= 2`) produces exact moments, `e(N)`, `e(df_r)`, and zero RSS.
    let split_single_fw_row = !has_absorb
        && n_kept == 1
        && sample.weight_kind() == Some(WeightKind::Frequency)
        && n_eff_kept >= 2;
    if split_single_fw_row && (opt_robust || !cluster_vars.is_empty()) {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }

    let y_vals = extract_numeric_vec(session.dataset(), &depvar, sample.kept_rows())?;

    // Deduplicate factor and slope columns passed into `Prep`. Prepare `fixreg-core` and drop
    // absorbed singletons BEFORE resolving sample-dependent factor bases (`ib(freq).`, `i.`, etc.)
    // so `ivreghdfe` computes frequencies and cross-block bases on the post-singleton sample
    // (black-box StataNow/SE 19.5).
    let mut factor_index_map: HashMap<String, usize> = HashMap::new();
    let mut owned_factors: Vec<OwnedFactorValues> = Vec::new();
    let mut get_or_add_factor = |name: &str| -> Result<usize, SessionError> {
        if let Some(&idx) = factor_index_map.get(name) {
            return Ok(idx);
        }
        let fv = extract_factor_values(session.dataset(), name, sample.kept_rows())?;
        let idx = owned_factors.len();
        owned_factors.push(fv);
        factor_index_map.insert(name.to_string(), idx);
        Ok(idx)
    };

    let mut slope_index_map: HashMap<String, usize> = HashMap::new();
    let mut owned_slopes: Vec<Vec<f64>> = Vec::new();
    let mut get_or_add_slope = |name: &str| -> Result<usize, SessionError> {
        if let Some(&idx) = slope_index_map.get(name) {
            return Ok(idx);
        }
        let sv = extract_numeric_vec(session.dataset(), name, sample.kept_rows())?;
        let idx = owned_slopes.len();
        owned_slopes.push(sv);
        slope_index_map.insert(name.to_string(), idx);
        Ok(idx)
    };

    let mut fr_absorb = Vec::with_capacity(absorb_terms.len());
    for term in &absorb_terms {
        let mut f_indices = Vec::with_capacity(term.factor_vars.len());
        for fv in &term.factor_vars {
            f_indices.push(get_or_add_factor(fv)?);
        }
        let mut s_indices = Vec::with_capacity(term.slope_vars.len());
        for sv in &term.slope_vars {
            s_indices.push(get_or_add_slope(sv)?);
        }
        fr_absorb.push(AbsorbTerm {
            factors: f_indices,
            intercept: term.intercept,
            slopes: s_indices,
            save: term.save_name.is_some(),
        });
    }

    // Build `fixreg_core::api::Vce`.
    let mut cluster_dims: Vec<Vec<usize>> = Vec::with_capacity(cluster_vars.len());
    for cl in &cluster_vars {
        let mut dim = Vec::new();
        for part in cl.split('#') {
            dim.push(get_or_add_factor(part.trim())?);
        }
        cluster_dims.push(dim);
    }

    // The time and the panel of the lags.
    let (mut time_idx, mut panel_idx, mut auto_untimed) = (0, None, false);
    if let (Some(declared), Some((tvar, pvar, _))) = (&declared, &ts_info) {
        let rows = sample.kept_rows();
        let untimed = rows.iter().any(|&row| declared.keys[row].is_none());
        // There, only singletons may have no time.
        auto_untimed = untimed && pvar.is_none() && opt_bw == Some(Bandwidth::Auto);
        let (times, panels) = kernel_factors(session.dataset(), declared, tvar, rows);
        // An absorbed or a cluster variable is a factor already, and has no missing values. The
        // panels are only the same if no row without a time has to be alone.
        let mut factor = |name: Option<&String>, values| {
            let known = name.and_then(|name| factor_index_map.get(name)).copied();
            known.unwrap_or_else(|| {
                owned_factors.push(OwnedFactorValues::Num(values));
                owned_factors.len() - 1
            })
        };
        time_idx = factor(Some(tvar), times);
        if untimed && !auto_untimed || pvar.is_some() {
            panel_idx = Some(factor(pvar.as_ref().filter(|_| !untimed), panels));
        }
    }

    let fr_vce = if let Some(dk_bw) = opt_dkraay {
        let (_, _, delta) = ts_info.as_ref().expect("validated above");
        Vce::Kernel(KernelVce {
            kernel: opt_kernel.unwrap_or(Kernel::Bartlett),
            bw: Bandwidth::Fixed(dk_bw),
            robust: true,
            cluster: vec![vec![time_idx]],
            kiefer: false,
            psd: opt_psd,
            time: TimeVars {
                time: time_idx,
                panel: panel_idx,
                delta: *delta,
            },
        })
    } else if let Some(bw) = opt_bw {
        let (_, _, delta) = ts_info.as_ref().expect("validated above");
        let is_robust = opt_robust || !cluster_dims.is_empty();
        Vce::Kernel(KernelVce {
            kernel: opt_kernel.unwrap_or(Kernel::Bartlett),
            bw,
            robust: is_robust,
            cluster: cluster_dims,
            kiefer: false,
            psd: opt_psd,
            time: TimeVars {
                time: time_idx,
                panel: panel_idx,
                delta: *delta,
            },
        })
    } else if !cluster_dims.is_empty() {
        Vce::Cluster(cluster_dims)
    } else if opt_robust {
        Vce::Robust
    } else {
        Vce::Unadjusted
    };

    let want_any_fe = absorb_terms.iter().any(|t| t.save_name.is_some());
    let split_fw_weights = [1.0f64, (n_eff_kept.saturating_sub(1)) as f64];
    let split_factors_owned: Vec<OwnedFactorValues> = if split_single_fw_row {
        owned_factors
            .iter()
            .map(|f| match f {
                OwnedFactorValues::Num(v) => OwnedFactorValues::Num(vec![v[0], v[0]]),
                OwnedFactorValues::Str { bytes, offsets } => {
                    let s = &bytes[offsets[0] as usize..offsets[1] as usize];
                    let mut b = Vec::with_capacity(s.len() * 2);
                    b.extend_from_slice(s);
                    b.extend_from_slice(s);
                    let len = s.len() as u32;
                    OwnedFactorValues::Str {
                        bytes: b,
                        offsets: vec![0, len, len * 2],
                    }
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let split_slopes_owned: Vec<Vec<f64>> = if split_single_fw_row {
        owned_slopes.iter().map(|s| vec![s[0], s[0]]).collect()
    } else {
        Vec::new()
    };
    let factor_views: Vec<_> = if split_single_fw_row {
        split_factors_owned
            .iter()
            .map(|f| f.as_factor_values())
            .collect()
    } else {
        owned_factors.iter().map(|f| f.as_factor_values()).collect()
    };
    let slope_views: Vec<&[f64]> = if split_single_fw_row {
        split_slopes_owned.iter().map(Vec::as_slice).collect()
    } else {
        owned_slopes.iter().map(Vec::as_slice).collect()
    };

    let prep = Prep {
        n: if split_single_fw_row { 2 } else { n_kept },
        factors: factor_views,
        absorb: fr_absorb,
        slope_vars: slope_views,
        weights: if split_single_fw_row {
            Some(&split_fw_weights)
        } else {
            sample.weights()
        },
        weight_kind: to_fixreg_weight_kind(sample.weight_kind()),
        vce: fr_vce,
        drop_singletons: has_absorb && !opt_keepsingletons,
        family: Family::Gaussian,
        y_for_sep: None,
        sep_fe: false,
    };

    // `Ctx.interrupt` polls the session's cancellation token between kernels/iterations.
    let cancel = session.cancel_token().clone();
    let ctx = make_ctx(&cancel, session.processors());
    let no_auto = || SessionError::not_implemented("bw(auto) with missing times");
    let prepared = FrSession::prepare(prep, &ctx);
    let mut fr_session = prepared.map_err(|error| match map_fixreg_error(error) {
        repeats if auto_untimed && repeats.rc() == 451 => no_auto(),
        other => other,
    })?;

    // Map `fixreg-core` singleton drops back to original dataset rows.
    let dropped_kept: Vec<usize> = if split_single_fw_row {
        Vec::new()
    } else {
        fr_session
            .keep()
            .iter()
            .enumerate()
            .filter_map(|(idx, &kept)| (!kept).then_some(idx))
            .collect()
    };
    let solver_map = sample.project_solver_drops(&dropped_kept)?;
    let post_singleton_rows = solver_map.solver_to_original();
    if let Some(declared) = &declared {
        if auto_untimed && (post_singleton_rows.iter()).any(|&row| declared.keys[row].is_none()) {
            return Err(no_auto());
        }
        check_neighbours(session.dataset(), declared, post_singleton_rows)?;
    }

    // Expand `exog`, `endog`, and `inst` via faithful Stata `fvexpand` over the exact
    // post-singleton estimation sample, validate within- and cross-list base consistency,
    // deduplicate cells across lists (`e(dups)`), and materialize design matrices directly.
    let iv_lists = resolve_iv_expanded_lists(
        session.dataset(),
        &sample,
        post_singleton_rows,
        &exog_raw,
        &endog_raw,
        &inst_raw,
        report_constant,
    )?;
    let endog_exp = iv_lists.endog_exp;
    let exog_exp = iv_lists.exog_exp;
    let inst_exp = iv_lists.inst_exp;
    let instd_typed = iv_lists.instd_typed;
    let inexog_typed = iv_lists.inexog_typed;
    let exexog_typed = iv_lists.exexog_typed;
    let dups_list = iv_lists.dups;

    // Black-box Stata `ivreghdfe, absorb(...)` and `ivreg2, partial(...)` reject a 1-way cluster
    // variable that also appears as an ACTIVE (non-omitted) plain model variable (`depvar`,
    // `exog`, `endog`, or `inst`) with `r(198)` because model variables are partialled out in
    // place. Explicitly omitted terms (`o.h`, `co.h`, `0b.h`, `1o.h`) and factor indicators
    // (`1.h`, `i.h`, `c.h#c.r`) are allowed.
    if (has_absorb || !partial_raw.is_empty()) && cluster_vars.len() == 1 {
        let cl = resolve_var_abbrev(session.dataset(), &cluster_vars[0]);
        let is_active_plain = cl == depvar
            || exog_exp
                .spec
                .columns
                .iter()
                .any(|c| !c.is_omitted && c.stripe.1 == cl)
            || endog_exp
                .spec
                .columns
                .iter()
                .any(|c| !c.is_omitted && c.stripe.1 == cl)
            || inst_exp
                .spec
                .columns
                .iter()
                .any(|c| !c.is_omitted && c.stripe.1 == cl);
        if is_active_plain {
            return Err(SessionError::runtime(
                198,
                format!("cluster variable {cl} cannot also be a model variable in {cmd_name}"),
            ));
        }
    }

    // Build combined `[endog..., exog..., _cons?]` design spec for `e(b)`, `e(V)`, and `predict`.
    let endog_full_len = endog_exp.spec.n_cols();
    let cons_in_exog_idx = report_constant.then(|| exog_exp.spec.n_cols() - 1);
    let mut combined_columns = endog_exp.spec.columns.clone();
    combined_columns.extend(exog_exp.spec.columns.clone());
    let mut combined_factor_levels = endog_exp.spec.factor_levels.clone();
    for (k, v) in &exog_exp.spec.factor_levels {
        combined_factor_levels
            .entry(k.clone())
            .or_insert_with(|| v.clone());
    }
    let mut combined_spec = FittedDesignSpec {
        equation: String::new(),
        columns: combined_columns,
        factor_levels: combined_factor_levels,
        include_constant: report_constant,
        aliases: None,
        alias_snapshot: None,
    };
    let cons_combined_idx = report_constant.then(|| combined_spec.n_cols() - 1);

    let active_endog_indices = endog_exp.spec.active_col_indices();
    let active_exog_indices: Vec<usize> = exog_exp
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|&i| Some(i) != cons_in_exog_idx)
        .collect();
    let active_inst_indices = inst_exp.spec.active_col_indices();

    // Gather row-major layout `[y, exog..., endog..., inst...]` over post-singleton kept rows.
    let y_solver: Vec<f64> = solver_map
        .solver_to_kept()
        .iter()
        .map(|&ki| y_vals[ki])
        .collect();
    let solver_columns = |expanded: &ExpandedDesignMatrix, indices: &[usize]| -> Vec<Vec<f64>> {
        let rows = solver_map.solver_to_kept();
        let all = is_identity_rows(rows, expanded.n_rows);
        let columns = indices.iter().map(|&idx| &expanded.full_columns[idx]);
        columns
            .map(|column| match all {
                true => column.clone(),
                false => rows.iter().map(|&ki| column[ki]).collect(),
            })
            .collect()
    };
    let mut exog_solver = solver_columns(&exog_exp, &active_exog_indices);
    let mut endog_solver = solver_columns(&endog_exp, &active_endog_indices);
    let mut inst_solver = solver_columns(&inst_exp, &active_inst_indices);

    let sqrt_w_solver: Vec<f64> = match sample.weights() {
        Some(ws) => solver_map
            .solver_to_kept()
            .iter()
            .map(|&ki| ws[ki].max(0.0).sqrt())
            .collect(),
        None => vec![1.0; solver_map.n_solver()],
    };

    // Screen endogenous regressors matching black-box Stata `ivreg2` / `ivreghdfe`:
    // - zero, constant (when `report_constant`), or collinear with earlier kept `endog` -> omit
    //   in place (`e(collin)`).
    // - otherwise collinear with the full instrument space `[exog, _cons?, inst]` (whether from
    //   `exog` alone, `inst` alone, or both) -> reclassify to `e(ecollin)` and prepend BEFORE
    //   original `exog` so the reclassified column (`2.h#1.g`) is retained over a collinear
    //   original `exog` column (`1.g#2.h`).
    //
    // Compress `[1?, exog, inst, endog]` once via cache-resident chunked TSQR into tiny
    // `r_rows <= k_tot` columns; by Householder orthogonal invariance (`Q' Q = I`), every
    // downstream `gs_try_append` / `gs_residual_norm` / `weighted_norm` matches full-`N` MGS
    // while avoiding `O(N * K^2)` passes and `O(N * K)` basis allocations.
    let n_solver = solver_map.n_solver();
    let threads = session.processors();
    let n_exog_raw = exog_solver.len();
    let n_inst_raw = inst_solver.len();
    // `partial()` never reports the constant, so there the fit itself can use the levelled column.
    let level_out = report_constant && !has_absorb;
    if level_out && !partial_raw.is_empty() {
        for col in exog_solver
            .iter_mut()
            .chain(&mut inst_solver)
            .chain(&mut endog_solver)
        {
            if let Some(levelled) = without_level(col) {
                *col = levelled;
            }
        }
    }
    let screened_cols: Vec<Cow<'_, [f64]>> = exog_solver
        .iter()
        .chain(&inst_solver)
        .chain(&endog_solver)
        .map(
            |col| match level_out.then(|| without_level(col)).flatten() {
                Some(levelled) => Cow::Owned(levelled),
                None => Cow::Borrowed(col.as_slice()),
            },
        )
        .collect();
    let tsqr_inputs: Vec<&[f64]> = screened_cols.iter().map(AsRef::as_ref).collect();
    let (r_ones, r_cols, r_unit_w) = project_columns_via_tsqr(
        &tsqr_inputs,
        report_constant && n_solver > 0,
        &sqrt_w_solver,
        threads,
        &cancel,
    )?;

    drop(tsqr_inputs);
    drop(screened_cols);
    // Analytic and probability weights count as rescaled to sum to the number of observations.
    let min_ss = (!has_absorb).then(|| match (sample.weight_kind(), sample.weights()) {
        (Some(WeightKind::Analytic | WeightKind::Probability), Some(_)) => {
            let sum_w: f64 = sqrt_w_solver.iter().map(|sw| sw * sw).sum();
            IVREG2_MIN_UNEXPLAINED_SS * sum_w / n_solver.max(1) as f64
        }
        _ => IVREG2_MIN_UNEXPLAINED_SS,
    });
    let mut q_endog_seen = CollinScreen::new(r_ones.as_deref(), &r_unit_w, min_ss);
    let mut q_exog = q_endog_seen.clone();
    for r_col in &r_cols[..n_exog_raw] {
        q_exog.keep(r_col);
    }
    let mut q_full_z = q_exog.clone();
    for r_col in &r_cols[n_exog_raw..n_exog_raw + n_inst_raw] {
        q_full_z.keep(r_col);
    }

    // Track `(combined_idx, col_values)` for effective exogenous and endogenous columns.
    let mut reclassified_exog: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut reclassified_exog_r: Vec<&[f64]> = Vec::new();
    let mut eff_endog: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut eff_endog_r: Vec<&[f64]> = Vec::new();
    let mut reclassified_endog_indices: Vec<usize> = Vec::new();
    let mut any_endog_reclassified = false;
    let mut joint_reclassified = false;
    let mut q_z_plus_endog = q_full_z.clone();

    for (e_pos, (&endog_idx, col)) in active_endog_indices.iter().zip(endog_solver).enumerate() {
        let r_col = r_cols[n_exog_raw + n_inst_raw + e_pos].as_slice();
        if !q_endog_seen.keep(r_col) {
            // Zero, or collinear with `_cons` or an earlier kept endogenous regressor -> omit.
            combined_spec.mark_collinear_omitted(endog_idx);
            any_endog_reclassified = true;
            continue;
        }
        let in_z = q_full_z.explains(r_col);
        if in_z || q_z_plus_endog.explains(r_col) {
            // Explained by `[exog, _cons?, inst]` (or jointly with earlier kept `endog`, e.g.
            // `0b.h#1.g + 1.h#1.g == 1.g` in `B095`) -> reclassify to `e(ecollin)` and place
            // BEFORE original `exog`.
            joint_reclassified |= !in_z;
            q_exog.keep(r_col);
            q_full_z.keep(r_col);
            q_z_plus_endog.keep(r_col);
            reclassified_exog.push((endog_idx, col));
            reclassified_exog_r.push(r_col);
            reclassified_endog_indices.push(endog_idx);
            any_endog_reclassified = true;
        } else {
            q_z_plus_endog.keep(r_col);
            eff_endog.push((endog_idx, col));
            eff_endog_r.push(r_col);
        }
    }

    // When an endogenous regressor was reclassified only because it was jointly collinear with
    // `[Z, earlier_endog]` (e.g. `1.h#1.g = 1.g - 0b.h#1.g` in `B095` or
    // `0b.h#1.g + 1.h#1.g + 2.h#1.g = 1.g` in `B019`), Stata keeps the remaining `endog` active
    // in `e(instd0)` while recording any `endog` column now collinear with `[Z, earlier_endog]`
    // in `e(collin)`.
    let mut joint_endog_collin_indices: Vec<usize> = Vec::new();
    if joint_reclassified {
        let mut q_check = q_full_z.clone();
        for ((endog_idx, _), &r_col) in eff_endog.iter().zip(&eff_endog_r) {
            if !q_check.keep(r_col) {
                joint_endog_collin_indices.push(*endog_idx);
            }
        }
    }

    let mut eff_exog: Vec<(usize, Vec<f64>)> =
        Vec::with_capacity(reclassified_exog.len() + active_exog_indices.len());
    let mut eff_exog_r: Vec<&[f64]> =
        Vec::with_capacity(reclassified_exog_r.len() + active_exog_indices.len());
    eff_exog.extend(reclassified_exog);
    eff_exog_r.extend(reclassified_exog_r);
    for (j, (&exog_idx, col)) in active_exog_indices.iter().zip(exog_solver).enumerate() {
        eff_exog.push((endog_full_len + exog_idx, col));
        eff_exog_r.push(r_cols[j].as_slice());
    }

    // Match Stata `ivreg2` stripe order when endogenous regressors are reclassified to exogenous:
    // `[remaining_endog..., reclassified_exog..., original_exog..., _cons?]`.
    let mut cons_combined_idx = cons_combined_idx;
    if !reclassified_endog_indices.is_empty() {
        let total_cols = combined_spec.n_cols();
        let mut new_order: Vec<usize> = Vec::with_capacity(total_cols);
        for i in 0..endog_full_len {
            if !reclassified_endog_indices.contains(&i) {
                new_order.push(i);
            }
        }
        for &i in &reclassified_endog_indices {
            new_order.push(i);
        }
        for i in endog_full_len..total_cols {
            new_order.push(i);
        }
        let mut old_to_new = vec![0usize; total_cols];
        let old_cols = std::mem::take(&mut combined_spec.columns);
        let mut new_cols = Vec::with_capacity(total_cols);
        for (new_idx, &old_idx) in new_order.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
            new_cols.push(old_cols[old_idx].clone());
        }
        combined_spec.columns = new_cols;
        for (idx, _) in &mut eff_endog {
            *idx = old_to_new[*idx];
        }
        for (idx, _) in &mut eff_exog {
            *idx = old_to_new[*idx];
        }
        for idx in &mut joint_endog_collin_indices {
            *idx = old_to_new[*idx];
        }
        if let Some(ci) = cons_combined_idx.as_mut() {
            *ci = old_to_new[*ci];
        }
    }

    if let Some(err) = unsettled_partial {
        let first_exog = endog_full_len - reclassified_endog_indices.len();
        let moved: Vec<&String> = combined_spec.columns[first_exog..endog_full_len]
            .iter()
            .flat_map(|col| &col.components)
            .filter_map(|component| match component {
                FittedComponent::Continuous { var, .. }
                | FittedComponent::FactorLevel { var, .. } => Some(var),
                FittedComponent::Constant => None,
            })
            .chain(&pre_exog.referenced_vars)
            .collect();
        if check_named_role(session.dataset(), &partial_raw, &moved, "partial").is_err() {
            return Err(err);
        }
    }

    // Filter out excluded instruments made redundant by reclassified endogenous regressors
    // (`inst_redundant[j]` for the `j`-th active instrument, reported in `e(collin)`).
    let mut inst_redundant = vec![false; inst_solver.len()];
    let (eff_inst, eff_inst_r): (Vec<Vec<f64>>, Vec<&[f64]>) = if any_endog_reclassified {
        let mut q_running = q_exog.clone();
        let mut kept = Vec::new();
        let mut kept_r = Vec::new();
        for (j, col) in inst_solver.into_iter().enumerate() {
            let r_col = r_cols[n_exog_raw + j].as_slice();
            if q_running.keep(r_col) {
                kept.push(col);
                kept_r.push(r_col);
            } else {
                inst_redundant[j] = true;
            }
        }
        (kept, kept_r)
    } else {
        let kept_r = (0..n_inst_raw)
            .map(|j| r_cols[n_exog_raw + j].as_slice())
            .collect();
        (inst_solver, kept_r)
    };
    // Active-instrument position of every instrument sent to the solver.
    let eff_inst_pos: Vec<usize> = (0..inst_redundant.len())
        .filter(|&j| !inst_redundant[j])
        .collect();

    let nx_eff = eff_exog.len();
    let ne_eff = eff_endog.len();
    let ni_eff = eff_inst.len();

    // The solver only recognises collinearity up to rounding. An included regressor or instrument
    // blanked here is reported by it as collinear (`e(collin)`, `o.` stripe).
    let mut eff_inst = eff_inst;
    let mut z_rank = q_full_z.basis.len();
    let mut ni_left = ni_eff;
    let inst_name = |pos: usize| {
        let col = &inst_exp.spec.columns[active_inst_indices[pos]];
        col.stripe.1.clone()
    };
    let mut dropped_from_z: HashSet<String> = HashSet::new();
    if !has_absorb {
        let mut kept = CollinScreen::new(r_ones.as_deref(), &r_unit_w, min_ss);
        for ((ci, col), r_col) in eff_exog.iter_mut().zip(&eff_exog_r) {
            if !kept.keep(r_col) {
                col.fill(0.0);
                dropped_from_z.insert(combined_spec.columns[*ci].stripe.1.clone());
            }
        }
        for ((col, r_col), &pos) in eff_inst.iter_mut().zip(&eff_inst_r).zip(&eff_inst_pos) {
            if !kept.keep(r_col) {
                col.fill(0.0);
                ni_left -= 1;
                dropped_from_z.insert(inst_name(pos));
            }
        }
        z_rank = kept.basis.len();
    }
    // Black-box Stata 19.5: `orthog()` names a column still in the instrument list, whatever list
    // it was typed in. One that was dropped is r(198), one moved there from the endogenous
    // regressors is fine; that comes before the order condition (r(481)).
    let left_in_z: HashSet<String> = eff_exog
        .iter()
        .map(|&(ci, _)| combined_spec.columns[ci].stripe.1.clone())
        .chain(eff_inst_pos.iter().map(|&pos| inst_name(pos)))
        .filter(|name| !dropped_from_z.contains(name))
        .collect();

    if ne_eff > 0 && ni_left < ne_eff {
        if !orthog_test.is_empty() {
            let orthog_refs: Vec<&String> = pre_exog
                .referenced_vars
                .iter()
                .chain(pre_inst.referenced_vars.iter())
                .collect();
            for tok in &orthog_test {
                if left_in_z.contains(tok) {
                    continue;
                }
                if tok.contains('.') || tok.contains('#') {
                    let pre = fv_preparse_list(session.dataset(), tok)?;
                    for v in &pre.referenced_vars {
                        if dropped_from_z.contains(tok)
                            || !orthog_refs.iter().any(|a| a.as_str() == v.as_str())
                        {
                            return Err(SessionError::syntax(format!(
                                "{tok} listed in orthog() is not an instrument"
                            )));
                        }
                    }
                } else {
                    let resolved = resolve_var_abbrev(session.dataset(), tok);
                    if !left_in_z.contains(resolved.as_str()) {
                        return Err(SessionError::syntax(format!(
                            "{tok} listed in orthog() is not an instrument"
                        )));
                    }
                }
            }
        }
        return Err(SessionError::runtime(
            481,
            "equation not identified; must have at least as many instruments not in the regression as there are instrumented variables",
        ));
    }

    // `partial()` reports nothing on its regressors, so fit with an orthonormal basis of what they
    // span beside the constant, and with that taken out of the other columns, as `ivreg2` does.
    // Near copies among them, or columns far from zero, then cost the fit no digits.
    let partial_terms = partial_term_keys(session.dataset(), post_singleton_rows, &partial_raw);
    let mut partial_basis: Option<Vec<Vec<f64>>> = None;
    if !has_absorb
        && let Ok(terms) = &partial_terms
        && !terms.is_empty()
    {
        let keys: HashSet<&IvOrderedCellKey> = terms.iter().map(|(_, key)| key).collect();
        let (mut partialled, others): (Vec<_>, Vec<_>) =
            eff_exog.iter_mut().partition(|(ci, col)| {
                col.iter().any(|v| *v != 0.0)
                    && fitted_col_ordered_cell_key(&combined_spec.columns[*ci])
                        .is_some_and(|key| keys.contains(&key))
            });
        let ones = report_constant.then(|| vec![1.0; n_solver]);
        let mut cols: Vec<&[f64]> = ones.iter().map(Vec::as_slice).collect();
        cols.extend(partialled.iter().map(|(_, col)| col.as_slice()));
        let w: Vec<f64> = sqrt_w_solver.iter().map(|sw| sw * sw).collect();
        let n_cols = cols.len();
        let basis = civ_partial_basis(&cols, &w);
        if basis.len() == n_cols {
            for ((_, col), q) in partialled.iter_mut().rev().zip(basis.iter().rev()) {
                col.copy_from_slice(q);
            }
            for (_, col) in others.into_iter().chain(&mut eff_endog) {
                civ_project_out(col, &basis, &w);
            }
            for col in &mut eff_inst {
                civ_project_out(col, &basis, &w);
            }
            partial_basis = Some(basis);
        }
    }

    let n_obs_eff: usize = match (sample.weight_kind(), sample.weights()) {
        (Some(WeightKind::Frequency), Some(ws)) => solver_map
            .solver_to_kept()
            .iter()
            .map(|&ki| ws[ki])
            .sum::<f64>()
            .round() as usize,
        (Some(WeightKind::Importance), Some(ws)) => solver_map
            .solver_to_kept()
            .iter()
            .map(|&ki| ws[ki])
            .sum::<f64>()
            .trunc() as usize,
        _ => n_solver,
    };

    // Black-box Stata `ivreghdfe 1.1.4` with `absorb(...)` runs pre-demeaning collinearity
    // checks without a constant on `[exog, inst]` before partialling out FEs: columns collinear
    // only with absorbed FEs (zero after demeaning, independent before) remain in `e(inexog1)` /
    // `e(exexog1)` / `e(exexog_ct)` (not `e(collin)`) with zero coefficients, and `n_in + n_ex >= N`
    // raises `r(2001)` ("insufficient observations"). For non-absorb `ivreg2`, `rank(Z) >= N_eff`
    // raises `r(2001)`.
    let (pre_fe_exog_collin, pre_fe_inst_collin, pre_fe_in_ct, pre_fe_ex_ct) = if has_absorb {
        let mut q_pre: Vec<Vec<f64>> = Vec::new();
        let mut exog_c = vec![false; nx_eff];
        for (j, &r_col) in eff_exog_r.iter().enumerate() {
            if gs_try_append(&mut q_pre, r_col, &r_unit_w).is_none() {
                exog_c[j] = true;
            }
        }
        let mut inst_c = vec![false; ni_eff];
        for (j, &r_col) in eff_inst_r.iter().enumerate() {
            if gs_try_append(&mut q_pre, r_col, &r_unit_w).is_none() {
                inst_c[j] = true;
            }
        }
        let in_ct = exog_c.iter().filter(|&&c| !c).count();
        let ex_ct = inst_c.iter().filter(|&&c| !c).count();
        if in_ct + ex_ct >= n_obs_eff {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        (exog_c, inst_c, in_ct, ex_ct)
    } else {
        if z_rank >= n_obs_eff && partial_raw.is_empty() {
            // Black-box Stata `ivreg2`: when 2SLS `(b, V)` are finite (`N > k` with `small`, or
            // `N >= k` without `small`), `ivreg2` executes `ereturn post b V` (clearing prior `e()`
            // and posting `e(b)`, `e(V)`, `e(properties) = "b V"`) before failing with `r(2001)`
            // when `rank(Z) >= N`.
            let mut q_x = CollinScreen::new(r_ones.as_deref(), &r_unit_w, min_ss);
            for r_col in eff_endog_r.iter().chain(&eff_exog_r) {
                q_x.keep(r_col);
            }
            let k_est = q_x.basis.len();
            let can_post_bv = k_est > 0
                && opt_bw.is_none()
                && opt_dkraay.is_none()
                && !split_single_fw_row
                && (n_obs_eff > k_est || (!effective_small && n_obs_eff >= k_est));
            if can_post_bv {
                let ex_all: Vec<(usize, &[f64])> =
                    eff_exog.iter().map(|(ci, c)| (*ci, c.as_slice())).collect();
                let en_all: Vec<(usize, &[f64])> = eff_endog
                    .iter()
                    .map(|(ci, c)| (*ci, c.as_slice()))
                    .collect();
                let in_all: Vec<&[f64]> = eff_inst.iter().map(Vec::as_slice).collect();
                if let Some((idx_map, beta_new, v_new)) = recompute_joint_endog_2sls(
                    &mut fr_session,
                    report_constant,
                    effective_small,
                    opt_robust,
                    &y_solver,
                    &ex_all,
                    &en_all,
                    &in_all,
                    cons_combined_idx,
                    0.0,
                    threads,
                ) {
                    let n_cols_tot = combined_spec.n_cols();
                    let k_sub = idx_map.len();
                    let mut b_tmp = vec![0.0f64; n_cols_tot];
                    let mut v_tmp = vec![0.0f64; n_cols_tot * n_cols_tot];
                    for (r, &ri) in idx_map.iter().enumerate() {
                        b_tmp[ri] = beta_new[r];
                        for (c, &ci) in idx_map.iter().enumerate() {
                            v_tmp[ri * n_cols_tot + ci] = v_new[r * k_sub + c];
                        }
                    }
                    let stripes = canonicalize_eb_stripes(combined_spec.stripes());
                    session.clear_estimation();
                    let er = session.e_returns_mut();
                    er.set_macro("properties", "b V");
                    er.set_matrix(
                        "b",
                        StataMatrix::new(
                            1,
                            n_cols_tot,
                            vec![(String::new(), "y1".to_string())],
                            stripes.clone(),
                            b_tmp.into_iter().map(f64_cell).collect(),
                        ),
                    );
                    er.set_matrix(
                        "V",
                        StataMatrix::new(
                            n_cols_tot,
                            n_cols_tot,
                            stripes.clone(),
                            stripes,
                            v_tmp.into_iter().map(f64_cell).collect(),
                        ),
                    );
                }
            }
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        (Vec::new(), Vec::new(), 0, 0)
    };

    // When `has_absorb` uses a single pure-intercept FE and `[exog, inst]` has more columns than
    // the physical post-FE dimension (`n_solver - n_fe_groups`), zero out post-FE-collinear
    // instrument columns before passing `Z` to `fixreg-core` so numerical near-zero pivots do not
    // corrupt `P_Z` (e.g. `R1_030` `[fw=wfv]`) or inflate `e(rankzz)` by +1 (`R1_072`, `R1_088`).
    let inst_for_solver: Option<Vec<Vec<f64>>> = if has_absorb
        && absorb_terms.len() == 1
        && absorb_terms[0].intercept
        && absorb_terms[0].slope_vars.is_empty()
        && ni_eff > 0
    {
        let mut group_keys: Vec<Vec<u64>> =
            vec![Vec::with_capacity(absorb_terms[0].factor_vars.len()); n_solver];
        let mut valid_keys = true;
        for fv in &absorb_terms[0].factor_vars {
            if let Some(&f_idx) = factor_index_map.get(fv) {
                match &owned_factors[f_idx] {
                    OwnedFactorValues::Num(vals) => {
                        for (si, &ki) in solver_map.solver_to_kept().iter().enumerate() {
                            let v = vals[ki];
                            group_keys[si].push(if v == 0.0 { 0u64 } else { v.to_bits() });
                        }
                    }
                    OwnedFactorValues::Str { bytes, offsets } => {
                        let mut str_ids: HashMap<&[u8], u64> = HashMap::new();
                        for (si, &ki) in solver_map.solver_to_kept().iter().enumerate() {
                            let start = offsets[ki] as usize;
                            let end = offsets[ki + 1] as usize;
                            let slice = &bytes[start..end];
                            let next_id = str_ids.len() as u64;
                            let id = *str_ids.entry(slice).or_insert(next_id);
                            group_keys[si].push(id);
                        }
                    }
                }
            } else {
                valid_keys = false;
                break;
            }
        }
        if valid_keys {
            let mut g_map: HashMap<Vec<u64>, usize> = HashMap::new();
            let mut g_ids = Vec::with_capacity(n_solver);
            for k in group_keys {
                let next = g_map.len();
                let gid = *g_map.entry(k).or_insert(next);
                g_ids.push(gid);
            }
            let n_groups = g_map.len();
            if nx_eff + ni_eff > n_solver.saturating_sub(n_groups) {
                let demean_1fe = |col: &[f64]| -> Vec<f64> {
                    let mut num = vec![0.0f64; n_groups];
                    let mut den = vec![0.0f64; n_groups];
                    for i in 0..n_solver {
                        let w = sqrt_w_solver[i] * sqrt_w_solver[i];
                        let gid = g_ids[i];
                        num[gid] += w * col[i];
                        den[gid] += w;
                    }
                    let means: Vec<f64> = num
                        .iter()
                        .zip(&den)
                        .map(|(&s, &d)| if d > 0.0 { s / d } else { 0.0 })
                        .collect();
                    (0..n_solver).map(|i| col[i] - means[g_ids[i]]).collect()
                };
                let mut q_post: Vec<Vec<f64>> = Vec::new();
                for (_, col) in &eff_exog {
                    let dm = demean_1fe(col);
                    gs_try_append(&mut q_post, &dm, &sqrt_w_solver);
                }
                let mut cleaned = Vec::with_capacity(ni_eff);
                let mut any_zeroed = false;
                for col in &eff_inst {
                    let dm = demean_1fe(col);
                    if gs_try_append(&mut q_post, &dm, &sqrt_w_solver).is_some() {
                        cleaned.push(col.clone());
                    } else {
                        cleaned.push(vec![0.0; n_solver]);
                        any_zeroed = true;
                    }
                }
                any_zeroed.then_some(cleaned)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    // Every model, including one with no endogenous regressor left (`ivreg2 y w d` or, after
    // duplicate removal, `ivreg2 y w d (d = z q)`), runs through the `ivreg2`-semantics IV
    // solver: black-box Stata 19.5 then still reports the overidentification test of the
    // excluded instruments (`e(j)`, `e(sargan)`, robust / cluster `e(j)`), `e(rankzz)` /
    // `e(rankS)`, and `e(df_r)` only with `small`.
    let no_endog = ne_eff == 0;
    let (fr_res, cons_kept, mut b_full, mut v_full, n_joint_endog_dropped, n_fe_endog_absorbed) = {
        let mut split_owned_cols: Vec<Vec<f64>> = Vec::new();
        let mut col_slices: Vec<&[f64]> = Vec::with_capacity(1 + nx_eff + ne_eff + ni_eff);
        let inst_slice_src = inst_for_solver.as_deref().unwrap_or(&eff_inst);
        if split_single_fw_row {
            split_owned_cols.push(vec![y_solver[0], y_solver[0]]);
            for (_, col) in &eff_exog {
                split_owned_cols.push(vec![col[0], col[0]]);
            }
            for (_, col) in &eff_endog {
                split_owned_cols.push(vec![col[0], col[0]]);
            }
            for col in inst_slice_src {
                split_owned_cols.push(vec![col[0], col[0]]);
            }
            for col in &split_owned_cols {
                col_slices.push(col.as_slice());
            }
        } else {
            col_slices.push(y_solver.as_slice());
            for (_, col) in &eff_exog {
                col_slices.push(col.as_slice());
            }
            for (_, col) in &eff_endog {
                col_slices.push(col.as_slice());
            }
            for col in inst_slice_src {
                col_slices.push(col.as_slice());
            }
        }

        let rows_block = fr_session
            .gather(&col_slices, &ctx)
            .map_err(map_fixreg_error)?;
        let layout = Layout {
            nx: nx_eff,
            nendog: ne_eff,
            ninst: ni_eff,
        };
        let spec = Spec {
            tol,
            maxiter,
            dof: DofOptions::default(),
            noconstant: effective_noconstant,
            want_resid: resid_var.is_some(),
            want_d: false,
            want_fe: want_any_fe,
            want_groupvar: false,
            iv: IvOptions {
                first: opt_first || save_first,
                ffirst: opt_ffirst || opt_sfirst,
                small: effective_small,
                report_constant,
                sdofminus: None,
                dofminus: 0.0,
            },
        };

        let fr_res = fr_session
            .iv(rows_block, &layout, &spec, &ctx)
            .map_err(map_fixreg_error)?;

        let b_mat = fr_res
            .matrix("b")
            .ok_or_else(|| SessionError::runtime(198, "fixreg-core missing e(b)"))?;
        let v_mat = fr_res
            .matrix("V")
            .ok_or_else(|| SessionError::runtime(198, "fixreg-core missing e(V)"))?;

        let k_fr = ne_eff + nx_eff + usize::from(report_constant);
        if b_mat.data.len() != k_fr || v_mat.data.len() != k_fr * k_fr {
            return Err(SessionError::runtime(
                198,
                format!(
                    "fixreg-core returned IV b({})/V({}) mismatched with expected width {k_fr}",
                    b_mat.data.len(),
                    v_mat.data.len()
                ),
            ));
        }

        let cons_kept = fr_res
            .scalar("cons")
            .is_some_and(|c| c.is_finite() && c >= 0.5);

        let mut fr_to_combined: Vec<usize> = Vec::with_capacity(k_fr);
        let mut fr_omitted: Vec<bool> = Vec::with_capacity(k_fr);
        let mut n_joint_endog_dropped = 0usize;
        let mut n_fe_endog_absorbed = 0usize;

        for (j, &(combined_idx, _)) in eff_endog.iter().enumerate() {
            let omitted = fr_res.status.get(nx_eff + j).copied().unwrap_or(0) != 0;
            if omitted {
                if joint_endog_collin_indices.contains(&combined_idx) {
                    // Black-box Stata `ivreg2` keeps an endogenous regressor that became
                    // collinear with `eff_exog` only via joint reclassification (`e1 + e2 = exog`)
                    // active in `e(instd0)`/`e(endog_ct)` while recording it once in `e(collin)`.
                    n_joint_endog_dropped += 1;
                } else if has_absorb {
                    // Black-box Stata `ivreghdfe`: an endogenous regressor that is non-collinear
                    // before FE demeaning but absorbed by `absorb(...)` stays in `e(instd0)` /
                    // `e(instd1)` / `e(endog_ct)` with zero coef and zero smallest canonical root.
                    n_fe_endog_absorbed += 1;
                } else {
                    combined_spec.mark_collinear_omitted(combined_idx);
                }
            }
            fr_to_combined.push(combined_idx);
            fr_omitted.push(omitted);
        }
        for (j, &(combined_idx, _)) in eff_exog.iter().enumerate() {
            let omitted = fr_res.status.get(j).copied().unwrap_or(0) != 0;
            let mark_collin = if has_absorb {
                pre_fe_exog_collin.get(j).copied().unwrap_or(false)
            } else {
                omitted
            };
            if mark_collin {
                combined_spec.mark_collinear_omitted(combined_idx);
            }
            fr_to_combined.push(combined_idx);
            fr_omitted.push(omitted);
        }
        if let Some(ci) = cons_combined_idx {
            let omitted = !cons_kept;
            if omitted {
                combined_spec.mark_collinear_omitted(ci);
            }
            fr_to_combined.push(ci);
            fr_omitted.push(omitted);
        }
        // Excluded instruments the solver dropped as collinear (`e(collin)`).
        for (j, &pos) in eff_inst_pos.iter().enumerate() {
            let dropped = if has_absorb {
                pre_fe_inst_collin.get(j).copied().unwrap_or(false)
            } else {
                fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) != 0
            };
            if dropped {
                inst_redundant[pos] = true;
            }
        }

        let (b_full, v_full) = embed_iv_b_v(
            combined_spec.n_cols(),
            k_fr,
            &fr_to_combined,
            &fr_omitted,
            &b_mat.data,
            &v_mat.data,
            1.0,
        );
        (
            fr_res,
            cons_kept,
            b_full,
            v_full,
            n_joint_endog_dropped,
            n_fe_endog_absorbed,
        )
    };

    let n_obs = session.dataset().n_obs();

    // Populate `e()` scalars matching Stata `ivreg2` / `ivreghdfe`.
    let mut scalars = BTreeMap::new();
    for (k, v) in &fr_res.scalars {
        // Internal `fixreg-core` helper scalars not exposed as Stata `e()` scalars.
        if matches!(k.as_str(), "ic" | "hac_T" | "dkraay_bw") {
            continue;
        }
        // Only emit HDFE scalars when `absorb(...)` was actually used.
        if !has_absorb
            && matches!(
                k.as_str(),
                "df_a"
                    | "df_a_initial"
                    | "df_a_redundant"
                    | "df_a_nested"
                    | "num_singletons"
                    | "N_full"
            )
        {
            continue;
        }
        // `fixreg-core` counts `_cons` inside `inexog_ct` when `cons_kept == true`, whereas
        // Stata `ivreg2` excludes `_cons` from `e(inexog_ct)`.
        let adjusted = if k == "inexog_ct" && cons_kept {
            (*v - 1.0).max(0.0)
        } else {
            *v
        };
        if adjusted.is_finite() {
            scalars.insert(k.clone(), StataScalar::from_f64(adjusted));
        } else if matches!(
            k.as_str(),
            "F" | "Fp" | "j" | "sargan" | "condxx" | "condzz"
        ) {
            scalars.insert(k.clone(), StataScalar::Missing(StataMissing::Dot));
        }
    }
    // With a single physical observation under `[fw=...]`, residuals are identically zero so
    // `e(V)` is the zero matrix and Stata reports `e(rankV) = 0`.
    if split_single_fw_row && scalars.contains_key("rankV") {
        scalars.insert("rankV".to_string(), StataScalar::from_f64(0.0));
    }
    // When `has_absorb` and `robust`/`cluster` produce exact-zero residuals (e.g. `y` completely
    // absorbed by FEs or unweighted all-singleton FE under `keepsingletons`), or leave zero
    // un-nested physical residual DOF (`n_solver <= df_a + rankxx`, e.g. `in 1/2 [fw=w3],
    // absorb(fe) robust`), Stata `ivreghdfe` fails with `r(504)` (`matrix has missing values`).
    // Nested-FE fits with positive demeaned `y` variation (e.g. an almost-singleton FE nested in
    // a coarser cluster) succeed (`rc=0`).
    if has_absorb && (opt_robust || !cluster_vars.is_empty()) {
        let df_a = fr_res.scalar("df_a").unwrap_or(0.0);
        let rankxx = fr_res.scalar("rankxx").unwrap_or(0.0);
        let rss_v = fr_res.scalar("rss").unwrap_or(1.0);
        let yy_v = fr_res.scalar("yy").unwrap_or(1.0);
        if (rss_v == 0.0 && yy_v == 0.0)
            || ((n_solver as f64) <= df_a + rankxx + 1e-9
                && rankxx > 0.0
                && rss_v <= 1e-24 * yy_v.max(1.0))
        {
            return Err(SessionError::runtime(504, "matrix has missing values"));
        }
    }
    // When `has_absorb` leaves `N - sdofminus - rankxx <= 0` (e.g. `ivreghdfe` on a tiny sample
    // or all-singleton FE under `keepsingletons` where absorbed FEs plus regressors exhaust
    // effective observations), Stata `ivreghdfe` fails with `r(504)` (`matrix has missing values`).
    if has_absorb {
        let n_f = fr_res.scalar("N").unwrap_or(n_solver as f64);
        let sdof = fr_res.scalar("sdofminus").unwrap_or(0.0);
        let rankxx = fr_res.scalar("rankxx").unwrap_or(0.0);
        if n_f - sdof - rankxx <= 1e-9 {
            return Err(SessionError::runtime(504, "matrix has missing values"));
        }
    }

    let mut extra_matrices: BTreeMap<String, StataMatrix> = BTreeMap::new();
    if has_absorb
        && let Some(dt) = fr_res.matrix("dof_table")
        && dt.cols == 5
    {
        let mut row_stripes: Vec<(String, String)> = Vec::with_capacity(dt.rows);
        for term in &absorb_terms {
            let base = term
                .factor_vars
                .iter()
                .map(|v| format!("1.{v}"))
                .collect::<Vec<_>>()
                .join("#");
            if term.intercept {
                row_stripes.push((String::new(), base.clone()));
            }
            for sv in &term.slope_vars {
                row_stripes.push((String::new(), format!("{base}#c.{sv}")));
            }
        }
        if row_stripes.len() == dt.rows {
            let col_stripes = [
                "Categories",
                "Redundant",
                "Num Coefs",
                "Inexact?",
                "Nested?",
            ]
            .into_iter()
            .map(|c| (String::new(), c.to_string()))
            .collect();
            extra_matrices.insert(
                "dof_table".to_string(),
                StataMatrix::new(
                    dt.rows,
                    dt.cols,
                    row_stripes,
                    col_stripes,
                    dt.data.iter().map(|&v| f64_cell(v)).collect(),
                ),
            );
        }
    }

    // Populate `e(S)` (moment covariance) and `e(W)` (2SLS weight matrix) from `fixreg-core`.
    // Ordering matches Stata `ivreg2` / `ivreghdfe`: `[exexog active..., inexog active..., _cons?]`.
    // Under `has_absorb`, columns absorbed only by FEs (not pre-FE collinear) remain in `e(S)` and
    // `e(W)` with zero rows/columns, matching live `ivreghdfe 1.1.4`.
    let mut z_keep_slots: Vec<(usize, String)> = Vec::new();
    for j in 0..ni_eff {
        let keep = if has_absorb {
            !pre_fe_inst_collin.get(j).copied().unwrap_or(false)
        } else {
            fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) == 0
        };
        if keep {
            let orig_idx = active_inst_indices[eff_inst_pos[j]];
            z_keep_slots.push((j, inst_exp.spec.columns[orig_idx].stripe.1.clone()));
        }
    }
    for (j, &(combined_idx, _)) in eff_exog.iter().enumerate() {
        let keep = if has_absorb {
            !pre_fe_exog_collin.get(j).copied().unwrap_or(false)
        } else {
            fr_res.status.get(j).copied().unwrap_or(0) == 0
        };
        if keep {
            z_keep_slots.push((
                ni_eff + j,
                combined_spec.columns[combined_idx].stripe.1.clone(),
            ));
        }
    }
    if report_constant && cons_kept {
        z_keep_slots.push((ni_eff + nx_eff, "_cons".to_string()));
    }
    let lz_fr = ni_eff + nx_eff + usize::from(report_constant);
    let k_z_keep = z_keep_slots.len();
    let z_keep_stripes = canonicalize_eb_stripes(
        z_keep_slots
            .iter()
            .map(|(_, s)| (String::new(), s.clone()))
            .collect(),
    );
    if k_z_keep > 0 {
        if let Some(s_mat) = fr_res.matrix("S")
            && s_mat.data.len() == lz_fr * lz_fr
        {
            let mut s_cells = Vec::with_capacity(k_z_keep * k_z_keep);
            for &(ri, _) in &z_keep_slots {
                for &(ci, _) in &z_keep_slots {
                    s_cells.push(f64_cell(s_mat.data[ri * lz_fr + ci]));
                }
            }
            extra_matrices.insert(
                "S".to_string(),
                StataMatrix::new(
                    k_z_keep,
                    k_z_keep,
                    z_keep_stripes.clone(),
                    z_keep_stripes.clone(),
                    s_cells,
                ),
            );
        }
        if let Some(w_mat) = fr_res.matrix("W")
            && w_mat.data.len() == lz_fr * lz_fr
        {
            let mut w_cells = Vec::with_capacity(k_z_keep * k_z_keep);
            for &(ri, _) in &z_keep_slots {
                for &(ci, _) in &z_keep_slots {
                    w_cells.push(f64_cell(w_mat.data[ri * lz_fr + ci]));
                }
            }
            extra_matrices.insert(
                "W".to_string(),
                StataMatrix::new(
                    k_z_keep,
                    k_z_keep,
                    z_keep_stripes.clone(),
                    z_keep_stripes.clone(),
                    w_cells,
                ),
            );
        }
    }

    // Apply `psd0` / `psda` eigen-repair for 2-way `cluster(...)` without kernel `bw()` (since
    // `fixreg-core` only applies `Psd` inside `Vce::Kernel`, not `Vce::Cluster`).
    if opt_psd != Psd::None
        && cluster_vars.len() >= 2
        && opt_bw.is_none()
        && opt_dkraay.is_none()
        && !split_single_fw_row
    {
        let mut active_ex_cols: Vec<(usize, &[f64])> = Vec::new();
        let mut active_ex_z_slots: Vec<usize> = Vec::new();
        for (j, (ci, c)) in eff_exog.iter().enumerate() {
            if fr_res.status.get(j).copied().unwrap_or(0) == 0 {
                active_ex_cols.push((*ci, c.as_slice()));
                active_ex_z_slots.push(ni_eff + j);
            }
        }
        let active_en_cols: Vec<(usize, &[f64])> = eff_endog
            .iter()
            .enumerate()
            .filter(|(j, _)| fr_res.status.get(nx_eff + *j).copied().unwrap_or(0) == 0)
            .map(|(_, (ci, c))| (*ci, c.as_slice()))
            .collect();
        let inst_slice_src = inst_for_solver.as_deref().unwrap_or(&eff_inst);
        let mut active_in_cols: Vec<&[f64]> = Vec::new();
        let mut active_in_z_slots: Vec<usize> = Vec::new();
        for (j, c) in inst_slice_src.iter().enumerate() {
            if fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) == 0 {
                active_in_cols.push(c.as_slice());
                active_in_z_slots.push(j);
            }
        }
        let mut rep_z_slots: Vec<usize> = active_in_z_slots;
        rep_z_slots.extend(active_ex_z_slots);
        if !has_absorb && cons_kept {
            rep_z_slots.push(ni_eff + nx_eff);
        }
        let sdof = fr_res.scalar("sdofminus").unwrap_or(0.0);
        if let Some(rep) = apply_cluster_psd_repair(
            &mut fr_session,
            &ctx,
            has_absorb,
            cons_kept,
            effective_small,
            opt_psd,
            tol,
            maxiter,
            &y_solver,
            &active_ex_cols,
            &active_en_cols,
            &active_in_cols,
            cons_combined_idx,
            sdof,
            threads,
        ) {
            let n_cols_tot = combined_spec.n_cols();
            v_full.fill(0.0);
            for (r, &ri) in rep.x_combined_idx.iter().enumerate() {
                for (c, &ci) in rep.x_combined_idx.iter().enumerate() {
                    v_full[ri * n_cols_tot + ci] = rep.v_out[r * rep.k + c];
                }
            }
            let l_rep = rep_z_slots.len();
            if k_z_keep > 0 && rep.omega.len() == l_rep * l_rep {
                let mut s_full = vec![0.0f64; k_z_keep * k_z_keep];
                for (r, &r_slot) in rep_z_slots.iter().enumerate() {
                    if let Some(rk) = z_keep_slots.iter().position(|(s, _)| *s == r_slot) {
                        for (c, &c_slot) in rep_z_slots.iter().enumerate() {
                            if let Some(ck) = z_keep_slots.iter().position(|(s, _)| *s == c_slot) {
                                s_full[rk * k_z_keep + ck] = rep.omega[r * l_rep + c];
                            }
                        }
                    }
                }
                extra_matrices.insert(
                    "S".to_string(),
                    StataMatrix::new(
                        k_z_keep,
                        k_z_keep,
                        z_keep_stripes.clone(),
                        z_keep_stripes.clone(),
                        s_full.into_iter().map(f64_cell).collect(),
                    ),
                );
            }
            scalars.insert(
                "rankS".to_string(),
                StataScalar::from_f64(rep.rank_s as f64),
            );
            scalars.insert(
                "rankV".to_string(),
                StataScalar::from_f64(rep.rank_v as f64),
            );
            if let Some(j_val) = rep.j {
                scalars.insert("j".to_string(), StataScalar::from_f64(j_val));
                if let Some(jp_val) = rep.jp {
                    scalars.insert("jp".to_string(), StataScalar::from_f64(jp_val));
                } else {
                    scalars.remove("jp");
                }
            } else {
                scalars.insert("j".to_string(), StataScalar::Missing(StataMissing::Dot));
                scalars.remove("jp");
            }
            if let Some(f_val) = rep.f {
                scalars.insert("F".to_string(), StataScalar::from_f64(f_val));
                if let Some(fp_val) = rep.fp {
                    scalars.insert("Fp".to_string(), StataScalar::from_f64(fp_val));
                }
            } else {
                scalars.insert("F".to_string(), StataScalar::Missing(StataMissing::Dot));
                scalars.insert("Fp".to_string(), StataScalar::Missing(StataMissing::Dot));
            }
        }
    }

    // When the cluster score covariance matrix in KP rk Wald F / rk LM (`Shat` for `k1 == 1`,
    // `vlab` for `k1 >= 2`) is rank-deficient (`G <= L1 * K1`, multi-way CGM non-PSD, or small
    // post-FE residual DOF), `fixreg-core` uses unnormalized column-order `invsym` whereas Stata
    // `ranktest` scales partialled `Z` to unit variance and uses complete-diagonal-pivoting
    // `invsym`. Recompute `rkf`/`widstat` and `idstat`/`idp` when `rank < dim`, BEFORE `ivreghdfe`
    // pre-FE DOF rescaling so the rescaling applies to the exact unscaled `rkf`.
    if !cluster_vars.is_empty()
        && opt_bw.is_none()
        && opt_dkraay.is_none()
        && !split_single_fw_row
        && n_joint_endog_dropped == 0
        && matches!(scalars.get("rkf"), Some(StataScalar::Float(_)))
    {
        let active_ex_cols: Vec<&[f64]> = eff_exog
            .iter()
            .enumerate()
            .filter(|(j, _)| fr_res.status.get(*j).copied().unwrap_or(0) == 0)
            .map(|(_, (_, c))| c.as_slice())
            .collect();
        let active_en_cols: Vec<&[f64]> = eff_endog
            .iter()
            .enumerate()
            .filter(|(j, _)| fr_res.status.get(nx_eff + *j).copied().unwrap_or(0) == 0)
            .map(|(_, (_, c))| c.as_slice())
            .collect();
        let inst_slice_src = inst_for_solver.as_deref().unwrap_or(&eff_inst);
        let active_in_cols: Vec<&[f64]> = inst_slice_src
            .iter()
            .enumerate()
            .filter(|(j, _)| {
                fr_res
                    .status
                    .get(nx_eff + ne_eff + *j)
                    .copied()
                    .unwrap_or(0)
                    == 0
            })
            .map(|(_, c)| c.as_slice())
            .collect();
        let k1 = active_en_cols.len();
        let l1 = active_in_cols.len();
        let k2 = active_ex_cols.len() + usize::from(!has_absorb && cons_kept);
        let g_min = fr_session.clusters().iter().map(|c| c.g).min().unwrap_or(0);
        let df_a_phys =
            fr_res.scalar("df_a").unwrap_or(0.0) + fr_res.scalar("df_a_nested").unwrap_or(0.0);
        let needs_check = !has_absorb
            || fr_session.clusters().len() >= 2
            || g_min <= l1 * k1 + 2
            || (n_solver as f64) - df_a_phys - (k2 + l1) as f64 <= (l1 * k1 + 2) as f64;
        if k1 >= 1 && l1 >= k1 && g_min >= 2 && needs_check {
            let sdof = fr_res.scalar("sdofminus").unwrap_or(0.0);
            let (rkf_fixed, id_fixed) = compute_cluster_kp_invsym(
                &mut fr_session,
                &ctx,
                has_absorb,
                cons_kept,
                tol,
                maxiter,
                &active_ex_cols,
                &active_en_cols,
                &active_in_cols,
                sdof,
                false,
                false,
                threads,
            );
            if let Some(rkf_val) = rkf_fixed
                && rkf_val.is_finite()
            {
                scalars.insert("rkf".to_string(), StataScalar::from_f64(rkf_val));
                scalars.insert("widstat".to_string(), StataScalar::from_f64(rkf_val));
            }
            if let Some(id_val) = id_fixed
                && id_val.is_finite()
            {
                scalars.insert("idstat".to_string(), StataScalar::from_f64(id_val));
                let df_id = (l1 - k1 + 1) as f64;
                if df_id > 0.0
                    && let Ok(chi2) = ChiSquared::new(df_id)
                {
                    scalars.insert("idp".to_string(), StataScalar::from_f64(chi2.sf(id_val)));
                }
            }
        }
    }
    if has_absorb {
        let post_fe_in = fr_res.scalar("inexog_ct").unwrap_or(0.0);
        let post_fe_ex = fr_res.scalar("exexog_ct").unwrap_or(0.0);
        let df_a = fr_res.scalar("df_a").unwrap_or(0.0);
        let df_a_eff = df_a.max(1.0);
        let n_f = fr_res.scalar("N").unwrap_or(n_solver as f64);
        let pre_in = pre_fe_in_ct as f64;
        let pre_ex = pre_fe_ex_ct as f64;
        let fe_dropped_any = pre_in != post_fe_in || pre_ex != post_fe_ex;
        if fe_dropped_any && post_fe_ex > 0.0 && pre_ex > 0.0 {
            let old_num = n_f - df_a_eff - post_fe_in - post_fe_ex;
            let new_num = n_f - df_a_eff - pre_in - pre_ex;
            if old_num > 0.0 {
                let scale = (new_num / pre_ex) / (old_num / post_fe_ex);
                for key in ["cdf", "widstat", "rkf"] {
                    if let Some(StataScalar::Float(v)) = scalars.get_mut(key) {
                        *v *= scale;
                    }
                }
            }
            if pre_ex != post_fe_ex
                && let Some(&StataScalar::Float(idstat)) = scalars.get("idstat")
                && let Some(&StataScalar::Float(endog_ct)) = scalars.get("endog_ct")
            {
                let df_id = pre_ex - endog_ct + 1.0;
                if df_id > 0.0 {
                    if scalars.contains_key("iddf") {
                        scalars.insert("iddf".to_string(), StataScalar::from_f64(df_id));
                    }
                    if idstat.is_finite()
                        && let Ok(chi2) = ChiSquared::new(df_id)
                    {
                        scalars.insert("idp".to_string(), StataScalar::from_f64(chi2.sf(idstat)));
                    }
                }
            }
        }
        if fe_dropped_any
            && (opt_robust || !cluster_vars.is_empty() || opt_bw.is_some() || opt_dkraay.is_some())
        {
            scalars.insert("j".to_string(), StataScalar::Missing(StataMissing::Dot));
            scalars.remove("jp");
        }
        // When physical rows minus actual non-redundant absorbed FEs (`df_a + df_a_nested`) is
        // exhausted by `rankzz` (exact first-stage fit on the physical observations, e.g.
        // `in 1/6 [aw=wa], absorb(fe)`), Stata leaves weak-ID and under-ID statistics missing.
        // Using `df_a + df_a_nested` rather than `df_a_initial` avoids counting redundant FEs
        // in multi-way `absorb(...)` toward rank exhaustion.
        let df_a_nested = fr_res.scalar("df_a_nested").unwrap_or(0.0);
        let df_a_phys = df_a + df_a_nested;
        let max_phys_rank = (n_solver as f64 - df_a_phys).max(0.0);
        if let Some(&StataScalar::Float(rankzz)) = scalars.get("rankzz")
            && rankzz >= max_phys_rank - 0.5
        {
            for key in ["cd", "cdf", "widstat", "rkf", "idstat", "idp"] {
                if scalars.contains_key(key) {
                    scalars.insert(key.to_string(), StataScalar::Missing(StataMissing::Dot));
                }
            }
        }
        scalars.insert("inexog_ct".to_string(), StataScalar::from_f64(pre_in));
        scalars.insert("exexog_ct".to_string(), StataScalar::from_f64(pre_ex));
        scalars.insert(
            "drop_singletons".to_string(),
            StataScalar::from_f64(if opt_keepsingletons { 0.0 } else { 1.0 }),
        );
        if opt_keepsingletons {
            scalars.insert("num_singletons".to_string(), StataScalar::from_f64(0.0));
        }
        let n_hdfe = absorb_terms.len() as f64;
        let n_hdfe_ext: usize = absorb_terms
            .iter()
            .map(|t| usize::from(t.intercept) + t.slope_vars.len())
            .sum();
        scalars.insert("N_hdfe".to_string(), StataScalar::from_f64(n_hdfe));
        scalars.insert(
            "N_hdfe_extended".to_string(),
            StataScalar::from_f64(n_hdfe_ext as f64),
        );
    }
    // Reconcile identification scalars when joint endog/exog/inst reclassification left a kept
    // endogenous regressor collinear with `[eff_exog]` (`n_joint_endog_dropped > 0`) or with
    // `[eff_exog, eff_inst]` (`joint_endog_collin_indices` non-empty, `ccev[0] == 1.0`).
    let non_iid_vce =
        opt_robust || !cluster_vars.is_empty() || opt_bw.is_some() || opt_dkraay.is_some();
    let mut fallback_ccev: Option<Vec<f64>> = None;
    if n_joint_endog_dropped > 0 || n_fe_endog_absorbed > 0 {
        // Recompute 2SLS `(b, V)` in Stata's `[endog..., exog..., _cons?]` column order with
        // `stata_invsym` so the collinear nullspace column zeroed matches Stata (`2.g#2.h` rather
        // than `2.g#0b.k`, which `fixreg-core` dropped because it orders `[exog, endog]`).
        if n_joint_endog_dropped > 0
            && !has_absorb
            && opt_bw.is_none()
            && opt_dkraay.is_none()
            && !split_single_fw_row
        {
            let ex_active: Vec<(usize, &[f64])> = eff_exog
                .iter()
                .enumerate()
                .filter(|(j, _)| fr_res.status.get(*j).copied().unwrap_or(0) == 0)
                .map(|(_, (ci, c))| (*ci, c.as_slice()))
                .collect();
            let en_all: Vec<(usize, &[f64])> = eff_endog
                .iter()
                .map(|(ci, c)| (*ci, c.as_slice()))
                .collect();
            let inst_slice_src = inst_for_solver.as_deref().unwrap_or(&eff_inst);
            let in_active: Vec<&[f64]> = inst_slice_src
                .iter()
                .enumerate()
                .filter(|(j, _)| {
                    fr_res
                        .status
                        .get(nx_eff + ne_eff + *j)
                        .copied()
                        .unwrap_or(0)
                        == 0
                })
                .map(|(_, c)| c.as_slice())
                .collect();
            let sdof = fr_res.scalar("sdofminus").unwrap_or(0.0);
            if let Some((idx_map, beta_new, v_new)) = recompute_joint_endog_2sls(
                &mut fr_session,
                cons_kept,
                effective_small,
                opt_robust,
                &y_solver,
                &ex_active,
                &en_all,
                &in_active,
                cons_combined_idx,
                sdof,
                threads,
            ) {
                let n_cols_tot = combined_spec.n_cols();
                let k_sub = idx_map.len();
                b_full.fill(0.0);
                v_full.fill(0.0);
                for (r, &ri) in idx_map.iter().enumerate() {
                    b_full[ri] = beta_new[r];
                    for (c, &ci) in idx_map.iter().enumerate() {
                        v_full[ri * n_cols_tot + ci] = v_new[r * k_sub + c];
                    }
                }
            }
        }
        let cur_endog = match scalars.get("endog_ct") {
            Some(&StataScalar::Float(v)) => v,
            _ => 0.0,
        };
        let new_endog = cur_endog + (n_joint_endog_dropped + n_fe_endog_absorbed) as f64;
        scalars.insert("endog_ct".to_string(), StataScalar::from_f64(new_endog));
        let ex_ct = match scalars.get("exexog_ct") {
            Some(&StataScalar::Float(v)) => v,
            _ => ni_eff as f64,
        };
        let df_id = ex_ct - new_endog + 1.0;
        if df_id > 0.0 {
            scalars.insert("iddf".to_string(), StataScalar::from_f64(df_id));
        }
        if n_joint_endog_dropped > 0 {
            scalars.insert(
                "condxx".to_string(),
                StataScalar::Missing(StataMissing::Dot),
            );
        }
        scalars.insert("cd".to_string(), StataScalar::from_f64(0.0));
        scalars.insert("cdf".to_string(), StataScalar::from_f64(0.0));
        scalars.insert("widstat".to_string(), StataScalar::from_f64(0.0));
        scalars.insert("idstat".to_string(), StataScalar::from_f64(0.0));
        scalars.insert("idp".to_string(), StataScalar::from_f64(1.0));
        if scalars.contains_key("rkf") || non_iid_vce {
            scalars.insert("rkf".to_string(), StataScalar::from_f64(0.0));
        }
    } else if !joint_endog_collin_indices.is_empty()
        && !has_absorb
        && !matches!(scalars.get("widstat"), Some(StataScalar::Float(_)))
        && eff_endog.len() >= 2
        && opt_bw.is_none()
        && opt_dkraay.is_none()
    {
        // When `ccev[0] == 1.0` caused `fixreg-core` to return NaN even though
        // `ccev[k1 - 1] < 1.0` (e.g. `ivreg2 y (d 2.g#k = r q z1 2.g)` or `1.g#i.h`):
        // compute `cdf` from the exact smallest canonical correlation, and for `robust`/`cluster`
        // compute KP `rkf` and `idstat` directly via the rank-(k1-1) SVD path.
        let mut ex_cols: Vec<Vec<f64>> = eff_exog.iter().map(|(_, c)| c.clone()).collect();
        if report_constant && cons_kept {
            ex_cols.push(vec![1.0; n_solver]);
        }
        let en_cols: Vec<&[f64]> = eff_endog.iter().map(|(_, c)| c.as_slice()).collect();
        let in_cols: Vec<&[f64]> = eff_inst.iter().map(Vec::as_slice).collect();
        if let Some(corrs) = iid_canonical_corrs(
            &en_cols,
            &ex_cols,
            &in_cols,
            &sqrt_w_solver,
            threads,
            &cancel,
        )? && let Some(&cc_min) = corrs.last()
            && cc_min < 1.0 - 1e-12
        {
            let n_f = match scalars.get("N") {
                Some(&StataScalar::Float(v)) => v,
                _ => n_obs_eff as f64,
            };
            let l_tot = match scalars.get("rankzz") {
                Some(&StataScalar::Float(v)) => v,
                _ => (ex_cols.len() + eff_inst.len()) as f64,
            };
            let l1 = match scalars.get("exexog_ct") {
                Some(&StataScalar::Float(v)) if v > 0.0 => v,
                _ => eff_inst.len() as f64,
            };
            let k1 = eff_endog.len() as f64;
            let cd = cc_min / (1.0 - cc_min);
            let cdf = cd * (n_f - l_tot) / l1;
            let df_id = l1 - k1 + 1.0;
            if !non_iid_vce {
                let idstat = n_f * cc_min;
                scalars.insert("cd".to_string(), StataScalar::from_f64(cd));
                scalars.insert("cdf".to_string(), StataScalar::from_f64(cdf));
                scalars.insert("widstat".to_string(), StataScalar::from_f64(cdf));
                scalars.insert("idstat".to_string(), StataScalar::from_f64(idstat));
                if df_id > 0.0 {
                    scalars.insert("iddf".to_string(), StataScalar::from_f64(df_id));
                    if let Ok(chi2) = ChiSquared::new(df_id) {
                        scalars.insert("idp".to_string(), StataScalar::from_f64(chi2.sf(idstat)));
                    }
                }
                fallback_ccev = Some(corrs);
            } else {
                let active_ex: Vec<&[f64]> = eff_exog
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| fr_res.status.get(*j).copied().unwrap_or(0) == 0)
                    .map(|(_, (_, c))| c.as_slice())
                    .collect();
                let active_en: Vec<&[f64]> = eff_endog
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| fr_res.status.get(nx_eff + *j).copied().unwrap_or(0) == 0)
                    .map(|(_, (_, c))| c.as_slice())
                    .collect();
                let inst_slice_src = inst_for_solver.as_deref().unwrap_or(&eff_inst);
                let active_in: Vec<&[f64]> = inst_slice_src
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| {
                        fr_res
                            .status
                            .get(nx_eff + ne_eff + *j)
                            .copied()
                            .unwrap_or(0)
                            == 0
                    })
                    .map(|(_, c)| c.as_slice())
                    .collect();
                let sdof = fr_res.scalar("sdofminus").unwrap_or(0.0);
                let use_robust = cluster_vars.is_empty();
                let (rkf_opt, id_opt) = compute_cluster_kp_invsym(
                    &mut fr_session,
                    &ctx,
                    false,
                    cons_kept,
                    tol,
                    maxiter,
                    &active_ex,
                    &active_en,
                    &active_in,
                    sdof,
                    use_robust,
                    true,
                    threads,
                );
                if let (Some(rkf_v), Some(id_v)) = (rkf_opt, id_opt)
                    && rkf_v.is_finite()
                    && id_v.is_finite()
                {
                    scalars.insert("cd".to_string(), StataScalar::from_f64(cd));
                    scalars.insert("cdf".to_string(), StataScalar::from_f64(cdf));
                    scalars.insert("rkf".to_string(), StataScalar::from_f64(rkf_v));
                    scalars.insert("widstat".to_string(), StataScalar::from_f64(rkf_v));
                    scalars.insert("idstat".to_string(), StataScalar::from_f64(id_v));
                    if df_id > 0.0 {
                        scalars.insert("iddf".to_string(), StataScalar::from_f64(df_id));
                        if let Ok(chi2) = ChiSquared::new(df_id) {
                            scalars.insert("idp".to_string(), StataScalar::from_f64(chi2.sf(id_v)));
                        }
                    }
                    fallback_ccev = Some(corrs);
                }
            }
        }
    }
    // Exact second-stage fit (`rss ≈ 0`, e.g. `in 1/2 [fw=5], absorb(fe)`): Stata reports `F = .`.
    if let Some(&StataScalar::Float(rss)) = scalars.get("rss") {
        let tss = match scalars.get("yyc").or_else(|| scalars.get("yy")) {
            Some(&StataScalar::Float(v)) if v.is_finite() && v > 0.0 => v,
            _ => 1.0,
        };
        if rss <= 1e-24 * tss {
            if scalars.contains_key("F") {
                scalars.insert("F".to_string(), StataScalar::Missing(StataMissing::Dot));
            }
            if scalars.contains_key("Fp") {
                scalars.insert("Fp".to_string(), StataScalar::Missing(StataMissing::Dot));
            }
        }
    }
    // When the active non-constant model VCE `V` is rank-deficient (e.g. `cluster(g)` with
    // `G <= df_m`), `fixreg-core` uses SVD pseudoinverse whereas Stata `ivreg2`/`ivreghdfe`
    // computes `e(F)` via symmetric Gauss-Jordan `invsym(V)` (complete diagonal pivoting,
    // left-to-right tie-break) divided by `e(df_m)`.
    if matches!(scalars.get("F"), Some(StataScalar::Float(_)))
        && opt_bw.is_none()
        && opt_dkraay.is_none()
    {
        let n_cols_tot = combined_spec.n_cols();
        let active_model_idx: Vec<usize> = (0..n_cols_tot)
            .filter(|&i| {
                Some(i) != cons_combined_idx
                    && !combined_spec.columns[i].is_omitted
                    && v_full[i * n_cols_tot + i] != 0.0
            })
            .collect();
        let p_act = active_model_idx.len();
        if p_act >= 1 {
            let mut v_sub = vec![0.0f64; p_act * p_act];
            let mut b_sub = Vec::with_capacity(p_act);
            for (r, &ri) in active_model_idx.iter().enumerate() {
                b_sub.push(b_full[ri]);
                for (c, &ci) in active_model_idx.iter().enumerate() {
                    v_sub[r * p_act + c] = v_full[ri * n_cols_tot + ci];
                }
            }
            let (v_inv, v_rank) = stata_invsym(&v_sub, p_act);
            if v_rank == 0 {
                scalars.insert("F".to_string(), StataScalar::Missing(StataMissing::Dot));
                scalars.insert("Fp".to_string(), StataScalar::Missing(StataMissing::Dot));
            } else if v_rank < p_act {
                let mut wald = 0.0f64;
                for r in 0..p_act {
                    for c in 0..p_act {
                        wald += b_sub[r] * v_inv[r * p_act + c] * b_sub[c];
                    }
                }
                let df_m = match scalars.get("df_m") {
                    Some(&StataScalar::Float(v)) if v > 0.0 => v,
                    _ => p_act as f64,
                };
                let mut f_val = wald / df_m;
                if !effective_small {
                    let n_f = match scalars.get("N") {
                        Some(&StataScalar::Float(v)) => v,
                        _ => n_solver as f64,
                    };
                    let k_tot = p_act as f64
                        + if cons_kept { 1.0 } else { 0.0 }
                        + if has_absorb {
                            fr_res.scalar("df_a").unwrap_or(0.0)
                        } else {
                            0.0
                        };
                    if let Some(&StataScalar::Float(g_cl)) = scalars.get("N_clust")
                        && g_cl > 1.0
                        && n_f > 1.0
                    {
                        f_val *= ((n_f - k_tot) / (n_f - 1.0)) * ((g_cl - 1.0) / g_cl);
                    } else if n_f > 0.0 {
                        f_val *= (n_f - k_tot) / n_f;
                    }
                }
                if f_val.is_finite() {
                    scalars.insert("F".to_string(), StataScalar::from_f64(f_val));
                    if let Some(&StataScalar::Float(fdf2)) = scalars.get("Fdf2") {
                        scalars.insert(
                            "Fp".to_string(),
                            StataScalar::from_f64(civ_ftail(df_m, fdf2, f_val)),
                        );
                    }
                }
            }
        }
    }
    // Reconcile `e(rankV)` (and tiny-scale `e(rankS)` / `e(j)` / `e(jp)`) under Stata's exact
    // `invsym` `1e-19` absolute pivot floor for non-IID VCEs.
    if (opt_robust || !cluster_vars.is_empty())
        && opt_bw.is_none()
        && opt_dkraay.is_none()
        && !(opt_psd != Psd::None && cluster_vars.len() >= 2)
        && !split_single_fw_row
    {
        let n_cols_tot = combined_spec.n_cols();
        let active_all_idx: Vec<usize> = (0..n_cols_tot)
            .filter(|&i| !combined_spec.columns[i].is_omitted && v_full[i * n_cols_tot + i] != 0.0)
            .collect();
        let p_all = active_all_idx.len();
        if p_all >= 1 {
            let mut v_all = vec![0.0f64; p_all * p_all];
            // Stata computes `e(rankV)` on asymptotic `V_unadj` (before `small` rescaling).
            let unsmall = if effective_small {
                let n_f = match scalars.get("N") {
                    Some(&StataScalar::Float(v)) => v,
                    _ => n_solver as f64,
                };
                let k_tot = p_all as f64
                    + if has_absorb {
                        fr_res.scalar("df_a").unwrap_or(0.0)
                    } else {
                        0.0
                    };
                if let Some(&StataScalar::Float(g_cl)) = scalars.get("N_clust")
                    && g_cl > 1.0
                    && n_f > 1.0
                {
                    ((n_f - k_tot) / (n_f - 1.0)) * ((g_cl - 1.0) / g_cl)
                } else if n_f > 0.0 {
                    (n_f - k_tot) / n_f
                } else {
                    1.0
                }
            } else {
                1.0
            };
            for (r, &ri) in active_all_idx.iter().enumerate() {
                for (c, &ci) in active_all_idx.iter().enumerate() {
                    v_all[r * p_all + c] = v_full[ri * n_cols_tot + ci] * unsmall;
                }
            }
            let (_, rv) = stata_invsym(&v_all, p_all);
            if scalars.contains_key("rankV") {
                scalars.insert("rankV".to_string(), StataScalar::from_f64(rv as f64));
            }
            // Reconcile `e(rankS)` (and `e(j)`/`e(jp)` when `rankS < L`) by applying Stata's
            // exact `invsym` (`1e-19` absolute pivot floor and positive-definite diagonal
            // pivoting) to `omega = S_raw / N`.
            {
                let active_ex_cols: Vec<(usize, &[f64])> = eff_exog
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| fr_res.status.get(*j).copied().unwrap_or(0) == 0)
                    .map(|(_, (ci, c))| (*ci, c.as_slice()))
                    .collect();
                let active_en_cols: Vec<(usize, &[f64])> = eff_endog
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| fr_res.status.get(nx_eff + *j).copied().unwrap_or(0) == 0)
                    .map(|(_, (ci, c))| (*ci, c.as_slice()))
                    .collect();
                let inst_slice_src = inst_for_solver.as_deref().unwrap_or(&eff_inst);
                let active_in_cols: Vec<&[f64]> = inst_slice_src
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| {
                        fr_res
                            .status
                            .get(nx_eff + ne_eff + *j)
                            .copied()
                            .unwrap_or(0)
                            == 0
                    })
                    .map(|(_, c)| c.as_slice())
                    .collect();
                if let Some((rs, l_dim)) = compute_non_iid_rank_s(
                    &mut fr_session,
                    &ctx,
                    has_absorb,
                    cons_kept,
                    tol,
                    maxiter,
                    &y_solver,
                    &active_ex_cols,
                    &active_en_cols,
                    &active_in_cols,
                    threads,
                ) {
                    if scalars.contains_key("rankS") {
                        scalars.insert("rankS".to_string(), StataScalar::from_f64(rs as f64));
                    }
                    if rs < l_dim {
                        scalars.insert("j".to_string(), StataScalar::Missing(StataMissing::Dot));
                        scalars.remove("jp");
                    }
                }
            }
        }
    }

    // Populate `e()` macros matching Stata `ivreg2` / `ivreghdfe`.
    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), cmd_name.to_string());
    macros.insert("cmdline".to_string(), format!("{cmd_name} {}", rest.trim()));
    macros.insert("ivreg2cmd".to_string(), cmd_name.to_string());
    macros.insert("depvar".to_string(), depvar.clone());
    macros.insert("model".to_string(), "iv".to_string());
    macros.insert("title".to_string(), "IV (2SLS) estimation".to_string());
    macros.insert("properties".to_string(), "b V".to_string());
    if has_absorb {
        macros.insert("predict".to_string(), "reghdfe_p".to_string());
        let absvars_macro = absorb_terms
            .iter()
            .map(|t| t.raw_expr.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        macros.insert("absvars".to_string(), absvars_macro);
        let mut ext_absvars: Vec<String> = Vec::new();
        for term in &absorb_terms {
            let base = term.factor_vars.join("#");
            if term.intercept {
                ext_absvars.push(base.clone());
            }
            for sv in &term.slope_vars {
                ext_absvars.push(format!("{base}#c.{sv}"));
            }
        }
        macros.insert("extended_absvars".to_string(), ext_absvars.join(" "));
        if let Some(rv) = &resid_var {
            macros.insert("resid".to_string(), rv.clone());
        }
    } else if cmd == IvCommand::Ivreghdfe {
        macros.insert("predict".to_string(), "reghdfe".to_string());
    } else {
        macros.insert("predict".to_string(), "ivreg2_p".to_string());
    }
    if effective_small {
        macros.insert("small".to_string(), "small".to_string());
    }

    // Instrument / regressor list macros (black-box `ivreg2` / `ivreghdfe`, StataNow/SE 19.5), each
    // set only when non-empty:
    // - `instd` / `inexog` / `exexog` are the lists as typed (duplicates kept) and `insts` is
    //   `exexog inexog`;
    // - the `0` lists are the model after duplicate removal, with an endogenous regressor
    //   reclassified as exogenous (`e(ecollin)`) leading `inexog0` and every collinear name
    //   prefixed `o.`; the `1` lists leave the `o.` names out; `insts0` / `insts1` are
    //   `exexog# inexog#`;
    // - `e(collin)` lists the collinear names (endogenous, exogenous, then excluded
    //   instruments) and `e(dups)` the duplicates removed before the fit.
    let insts_typed: Vec<String> = exexog_typed.iter().chain(&inexog_typed).cloned().collect();

    // Final model columns: `[endog kept..., endog reclassified..., exog..., _cons?]`.
    let n_reclassified = reclassified_endog_indices.len();
    // A column dropped for collinearity, by its name before the drop (`8o.id#co.w` was
    // `8.id#c.w`); base, empty and structurally omitted columns are not collinear.
    let mut names_before_drop: HashMap<String, String> = HashMap::new();
    for col in endog_exp.spec.columns.iter().chain(&exog_exp.spec.columns) {
        if !col.is_omitted {
            let mut dropped = col.clone();
            dropped.mark_omitted();
            names_before_drop.insert(dropped.stripe.1, col.stripe.1.clone());
        }
    }
    let mut collin: Vec<String> = Vec::new();
    // `(name in the 0 list, left out of the 1 list)` per model column: the `1` lists leave out
    // every omitted column (collinear, base `1b.id`, empty `1o.d`, `1b.id#co.w`), while a
    // cell-means `1b.id#c.w` stays.
    let mut model_list = |range: std::ops::Range<usize>| -> Vec<(String, bool)> {
        range
            .filter(|&i| Some(i) != cons_combined_idx)
            .map(|i| {
                let col = &combined_spec.columns[i];
                if col.is_omitted
                    && let Some(before) = names_before_drop.get(&col.stripe.1)
                {
                    collin.push(before.clone());
                }
                (col.stripe.1.clone(), col.is_omitted)
            })
            .collect()
    };
    let instd0 = model_list(0..endog_full_len - n_reclassified);
    let mut ecollin: Vec<String> = Vec::new();
    let mut inexog0: Vec<(String, bool)> = Vec::new();
    for (name, omitted) in model_list(endog_full_len - n_reclassified..endog_full_len) {
        if !omitted {
            ecollin.push(name.clone());
        }
        inexog0.push((name, omitted));
    }
    inexog0.extend(model_list(endog_full_len..combined_spec.n_cols()));
    for &idx in &joint_endog_collin_indices {
        let name = combined_spec.columns[idx].stripe.1.clone();
        if !collin.contains(&name) {
            collin.push(name);
        }
    }
    let mut exexog0: Vec<(String, bool)> = Vec::new();
    let mut active_pos = 0usize;
    for col in &inst_exp.spec.columns {
        if col.is_omitted {
            exexog0.push((col.stripe.1.clone(), true));
            continue;
        }
        let dropped = inst_redundant.get(active_pos).copied().unwrap_or(false);
        active_pos += 1;
        if dropped {
            collin.push(col.stripe.1.clone());
            let mut omitted = col.clone();
            omitted.mark_omitted();
            exexog0.push((omitted.stripe.1, true));
        } else {
            exexog0.push((col.stripe.1.clone(), false));
        }
    }
    let list0 =
        |l: &[(String, bool)]| -> Vec<String> { l.iter().map(|(n, _)| n.clone()).collect() };
    let list1 = |l: &[(String, bool)]| -> Vec<String> {
        l.iter()
            .filter(|(_, d)| !d)
            .map(|(n, _)| n.clone())
            .collect()
    };
    let insts0: Vec<String> = list0(&exexog0).into_iter().chain(list0(&inexog0)).collect();
    let insts1: Vec<String> = list1(&exexog0).into_iter().chain(list1(&inexog0)).collect();
    let list_macros: [(&str, Vec<String>); 15] = [
        ("instd", instd_typed),
        ("inexog", inexog_typed),
        ("exexog", exexog_typed),
        ("insts", insts_typed),
        ("instd0", list0(&instd0)),
        ("inexog0", list0(&inexog0)),
        ("exexog0", list0(&exexog0)),
        ("insts0", insts0),
        ("instd1", list1(&instd0)),
        ("inexog1", list1(&inexog0)),
        ("exexog1", list1(&exexog0)),
        ("insts1", insts1),
        ("collin", collin),
        ("ecollin", ecollin),
        ("dups", dups_list),
    ];
    for (name, list) in list_macros {
        if !list.is_empty() {
            macros.insert(name.to_string(), list.join(" "));
        }
    }
    macros.insert("depvar0".to_string(), depvar.clone());
    macros.insert("depvar1".to_string(), depvar.clone());

    // VCE / kernel / cluster / time-series macros.
    if let Some((tvar, pvar, _)) = &ts_info {
        macros.insert("tvar".to_string(), tvar.clone());
        if let Some(pv) = pvar {
            macros.insert("ivar".to_string(), pv.clone());
        }
    }
    if let Some(dk_bw) = opt_dkraay {
        let kern = opt_kernel.unwrap_or(Kernel::Bartlett);
        let (tvar, _, _) = ts_info.as_ref().expect("validated");
        macros.insert("kernel".to_string(), kern.name().to_string());
        macros.insert("vcetype".to_string(), "Robust".to_string());
        macros.insert("clustvar".to_string(), tvar.clone());
        macros.insert(
            "vce".to_string(),
            format!(
                "cluster ac {} bw={}",
                kern.name().to_ascii_lowercase(),
                format_bw(dk_bw)
            ),
        );
    } else if opt_bw.is_some() {
        let kern = opt_kernel.unwrap_or(Kernel::Bartlett);
        let bw_resolved = fr_res.scalar("bw").unwrap_or(1.0);
        macros.insert("kernel".to_string(), kern.name().to_string());
        let is_robust = opt_robust || !cluster_vars.is_empty();
        if is_robust {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        if !cluster_vars.is_empty() {
            macros.insert("clustvar".to_string(), cluster_vars.join(" "));
            if cluster_vars.len() == 2 {
                macros.insert("clustvar1".to_string(), cluster_vars[0].clone());
                macros.insert("clustvar2".to_string(), cluster_vars[1].clone());
            }
            macros.insert(
                "vce".to_string(),
                format!(
                    "cluster ac {} bw={}",
                    kern.name().to_ascii_lowercase(),
                    format_bw(bw_resolved)
                ),
            );
        } else if is_robust {
            macros.insert(
                "vce".to_string(),
                format!(
                    "robust hac {} bw={}",
                    kern.name().to_ascii_lowercase(),
                    format_bw(bw_resolved)
                ),
            );
        } else {
            macros.insert(
                "vce".to_string(),
                format!(
                    "ac {} bw={}",
                    kern.name().to_ascii_lowercase(),
                    format_bw(bw_resolved)
                ),
            );
        }
    } else if !cluster_vars.is_empty() {
        macros.insert("vcetype".to_string(), "Robust".to_string());
        macros.insert("clustvar".to_string(), cluster_vars.join(" "));
        if cluster_vars.len() == 2 {
            macros.insert("clustvar1".to_string(), cluster_vars[0].clone());
            macros.insert("clustvar2".to_string(), cluster_vars[1].clone());
            macros.insert("vce".to_string(), "robust two-way cluster".to_string());
        } else {
            macros.insert("vce".to_string(), "robust cluster".to_string());
        }
    } else if opt_robust {
        macros.insert("vce".to_string(), "robust".to_string());
        macros.insert("vcetype".to_string(), "Robust".to_string());
    }
    let psd_suffix = match opt_psd {
        Psd::Zero => Some("psd0"),
        Psd::Abs => Some("psda"),
        Psd::None => None,
    };
    if let Some(sfx) = psd_suffix {
        if let Some(cur) = macros.get_mut("vce") {
            cur.push(' ');
            cur.push_str(sfx);
        } else {
            macros.insert("vce".to_string(), sfx.to_string());
        }
    }

    if let Some(w) = &weight {
        macros.insert("wtype".to_string(), w.kind.stata_name().to_string());
        macros.insert("wexp".to_string(), format!("={}", w.expr.trim()));
    }

    // `ivreg2` / `ivreghdfe` first-stage results (`first` / `ffirst` / `savefirst`), C statistics
    // (`endog()` / `orthog()`) and `partial()` (black-box Stata 19.5 `ivreg2` 4.1 / `ivreghdfe` 1.1.4).
    let mut first_slots: Vec<(String, ReturnStore)> = Vec::new();
    let mut save_first_has_esample = true;
    let mut dropped_first: Vec<String> = Vec::new();
    let mut applied_partial_macros: Vec<String> = Vec::new();
    let mut gmm_partial_data: Option<GmmPartialData> = None;
    let eff_exog_names: Vec<String> = eff_exog
        .iter()
        .map(|&(ci, _)| combined_spec.columns[ci].stripe.1.clone())
        .collect();
    let wants_first = opt_first || opt_ffirst || opt_sfirst || save_first;
    let wants_extras = !partial_raw.is_empty() || !endog_test.is_empty() || !orthog_test.is_empty();
    if wants_first || wants_extras {
        let endog_names_eff: Vec<String> = eff_endog
            .iter()
            .map(|(i, _)| combined_spec.columns[*i].stripe.1.clone())
            .collect();
        let exog_names_eff: Vec<String> = eff_exog
            .iter()
            .map(|(i, _)| combined_spec.columns[*i].stripe.1.clone())
            .collect();
        let inst_names_eff: Vec<String> = eff_inst_pos.iter().map(|&pos| inst_name(pos)).collect();
        let has_cons = report_constant && cons_kept;

        // Name validation: a variable that does not exist is `r(111)`, one in the wrong role
        // `r(198)` (black-box `endog(x1)`, `orthog(xe1)`, `partial(z1)`).
        let check_role = |session: &StataSession,
                          token: &str,
                          allowed: &[&String],
                          what: &str|
         -> Result<(), SessionError> {
            if allowed.iter().any(|n| n.as_str() == token) {
                return Ok(());
            }
            let token_exists = if token.contains('.') || token.contains('#') {
                fv_preparse_list(session.dataset(), token).is_ok_and(|pre| {
                    pre.referenced_vars
                        .iter()
                        .all(|v| iv_var_exists_or_ts(session.dataset(), v))
                })
            } else {
                session.dataset().variable_index(token).is_some()
            };
            if !token_exists {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {token} not found"),
                ));
            }
            Err(SessionError::syntax(format!(
                "{token} listed in {what}() is not {}",
                match what {
                    "endog" => "an endogenous regressor",
                    "orthog" => "an instrument",
                    _ => "an included exogenous regressor",
                }
            )))
        };
        let expand_role_tokens = |tokens: &[String]| -> Result<Vec<String>, SessionError> {
            let mut out = Vec::with_capacity(tokens.len());
            for tok in tokens {
                if tok.contains('.') || tok.contains('#') {
                    let pre = fv_preparse_list(session.dataset(), tok)?;
                    if pre.all_plain_unomitted {
                        for v in pre.referenced_vars {
                            if !iv_var_exists_or_ts(session.dataset(), &v) {
                                return Err(SessionError::runtime(
                                    111,
                                    format!("variable {v} not found"),
                                ));
                            }
                            out.push(v);
                        }
                        continue;
                    }
                }
                out.push(tok.clone());
            }
            Ok(out)
        };
        let mut endog_list: Vec<String> = Vec::new();
        for tok in expand_role_tokens(&endog_test)? {
            check_role(
                session,
                &tok,
                &endog_names_eff.iter().collect::<Vec<_>>(),
                "endog",
            )?;
            if !endog_list.contains(&tok) {
                endog_list.push(tok);
            }
        }
        let mut orthog_list: Vec<String> = Vec::new();
        for tok in expand_role_tokens(&orthog_test)? {
            check_role(
                session,
                &tok,
                &left_in_z.iter().collect::<Vec<_>>(),
                "orthog",
            )?;
            if !orthog_list.contains(&tok) {
                orthog_list.push(tok);
            }
        }

        // Expand `partial(...)` via `fv_expand_list` so factor terms (`partial(i.grp)`,
        // `partial(2.grp 3.grp)`, `partial(i.g#c.x)`) match the model's exogenous columns by
        // canonical cell key while preserving the model's `inexog0` stripe names in `e(partial)`.
        let partial_cons_requested = partial_raw.iter().any(|tok| tok == "_cons");
        if partial_cons_requested && !has_cons {
            return Err(SessionError::syntax(
                "_cons listed in partial() but no constant",
            ));
        }

        let mut exog_by_key: HashMap<
            IvOrderedCellKey,
            (String, String, Option<usize>, Option<usize>),
        > = HashMap::new();
        for comb_idx in
            endog_full_len - n_reclassified..endog_full_len + exog_exp.spec.columns.len()
        {
            let comb_col = &combined_spec.columns[comb_idx];
            if let Some(key) = fitted_col_ordered_cell_key(comb_col) {
                let eff_pos = eff_exog.iter().position(|&(ci, _)| ci == comb_idx);
                let active_eff_j_opt =
                    eff_pos.filter(|&ej| fr_res.status.get(ej).copied().unwrap_or(0) == 0);
                let pre_fe_eff_j_opt = eff_pos.filter(|&ej| {
                    if has_absorb {
                        !pre_fe_exog_collin.get(ej).copied().unwrap_or(false)
                    } else {
                        fr_res.status.get(ej).copied().unwrap_or(0) == 0
                    }
                });
                // `e(partial)` names a regressor that became collinear as it was before the drop
                // (`h`, `20.t`), while `combined_spec` and `inexog0` use the omitted stripe
                // (`o.h`, `20o.t`).
                let display_name = if let Some(before) = names_before_drop.get(&comb_col.stripe.1) {
                    before.clone()
                } else if comb_col.is_omitted
                    && let [FittedComponent::Continuous { var, .. }] =
                        comb_col.components.as_slice()
                {
                    var.clone()
                } else {
                    comb_col.stripe.1.clone()
                };
                exog_by_key.entry(key).or_insert_with(|| {
                    (
                        display_name,
                        comb_col.stripe.1.clone(),
                        active_eff_j_opt,
                        pre_fe_eff_j_opt,
                    )
                });
            }
        }
        let mut partial_macro_list: Vec<String> = Vec::new();
        let mut partial_kept_names: Vec<String> = Vec::new();
        let mut partial_comb_stripes: Vec<String> = Vec::new();
        let mut partial_active_indices: Vec<usize> = Vec::new();
        let mut partial_pre_indices: Vec<usize> = Vec::new();
        for (stripe, key) in &partial_terms? {
            let Some((display_name, comb_stripe, active_eff_j_opt, pre_fe_eff_j_opt)) =
                exog_by_key.get(key)
            else {
                return Err(SessionError::syntax(format!(
                    "{stripe} listed in partial() is not an included exogenous regressor"
                )));
            };
            // `e(partial)` repeats a regressor the user lists twice.
            partial_macro_list.push(display_name.clone());
            if !partial_comb_stripes.contains(comb_stripe) {
                partial_comb_stripes.push(comb_stripe.clone());
                if combined_spec
                    .columns
                    .iter()
                    .any(|c| !c.is_omitted && c.stripe.1 == *comb_stripe)
                {
                    partial_kept_names.push(comb_stripe.clone());
                }
            }
            if let Some(ej) = *active_eff_j_opt
                && !partial_active_indices.contains(&ej)
            {
                partial_active_indices.push(ej);
            }
            if let Some(ej) = *pre_fe_eff_j_opt
                && !partial_pre_indices.contains(&ej)
            {
                partial_pre_indices.push(ej);
            }
        }
        let partial_any = partial_cons_requested || !partial_macro_list.is_empty();
        if partial_any {
            applied_partial_macros = partial_comb_stripes.clone();
        }
        let extra_fe_partial = partial_pre_indices
            .len()
            .saturating_sub(partial_active_indices.len());
        let partial_added_check =
            partial_active_indices.len() + usize::from(partial_any && has_cons);
        if !has_absorb && partial_any && partial_added_check == 0 && z_rank >= n_obs_eff {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }

        // Black-box Stata `ivreghdfe`: `first` / `savefirst` fails with `r(504)` (creating no
        // `_ivreg2_*` stored estimates) whenever any pre-FE non-collinear first-stage regressor
        // (excluded instrument or unpartialled included exogenous regressor) is absorbed by FEs.
        if has_absorb && (opt_first || save_first) && !no_endog {
            let any_inst_fe_dropped = (0..ni_eff).any(|j| {
                !pre_fe_inst_collin.get(j).copied().unwrap_or(false)
                    && fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) != 0
            });
            let any_exog_fe_dropped = eff_exog.iter().enumerate().any(|(j, &(ci, _))| {
                !pre_fe_exog_collin.get(j).copied().unwrap_or(false)
                    && !partial_comb_stripes.contains(&combined_spec.columns[ci].stripe.1)
                    && fr_res.status.get(j).copied().unwrap_or(0) != 0
            });
            if any_inst_fe_dropped || any_exog_fe_dropped {
                return Err(SessionError::runtime(504, "matrix has missing values"));
            }
        }

        let wants_c_stat = !endog_test.is_empty() || !orthog_test.is_empty();
        if wants_extras
            && (opt_bw.is_some()
                || opt_dkraay.is_some()
                || (cluster_vars.len() > 1 && wants_c_stat)
                || cluster_vars.iter().any(|c| c.contains('#')))
        {
            return Err(SessionError::not_implemented(format!(
                "{cmd_name} partial(), endog() and orthog() are not implemented with HAC or multi-way C-test VCEs"
            )));
        }

        // Dense data over the solver rows: aweights/pweights normalized to the row count.
        let n_s = solver_map.n_solver();
        let w_solver: Option<Vec<f64>> = sample.weights().map(|ws| {
            solver_map
                .solver_to_kept()
                .iter()
                .map(|&ki| ws[ki])
                .collect()
        });
        let (dw, rw): (Vec<f64>, Vec<f64>) = match (sample.weight_kind(), w_solver) {
            (Some(WeightKind::Frequency | WeightKind::Importance), Some(w)) => (w.clone(), w),
            (Some(_), Some(w)) => {
                let total: f64 = w.iter().sum();
                let wn: Vec<f64> = w.iter().map(|v| v * n_s as f64 / total).collect();
                let w2: Vec<f64> = wn.iter().map(|v| v * v).collect();
                (wn, w2)
            }
            _ => (vec![1.0; n_s], vec![1.0; n_s]),
        };

        // When `has_absorb`, demean `y`, `exog`, `endog`, and `inst` by the absorbed FEs once and
        // scatter back to `solver_map` order so `partial()`, `savefirst` `e(S)`, and `endog()` /
        // `orthog()` all operate on the exact post-FE variables.
        let (y_work, exog_work, endog_work, inst_work) = if has_absorb && !split_single_fw_row {
            let r_dm = 1 + nx_eff + ne_eff + ni_eff;
            let inst_slice_src = inst_for_solver.as_deref().unwrap_or(&eff_inst);
            let mut slices: Vec<&[f64]> = Vec::with_capacity(r_dm);
            slices.push(&y_solver);
            for (_, c) in &eff_exog {
                slices.push(c.as_slice());
            }
            for (_, c) in &eff_endog {
                slices.push(c.as_slice());
            }
            for c in inst_slice_src {
                slices.push(c.as_slice());
            }
            let mut rows = fr_session.gather(&slices, &ctx).map_err(map_fixreg_error)?;
            let solve_opts = fixreg_core::absorber::SolveOpts {
                tol,
                maxiter,
                want_coefs: false,
            };
            fixreg_core::par::with_pool(1, |pool| {
                fr_session.absorber_mut().residualize(
                    &mut rows,
                    r_dm,
                    &solve_opts,
                    None,
                    pool,
                    &ctx,
                )
            })
            .map_err(map_fixreg_error)?
            .map_err(map_fixreg_error)?;
            let row_order = fr_session.absorber().row_order();
            let mut y_dm = vec![0.0f64; n_s];
            let mut ex_dm = vec![vec![0.0f64; n_s]; nx_eff];
            let mut en_dm = vec![vec![0.0f64; n_s]; ne_eff];
            let mut in_dm = vec![vec![0.0f64; n_s]; ni_eff];
            for i in 0..n_s {
                let dst = row_order[i] as usize;
                let row = &rows[i * r_dm..(i + 1) * r_dm];
                y_dm[dst] = row[0];
                for j in 0..nx_eff {
                    ex_dm[j][dst] = row[1 + j];
                }
                for j in 0..ne_eff {
                    en_dm[j][dst] = row[1 + nx_eff + j];
                }
                for j in 0..ni_eff {
                    in_dm[j][dst] = row[1 + nx_eff + ne_eff + j];
                }
            }
            (y_dm, ex_dm, en_dm, in_dm)
        } else {
            let inst_slice_src = inst_for_solver.as_deref().unwrap_or(&eff_inst);
            (
                y_solver.clone(),
                eff_exog.iter().map(|(_, c)| c.clone()).collect(),
                eff_endog.iter().map(|(_, c)| c.clone()).collect(),
                inst_slice_src.to_vec(),
            )
        };

        let civ_vce = if let Some(cl) = cluster_vars.first() {
            let values = extract_factor_values(session.dataset(), cl, sample.kept_rows())?;
            let mut codes: HashMap<Vec<u8>, usize> = HashMap::new();
            let ids: Vec<usize> = solver_map
                .solver_to_kept()
                .iter()
                .map(|&ki| {
                    let key = civ_factor_key(&values, ki);
                    let next = codes.len();
                    *codes.entry(key).or_insert(next)
                })
                .collect();
            CivVce::Cluster(ids, codes.len())
        } else if opt_robust {
            CivVce::Robust
        } else {
            CivVce::Iid
        };
        let ctx_civ = CivCtx {
            y: &y_work,
            w: &dw,
            rw: &rw,
            vce: &civ_vce,
        };
        let ones = vec![1.0; n_s];
        let mut active_comb_set: HashSet<usize> = HashSet::new();
        let mut x_cols: Vec<&[f64]> = Vec::new();
        for (j, col) in endog_work.iter().enumerate() {
            if fr_res.status.get(nx_eff + j).copied().unwrap_or(0) == 0 {
                x_cols.push(col);
                active_comb_set.insert(eff_endog[j].0);
            }
        }
        for (j, col) in exog_work.iter().enumerate() {
            if fr_res.status.get(j).copied().unwrap_or(0) == 0 {
                x_cols.push(col);
                active_comb_set.insert(eff_exog[j].0);
            }
        }
        if has_cons {
            x_cols.push(&ones);
            if let Some(ci) = cons_combined_idx {
                active_comb_set.insert(ci);
            }
        }
        let mut z_cols: Vec<&[f64]> = Vec::new();
        let mut z_names: Vec<String> = Vec::new();
        for (j, (col, n)) in inst_work.iter().zip(&inst_names_eff).enumerate() {
            if fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) == 0 {
                z_cols.push(col);
                z_names.push(n.clone());
            }
        }
        for (j, (col, n)) in exog_work.iter().zip(&exog_names_eff).enumerate() {
            if fr_res.status.get(j).copied().unwrap_or(0) == 0 {
                z_cols.push(col);
                z_names.push(n.clone());
            }
        }
        if has_cons {
            z_cols.push(&ones);
            z_names.push("_cons".to_string());
        }

        // First-stage statistics (`e(first)`, 21 x #endog) and stored first-stage regressions.
        let mut first_mat_data: Option<Vec<f64>> = fr_res
            .matrix("first")
            .filter(|f| f.rows == FIRST_ROWS.len() && f.cols == endog_names_eff.len())
            .map(|f| f.data.clone());
        let partial_cons = partial_any && has_cons;
        let partial_macro_set: Vec<String> = partial_comb_stripes
            .iter()
            .cloned()
            .chain(partial_cons.then(|| "_cons".to_string()))
            .collect();
        let p_basis = match partial_basis.take() {
            Some(mut basis) => {
                for q in &mut basis {
                    let norm = civ_col_norm(q, &dw);
                    q.iter_mut().for_each(|v| *v /= norm);
                }
                basis
            }
            None => {
                let mut p_cols: Vec<&[f64]> = Vec::new();
                if partial_cons {
                    p_cols.push(&ones);
                }
                p_cols.extend(partial_active_indices.iter().map(|&ej| &exog_work[ej][..]));
                civ_partial_basis(&p_cols, &dw)
            }
        };
        if save_first {
            // Black-box Stata: `savefirst` creates `_est_<name>` (preserving `e(sample)` on
            // `estimates restore`) for plain `ivreg2`, whereas `partial()` and `ivreghdfe, a()`
            // omit `_est_<name>` so restored `e(sample)` sums to 0.
            save_first_has_esample = !partial_any && !has_absorb;
            let prefix = savefprefix
                .clone()
                .unwrap_or_else(|| "_ivreg2_".to_string());
            let n_clust = scalars.get("N_clust").cloned();
            let mut z_work_full: Vec<&[f64]> = Vec::with_capacity(lz_fr);
            for col in &inst_work {
                z_work_full.push(col.as_slice());
            }
            for col in &exog_work {
                z_work_full.push(col.as_slice());
            }
            if report_constant {
                z_work_full.push(&ones);
            }
            // Precompute reduced-form residual `u_rf` and every first-stage residual `v_hat[pe]`
            // so 2-way cluster `psd0`/`psda` repairs the joint `(1 + K1)*L` reduced-form +
            // first-stage moment covariance matrix matching live Stata `ivreg2` / `ivreghdfe`.
            let joint_first_resids: Vec<Vec<f64>> = if opt_bw.is_none()
                && opt_dkraay.is_none()
                && !split_single_fw_row
                && z_work_full.len() == lz_fr
            {
                let mut resids: Vec<Vec<f64>> = Vec::with_capacity(1 + endog_names_eff.len());
                // Reduced-form residual `u_rf` of `y_work` on active `z_work_full`.
                let active_z_all: Vec<&[f64]> = z_work_full
                    .iter()
                    .copied()
                    .filter(|col| {
                        col.iter().zip(&dw).map(|(&v, &w)| w * v * v).sum::<f64>() > 1e-24
                    })
                    .collect();
                let u_rf = if active_z_all.is_empty() {
                    y_work.clone()
                } else {
                    let la_all = active_z_all.len();
                    let zz_all = civ_gram(&active_z_all, &active_z_all, &dw);
                    let (zz_all_inv, _) = stata_invsym_scaled(&zz_all, la_all);
                    let zy_all = civ_xty(&active_z_all, &y_work, &dw);
                    let b_rf: Vec<f64> = (0..la_all)
                        .map(|r| {
                            (0..la_all)
                                .map(|c| zz_all_inv[r * la_all + c] * zy_all[c])
                                .sum()
                        })
                        .collect();
                    (0..n_s)
                        .map(|i| {
                            let pred: f64 = active_z_all
                                .iter()
                                .zip(&b_rf)
                                .map(|(col, &b)| col[i] * b)
                                .sum();
                            y_work[i] - pred
                        })
                        .collect()
                };
                resids.push(u_rf);
                for (pe, endog_col) in endog_work.iter().enumerate().take(endog_names_eff.len()) {
                    if let Some(bf) = fr_res.matrix(&format!("bfirst{}", pe + 1))
                        && bf.data.len() == lz_fr
                    {
                        let v_hat: Vec<f64> = (0..n_s)
                            .map(|i| {
                                let pred: f64 = (0..lz_fr)
                                    .map(|slot| z_work_full[slot][i] * bf.data[slot])
                                    .sum();
                                endog_col[i] - pred
                            })
                            .collect();
                        resids.push(v_hat);
                    } else {
                        resids.push(vec![0.0; n_s]);
                    }
                }
                resids
            } else {
                Vec::new()
            };
            for (pe, endog_name) in endog_names_eff.iter().enumerate() {
                let synth_zero_first = has_absorb
                    && fr_res.status.get(nx_eff + pe).copied().unwrap_or(0) != 0
                    && fr_res.matrix(&format!("bfirst{}", pe + 1)).is_none();
                let (bf_data, vf_data, sf_data): (Vec<f64>, Vec<f64>, Vec<f64>) =
                    if synth_zero_first {
                        let lz_z = inst_names_eff.len()
                            + exog_names_eff.len()
                            + usize::from(report_constant);
                        let n_first = fr_res.scalar("N").unwrap_or(n_s as f64);
                        let sdof_first = fr_res.scalar("sdofminus").unwrap_or(0.0);
                        let act_z = (0..ni_eff)
                            .filter(|&j| {
                                fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) == 0
                            })
                            .count()
                            + (0..nx_eff)
                                .filter(|&j| fr_res.status.get(j).copied().unwrap_or(0) == 0)
                                .count();
                        let dfr_z = (n_first - sdof_first - act_z as f64).max(0.0);
                        if let Some(ref mut fdata) = first_mat_data {
                            fdata[pe] = 0.0;
                        }
                        (
                            vec![0.0; lz_z],
                            vec![0.0; lz_z * lz_z],
                            vec![0.0, dfr_z, act_z as f64, n_first],
                        )
                    } else {
                        let (Some(bf), Some(vf), Some(sf)) = (
                            fr_res.matrix(&format!("bfirst{}", pe + 1)),
                            fr_res.matrix(&format!("Vfirst{}", pe + 1)),
                            fr_res.matrix(&format!("sfirst{}", pe + 1)),
                        ) else {
                            continue;
                        };
                        (bf.data.clone(), vf.data.clone(), sf.data.clone())
                    };
                let lz = bf_data.len();
                let active_base = inst_names_eff.len() + exog_names_eff.len();
                let has_first_cons = lz == active_base + 1;
                if (lz != active_base && !has_first_cons)
                    || vf_data.len() != lz * lz
                    || sf_data.len() < 4
                {
                    continue;
                }
                // Embed omitted columns from `exexog0` and `inexog0` with zero coef/variance so
                // restored `_ivreg2_<endog>` exposes `_b[var] == 0` for `o.`/`b.`/collinear terms.
                let mut full_entries: Vec<(String, Option<usize>)> = Vec::new();
                let mut inst_cursor = 0usize;
                for (col, (name0, omitted0)) in inst_exp.spec.columns.iter().zip(&exexog0) {
                    if col.is_omitted {
                        full_entries.push((name0.clone(), None));
                    } else {
                        let slot = (!*omitted0).then_some(inst_cursor);
                        full_entries.push((name0.clone(), slot));
                        inst_cursor += 1;
                    }
                }
                let mut exog_cursor = 0usize;
                for (col, (name0, omitted0)) in exog_exp.spec.columns.iter().zip(&inexog0) {
                    if col.is_omitted {
                        full_entries.push((name0.clone(), None));
                    } else {
                        let slot = (!*omitted0).then_some(inst_names_eff.len() + exog_cursor);
                        full_entries.push((name0.clone(), slot));
                        exog_cursor += 1;
                    }
                }
                if has_first_cons {
                    full_entries.push(("_cons".to_string(), Some(lz - 1)));
                }
                let kept_entries: Vec<&(String, Option<usize>)> = full_entries
                    .iter()
                    .filter(|(name, slot)| {
                        !partial_macro_set.contains(name) && (!partial_any || slot.is_some())
                    })
                    .collect();
                let k = kept_entries.len();
                let col_stripes = canonicalize_eb_stripes(
                    kept_entries
                        .iter()
                        .map(|(name, _)| (String::new(), name.clone()))
                        .collect(),
                );
                let old_dfr_first = sf_data[1];
                let dfr_first = old_dfr_first - extra_fe_partial as f64;
                if extra_fe_partial > 0 && dfr_first <= 0.0 {
                    return Err(SessionError::runtime(504, "matrix has missing values"));
                }
                let dfr_scale = if extra_fe_partial > 0 && old_dfr_first > 0.0 {
                    old_dfr_first / dfr_first
                } else {
                    1.0
                };
                let mut v_cells: Vec<f64> = kept_entries
                    .iter()
                    .flat_map(|(_, oi)| kept_entries.iter().map(move |(_, oj)| (*oi, *oj)))
                    .map(|(oi, oj)| match (oi, oj) {
                        (Some(i), Some(j)) => vf_data[i * lz + j] * dfr_scale,
                        _ => 0.0,
                    })
                    .collect();

                // Compute first-stage moment covariance `e(S)` (and PSD-repaired `e(V)` when
                // 2-way cluster + `psd0`/`psda`) over active kept instruments.
                let mut first_s_mat: Option<StataMatrix> = None;
                if opt_bw.is_none()
                    && opt_dkraay.is_none()
                    && !split_single_fw_row
                    && joint_first_resids.len() == 1 + endog_names_eff.len()
                    && z_work_full.len() >= lz
                {
                    let active_kept: Vec<(usize, String, usize)> = kept_entries
                        .iter()
                        .enumerate()
                        .filter_map(|(ki, (name, slot))| slot.map(|s| (ki, name.clone(), s)))
                        .collect();
                    let l_f = active_kept.len();
                    if l_f > 0 {
                        let mut z_f_owned: Vec<Vec<f64>> = Vec::with_capacity(l_f);
                        for &(_, _, slot) in &active_kept {
                            z_f_owned.push(civ_residualize(z_work_full[slot], &p_basis, &dw));
                        }
                        let z_f_refs: Vec<&[f64]> = z_f_owned.iter().map(Vec::as_slice).collect();
                        let joint_refs: Vec<&[f64]> =
                            joint_first_resids.iter().map(Vec::as_slice).collect();
                        if let Some((omega_f, v_psd_opt)) = compute_first_stage_s_and_v(
                            &fr_session,
                            opt_robust,
                            opt_psd,
                            dfr_first,
                            &joint_refs,
                            1 + pe,
                            &z_f_refs,
                            threads,
                        ) {
                            let s_stripes = canonicalize_eb_stripes(
                                active_kept
                                    .iter()
                                    .map(|(_, name, _)| (String::new(), name.clone()))
                                    .collect(),
                            );
                            first_s_mat = Some(StataMatrix::new(
                                l_f,
                                l_f,
                                s_stripes.clone(),
                                s_stripes,
                                omega_f.into_iter().map(f64_cell).collect(),
                            ));
                            if let Some(v_psd) = v_psd_opt {
                                for (ra, &(rk, _, _)) in active_kept.iter().enumerate() {
                                    for (ca, &(ck, _, _)) in active_kept.iter().enumerate() {
                                        v_cells[rk * k + ck] = v_psd[ra * l_f + ca];
                                    }
                                }
                            }
                        }
                    }
                }
                // Reconcile `e(first)` column `pe` for `extra_fe_partial > 0` (`ivreghdfe` with
                // FE-absorbed `partial()` regressors) and 2-way cluster PSD / non-PD `V_ex`.
                if let Some(ref mut fdata) = first_mat_data {
                    let ne_f = endog_names_eff.len();
                    if extra_fe_partial > 0 && old_dfr_first > 0.0 {
                        fdata[pe] *= dfr_scale.sqrt();
                        let f_scale = dfr_first / old_dfr_first;
                        for (r_f, r_df1, r_df2, r_p) in
                            [(3, 4, 5, 6), (7, 8, 9, 10), (14, 15, 16, 17)]
                        {
                            if fdata[r_f * ne_f + pe].is_finite() {
                                fdata[r_f * ne_f + pe] *= f_scale;
                            }
                            if cluster_vars.is_empty() {
                                fdata[r_df2 * ne_f + pe] = dfr_first;
                            }
                            fdata[r_p * ne_f + pe] = civ_ftail(
                                fdata[r_df1 * ne_f + pe],
                                fdata[r_df2 * ne_f + pe],
                                fdata[r_f * ne_f + pe],
                            );
                        }
                    }
                    if cluster_vars.len() >= 2
                        && opt_bw.is_none()
                        && opt_dkraay.is_none()
                        && !split_single_fw_row
                    {
                        let ex_kept: Vec<(usize, usize)> = kept_entries
                            .iter()
                            .enumerate()
                            .filter_map(|(ki, (_, slot))| {
                                slot.filter(|&s| s < inst_names_eff.len()).map(|s| (ki, s))
                            })
                            .collect();
                        let l1_act = ex_kept.len();
                        if l1_act > 0 {
                            let b_ex: Vec<f64> = ex_kept.iter().map(|&(_, s)| bf_data[s]).collect();
                            let mut v_ex = vec![0.0f64; l1_act * l1_act];
                            for (ra, &(rk, _)) in ex_kept.iter().enumerate() {
                                for (ca, &(ck, _)) in ex_kept.iter().enumerate() {
                                    v_ex[ra * l1_act + ca] = v_cells[rk * k + ck];
                                }
                            }
                            let (evals, _) = sym_eigen_desc(&v_ex, l1_act);
                            let max_ev = evals[0];
                            let min_ev = evals[l1_act - 1];
                            let is_pd = max_ev > 0.0 && min_ev > max_ev * 1e-12;
                            if !is_pd {
                                fdata[3 * ne_f + pe] = f64::NAN;
                                fdata[6 * ne_f + pe] = f64::NAN;
                                if ne_f == 1 {
                                    for row_i in [7, 10, 11, 12, 14, 17, 18, 19] {
                                        fdata[row_i * ne_f + pe] = f64::NAN;
                                    }
                                }
                            } else if opt_psd != Psd::None {
                                let (v_inv, v_rk) = stata_invsym_scaled(&v_ex, l1_act);
                                if v_rk == l1_act {
                                    let quad = civ_quad(&v_inv, &b_ex);
                                    let df1 = l1_act as f64;
                                    let df2 = fdata[5 * ne_f + pe];
                                    let f_val = quad / df1;
                                    let p_val = civ_ftail(df1, df2, f_val);
                                    fdata[3 * ne_f + pe] = f_val;
                                    fdata[6 * ne_f + pe] = p_val;
                                    if ne_f == 1 {
                                        let big_n_f = sf_data[3];
                                        let g_min = fr_session
                                            .clusters()
                                            .iter()
                                            .map(|c| c.g)
                                            .min()
                                            .unwrap_or(0)
                                            as f64;
                                        let chi2_val = if g_min > 1.0 && dfr_first > 0.0 {
                                            f_val
                                                * df1
                                                * ((big_n_f - 1.0) / dfr_first * g_min
                                                    / (g_min - 1.0))
                                        } else {
                                            f64::NAN
                                        };
                                        let chi2_p = ChiSquared::new(df1)
                                            .ok()
                                            .map_or(f64::NAN, |d| d.sf(chi2_val.max(0.0)));
                                        fdata[7 * ne_f + pe] = f_val;
                                        fdata[10 * ne_f + pe] = p_val;
                                        fdata[11 * ne_f + pe] = chi2_val;
                                        fdata[12 * ne_f + pe] = chi2_p;
                                        fdata[14 * ne_f + pe] = f_val;
                                        fdata[17 * ne_f + pe] = p_val;
                                        fdata[18 * ne_f + pe] = chi2_val;
                                        fdata[19 * ne_f + pe] = chi2_p;
                                    }
                                }
                            }
                        }
                    }
                }
                // Black-box Stata `ivreg2` / `ivreghdfe`: when `partial()` slices first-stage `V`
                // under multi-way clustering without `psd0`/`psda`, `ereturn post` zeroes `e(V)`
                // if any off-diagonal violates pairwise Cauchy-Schwarz (`V_ij^2 > V_ii * V_jj`).
                if partial_any && cluster_vars.len() >= 2 && opt_psd == Psd::None {
                    let mut cs_violated = false;
                    'cs_check: for i in 0..k {
                        let vii = v_cells[i * k + i];
                        for j in (i + 1)..k {
                            let vjj = v_cells[j * k + j];
                            let prod = vii * vjj;
                            if prod > 0.0 {
                                let vij = v_cells[i * k + j];
                                if vij * vij > prod * (1.0 + 1e-11) {
                                    cs_violated = true;
                                    break 'cs_check;
                                }
                            }
                        }
                    }
                    if cs_violated {
                        v_cells.fill(0.0);
                    }
                }

                let mut store = ReturnStore::default();
                store.set_matrix(
                    "b",
                    StataMatrix::new(
                        1,
                        k,
                        vec![(String::new(), "y1".to_string())],
                        col_stripes.clone(),
                        kept_entries
                            .iter()
                            .map(|(_, idx)| f64_cell(idx.map_or(0.0, |i| bf_data[i])))
                            .collect(),
                    ),
                );
                store.set_matrix(
                    "V",
                    StataMatrix::new(
                        k,
                        k,
                        col_stripes.clone(),
                        col_stripes,
                        v_cells.into_iter().map(f64_cell).collect(),
                    ),
                );
                if let Some(sm) = first_s_mat {
                    store.set_matrix("S", sm);
                }
                // `sfirst#` = [rmse, df_r, df_m, N].
                store.set_scalar("N", StataScalar::from_f64(sf_data[3]));
                store.set_scalar("rmse", StataScalar::from_f64(sf_data[0] * dfr_scale.sqrt()));
                store.set_scalar("df_r", StataScalar::from_f64(dfr_first));
                // Black-box: the first-stage `e(df_m)` counts active non-collinear non-constant
                // instruments + included exogenous regressors (also after `partial()`).
                let df_m = exexog0.iter().filter(|(_, omitted)| !*omitted).count()
                    + inexog0.iter().filter(|(_, omitted)| !*omitted).count();
                store.set_scalar("df_m", StataScalar::from_f64(df_m as f64));
                store.set_scalar("k_eq", StataScalar::from_f64(1.0));
                let name = format!("{prefix}{endog_name}");
                store.set_macro("_estimates_name", name.clone());
                store.set_macro("depvar", endog_name.clone());
                store.set_macro("properties", "b V");
                store.set_macro("cmd", "ivreg2");
                store.set_macro("model", "first");
                if !cluster_vars.is_empty() {
                    if let Some(nc) = &n_clust {
                        store.set_scalar("N_clust", nc.clone());
                    }
                    if cluster_vars.len() == 2 {
                        if let Some(nc1) = scalars.get("N_clust1") {
                            store.set_scalar("N_clust1", nc1.clone());
                        }
                        if let Some(nc2) = scalars.get("N_clust2") {
                            store.set_scalar("N_clust2", nc2.clone());
                        }
                        store.set_macro("vce", "robust two-way cluster");
                        store.set_macro("clustvar", cluster_vars.join(" "));
                        store.set_macro("clustvar1", cluster_vars[0].clone());
                        store.set_macro("clustvar2", cluster_vars[1].clone());
                        store.set_macro(
                            "hacsubtitleV",
                            format!(
                                "Statistics robust to heteroskedasticity and clustering on {} and {}",
                                cluster_vars[0], cluster_vars[1]
                            ),
                        );
                    } else {
                        let cl = &cluster_vars[0];
                        store.set_macro("vce", "robust cluster");
                        store.set_macro("clustvar", cl.clone());
                        store.set_macro(
                            "hacsubtitleV",
                            format!(
                                "Statistics robust to heteroskedasticity and clustering on {cl}"
                            ),
                        );
                    }
                    store.set_macro("vcetype", "Robust");
                } else if opt_robust {
                    store.set_macro("vce", "robust");
                    store.set_macro("vcetype", "Robust");
                    store.set_macro("hacsubtitleV", "Statistics robust to heteroskedasticity");
                } else {
                    store.set_macro(
                        "hacsubtitleV",
                        "Statistics consistent for homoskedasticity only",
                    );
                }
                store.set_macro(
                    "estimates_title",
                    format!("First-stage regression: {endog_name}"),
                );
                first_slots.push((name, store));
            }
            if !first_slots.is_empty() {
                macros.insert(
                    "firsteqs".to_string(),
                    first_slots
                        .iter()
                        .map(|(n, _)| n.as_str())
                        .collect::<Vec<_>>()
                        .join(" "),
                );
            }
        }
        if let Some(fdata) = first_mat_data {
            extra_matrices.insert(
                "first".to_string(),
                StataMatrix::new(
                    FIRST_ROWS.len(),
                    endog_names_eff.len(),
                    FIRST_ROWS
                        .iter()
                        .map(|r| (String::new(), (*r).to_string()))
                        .collect(),
                    endog_names_eff
                        .iter()
                        .map(|n| (String::new(), n.clone()))
                        .collect(),
                    fdata.into_iter().map(f64_cell).collect(),
                ),
            );
        }

        // Black-box: `first` without `savefirst` discards the `_ivreg2_<endog>` results of
        // this model's endogenous regressors (`ffirst` and plain fits keep them).
        if opt_first && !save_first {
            dropped_first = endog_names_eff
                .iter()
                .map(|n| format!("_ivreg2_{n}"))
                .collect();
        }

        // `partial()`: the coefficients of the remaining regressors are the full model's
        // (Frisch-Waugh-Lovell); the fit statistics are those of the partialled-out model.
        struct PartialCData {
            y: Vec<f64>,
            x_cols: Vec<Vec<f64>>,
            z_cols: Vec<Vec<f64>>,
            z_names: Vec<String>,
            en_map: HashMap<String, Vec<f64>>,
        }
        let mut partial_c_data: Option<PartialCData> = None;
        if partial_any {
            let sdof_orig = fr_res.scalar("sdofminus").unwrap_or(0.0);
            let k_full = x_cols.len();
            let combined_names: Vec<String> = combined_spec
                .columns
                .iter()
                .map(|c| c.stripe.1.clone())
                .collect();
            let keep: Vec<usize> = (0..combined_names.len())
                .filter(|&i| {
                    !partial_macro_set.contains(&combined_names[i])
                        && !combined_spec.columns[i].is_omitted
                })
                .collect();
            if keep.is_empty() {
                return Err(SessionError::runtime(102, "too few variables specified"));
            }
            let n_cols = combined_names.len();
            let get = |s: &BTreeMap<String, StataScalar>, k: &str| match s.get(k) {
                Some(StataScalar::Float(v)) => Some(*v),
                _ => None,
            };
            let big_n = get(&scalars, "N").unwrap_or(n_s as f64);
            let old_nk = big_n - k_full as f64 - sdof_orig;
            let new_nk = old_nk - extra_fe_partial as f64;
            if new_nk <= 1e-9 && (effective_small || has_absorb) {
                return Err(SessionError::runtime(504, "matrix has missing values"));
            }
            let rss = get(&scalars, "rss").unwrap_or(f64::NAN);
            let y_tilde = civ_residualize(&y_work, &p_basis, &dw);
            let sw: f64 = dw.iter().sum();
            let yy: f64 = y_tilde.iter().zip(&dw).map(|(y, w)| w * y * y).sum();
            let mean = y_tilde.iter().zip(&dw).map(|(y, w)| w * y).sum::<f64>() / sw;
            let yyc: f64 = y_tilde
                .iter()
                .zip(&dw)
                .map(|(y, w)| w * (y - mean) * (y - mean))
                .sum();
            let r2 = 1.0 - rss / yy;
            let partial_added = partial_active_indices.len() + usize::from(partial_cons);
            let partialcons_val = if has_absorb {
                sdof_orig
            } else if partial_cons {
                1.0
            } else {
                0.0
            };
            let partial_ct_val = partial_pre_indices.len() as f64 + partialcons_val;
            let k_left: Vec<usize> = keep
                .iter()
                .copied()
                .filter(|&i| Some(i) != cons_combined_idx && active_comb_set.contains(&i))
                .collect();
            let fdf2 = if cluster_vars.is_empty() {
                new_nk.max(0.0)
            } else {
                get(&scalars, "Fdf2").unwrap_or(new_nk.max(0.0))
            };
            let set = |s: &mut BTreeMap<String, StataScalar>, k: &str, v: f64| {
                s.insert(k.to_string(), StataScalar::from_f64(v));
            };
            set(&mut scalars, "yy", yy);
            set(&mut scalars, "yyc", yyc);
            set(&mut scalars, "r2", r2);
            if scalars.contains_key("r2u") {
                set(&mut scalars, "r2u", r2);
            }
            if scalars.contains_key("r2c") {
                set(&mut scalars, "r2c", 1.0 - rss / yyc);
            }
            set(&mut scalars, "mss", yy - rss);
            if new_nk > 1e-9 {
                set(&mut scalars, "r2_a", 1.0 - (1.0 - r2) * big_n / new_nk);
            } else {
                scalars.insert("r2_a".to_string(), StataScalar::Missing(StataMissing::Dot));
            }
            for key in ["rankxx", "rankzz"] {
                if let Some(v) = get(&scalars, key) {
                    set(&mut scalars, key, v - partial_added as f64);
                }
            }
            if let Some(v) = get(&scalars, "inexog_ct") {
                set(
                    &mut scalars,
                    "inexog_ct",
                    (v - partial_pre_indices.len() as f64).max(0.0),
                );
            }
            if extra_fe_partial > 0 {
                if let Some(v) = get(&scalars, "df_m") {
                    set(&mut scalars, "df_m", v + extra_fe_partial as f64);
                }
                if effective_small && new_nk > 1e-9 && rss.is_finite() {
                    set(&mut scalars, "rmse", (rss / new_nk).sqrt());
                }
                if cluster_vars.is_empty() && new_nk > 1e-9 {
                    set(&mut scalars, "Fdf2", new_nk);
                    if effective_small {
                        set(&mut scalars, "df_r", new_nk);
                    }
                }
                if !non_iid_vce && effective_small && old_nk > 1e-9 && new_nk > 1e-9 {
                    let v_scale = old_nk / new_nk;
                    for val in &mut v_full {
                        *val *= v_scale;
                    }
                }
            } else if cluster_vars.is_empty() && new_nk <= 1e-9 {
                set(&mut scalars, "Fdf2", 0.0);
            }
            set(&mut scalars, "cons", 0.0);
            set(&mut scalars, "partial_ct", partial_ct_val);
            set(&mut scalars, "partialcons", partialcons_val);
            set(&mut scalars, "sdofminus", partial_ct_val);
            macros.insert("partial".to_string(), partial_macro_list.join(" "));
            if !partial_kept_names.is_empty() {
                macros.insert("partial1".to_string(), partial_kept_names.join(" "));
            }
            if partial_added > 0 || extra_fe_partial > 0 {
                for macro_key in ["inexog0", "inexog1", "insts0", "insts1"] {
                    if let Some(cur) = macros.get(macro_key).cloned() {
                        let filtered: Vec<&str> = cur
                            .split_whitespace()
                            .filter(|tok| !partial_comb_stripes.iter().any(|p| p == tok))
                            .collect();
                        if filtered.is_empty() {
                            macros.remove(macro_key);
                        } else {
                            macros.insert(macro_key.to_string(), filtered.join(" "));
                        }
                    }
                }
            }

            let k = keep.len();
            let b_new: Vec<f64> = keep.iter().map(|&i| b_full[i]).collect();
            let mut v_new: Vec<f64> = keep
                .iter()
                .flat_map(|&i| keep.iter().map(move |&j| (i, j)))
                .map(|(i, j)| v_full[i * n_cols + j])
                .collect();
            debug_assert_eq!(v_new.len(), k * k);

            // Prepare residualized kept exogenous, endogenous, and excluded-instrument columns,
            // plus the kept instrument layout for post-partial `e(S)` and `e(W)`.
            let mut ex_tilde_owned: Vec<(usize, Vec<f64>, usize, String)> = Vec::new();
            let mut in_tilde_owned: Vec<(Vec<f64>, usize, String)> = Vec::new();
            let mut en_tilde_owned: Vec<(usize, Vec<f64>, String)> = Vec::new();
            let mut z_p_slots: Vec<(usize, String)> = Vec::new();
            for j in 0..ni_eff {
                let is_kept_z = if has_absorb {
                    !pre_fe_inst_collin.get(j).copied().unwrap_or(false)
                } else {
                    fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) == 0
                };
                if is_kept_z {
                    z_p_slots.push((j, inst_names_eff[j].clone()));
                }
                if fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) == 0 {
                    let t = civ_residualize(&inst_work[j], &p_basis, &dw);
                    in_tilde_owned.push((t, j, inst_names_eff[j].clone()));
                }
            }
            for (j, &(ci, _)) in eff_exog.iter().enumerate() {
                let name = &combined_spec.columns[ci].stripe.1;
                if partial_macro_set.contains(name) {
                    continue;
                }
                let is_kept_z = if has_absorb {
                    !pre_fe_exog_collin.get(j).copied().unwrap_or(false)
                } else {
                    fr_res.status.get(j).copied().unwrap_or(0) == 0
                };
                if is_kept_z {
                    z_p_slots.push((ni_eff + j, name.clone()));
                }
                if fr_res.status.get(j).copied().unwrap_or(0) == 0 {
                    let t = civ_residualize(&exog_work[j], &p_basis, &dw);
                    ex_tilde_owned.push((ci, t, ni_eff + j, name.clone()));
                }
            }
            for (j, &(ci, _)) in eff_endog.iter().enumerate() {
                if fr_res.status.get(nx_eff + j).copied().unwrap_or(0) == 0 {
                    let t = civ_residualize(&endog_work[j], &p_basis, &dw);
                    en_tilde_owned.push((ci, t, endog_names_eff[j].clone()));
                }
            }
            let z_p_stripes = canonicalize_eb_stripes(
                z_p_slots
                    .iter()
                    .map(|(_, s)| (String::new(), s.clone()))
                    .collect(),
            );
            let k_zp = z_p_slots.len();
            let mut active_zp_slots: Vec<usize> =
                in_tilde_owned.iter().map(|(_, s, _)| *s).collect();
            active_zp_slots.extend(ex_tilde_owned.iter().map(|(_, _, s, _)| *s));

            // Recompute post-partial `e(condxx)` and `e(condzz)` on the residualized matrices.
            let x_tilde_refs: Vec<&[f64]> = en_tilde_owned
                .iter()
                .map(|(_, v, _)| v.as_slice())
                .chain(ex_tilde_owned.iter().map(|(_, v, _, _)| v.as_slice()))
                .collect();
            let z_tilde_refs: Vec<&[f64]> = in_tilde_owned
                .iter()
                .map(|(v, _, _)| v.as_slice())
                .chain(ex_tilde_owned.iter().map(|(_, v, _, _)| v.as_slice()))
                .collect();
            if let Some(cxx) = civ_cond_gram(&x_tilde_refs, &dw) {
                set(&mut scalars, "condxx", cxx);
            } else {
                scalars.insert(
                    "condxx".to_string(),
                    StataScalar::Missing(StataMissing::Dot),
                );
            }
            if let Some(czz) = civ_cond_gram(&z_tilde_refs, &dw) {
                set(&mut scalars, "condzz", czz);
            } else {
                scalars.insert(
                    "condzz".to_string(),
                    StataScalar::Missing(StataMissing::Dot),
                );
            }

            // For robust / 1-way / multi-way cluster VCEs with `partial()` (without HAC/DK),
            // `omega` (and any 2-way `psd0`/`psda` repair), `W`, `rankS`, `rankV`, Hansen `j`/`jp`,
            // and `F`/`Fp` operate on the partialled-out instruments and regressors.
            if non_iid_vce && opt_bw.is_none() && opt_dkraay.is_none() {
                let ex_refs: Vec<(usize, &[f64])> = ex_tilde_owned
                    .iter()
                    .map(|(ci, v, _, _)| (*ci, v.as_slice()))
                    .collect();
                let en_refs: Vec<(usize, &[f64])> = en_tilde_owned
                    .iter()
                    .map(|(ci, v, _)| (*ci, v.as_slice()))
                    .collect();
                let in_refs: Vec<&[f64]> = in_tilde_owned
                    .iter()
                    .map(|(v, _, _)| v.as_slice())
                    .collect();
                let psd_mode = if cluster_vars.len() >= 2 {
                    opt_psd
                } else {
                    Psd::None
                };
                if let Some(rep) = apply_cluster_psd_repair(
                    &mut fr_session,
                    &ctx,
                    false,
                    false,
                    effective_small,
                    psd_mode,
                    tol,
                    maxiter,
                    &y_tilde,
                    &ex_refs,
                    &en_refs,
                    &in_refs,
                    None,
                    partial_ct_val,
                    threads,
                ) {
                    // Map `rep.v_out` (`rep.k x rep.k` over `rep.x_combined_idx`) into `v_new`.
                    v_new.fill(0.0);
                    for (r_i, &ri_comb) in rep.x_combined_idx.iter().enumerate() {
                        if let Some(kr) = keep.iter().position(|&ki| ki == ri_comb) {
                            for (c_i, &ci_comb) in rep.x_combined_idx.iter().enumerate() {
                                if let Some(kc) = keep.iter().position(|&ki| ki == ci_comb) {
                                    v_new[kr * k + kc] = rep.v_out[r_i * rep.k + c_i];
                                }
                            }
                        }
                    }
                    let l_act = active_zp_slots.len();
                    if k_zp > 0
                        && rep.omega.len() == l_act * l_act
                        && rep.wmat.len() == l_act * l_act
                    {
                        let mut s_full = vec![0.0f64; k_zp * k_zp];
                        let mut w_full = vec![0.0f64; k_zp * k_zp];
                        for (r, &rs) in active_zp_slots.iter().enumerate() {
                            if let Some(rk) = z_p_slots.iter().position(|(s, _)| *s == rs) {
                                for (c, &cs) in active_zp_slots.iter().enumerate() {
                                    if let Some(ck) = z_p_slots.iter().position(|(s, _)| *s == cs) {
                                        s_full[rk * k_zp + ck] = rep.omega[r * l_act + c];
                                        w_full[rk * k_zp + ck] = rep.wmat[r * l_act + c];
                                    }
                                }
                            }
                        }
                        extra_matrices.insert(
                            "S".to_string(),
                            StataMatrix::new(
                                k_zp,
                                k_zp,
                                z_p_stripes.clone(),
                                z_p_stripes.clone(),
                                s_full.into_iter().map(f64_cell).collect(),
                            ),
                        );
                        extra_matrices.insert(
                            "W".to_string(),
                            StataMatrix::new(
                                k_zp,
                                k_zp,
                                z_p_stripes.clone(),
                                z_p_stripes.clone(),
                                w_full.into_iter().map(f64_cell).collect(),
                            ),
                        );
                    }
                    set(&mut scalars, "rankS", rep.rank_s as f64);
                    set(&mut scalars, "rankV", rep.rank_v as f64);
                    let any_unpart_z_fe_abs = has_absorb && (active_zp_slots.len() < k_zp);
                    if any_unpart_z_fe_abs {
                        scalars.insert("j".to_string(), StataScalar::Missing(StataMissing::Dot));
                        scalars.remove("jp");
                    } else if let Some(j_val) = rep.j {
                        set(&mut scalars, "j", j_val);
                        if let Some(jp_val) = rep.jp {
                            set(&mut scalars, "jp", jp_val);
                        } else {
                            scalars.remove("jp");
                        }
                    } else {
                        scalars.insert("j".to_string(), StataScalar::Missing(StataMissing::Dot));
                        scalars.remove("jp");
                    }
                    let df1 = k_left.len() as f64;
                    set(&mut scalars, "Fdf1", df1);
                    if let Some(f_val) = rep.f {
                        set(&mut scalars, "F", f_val);
                        if let Some(fp_val) = rep.fp {
                            set(&mut scalars, "Fp", fp_val);
                        }
                    } else {
                        scalars.insert("F".to_string(), StataScalar::Missing(StataMissing::Dot));
                        scalars.insert("Fp".to_string(), StataScalar::Missing(StataMissing::Dot));
                    }
                } else if en_refs.is_empty() && ex_refs.is_empty() {
                    if k_zp > 0 {
                        let zeros = vec![f64_cell(0.0); k_zp * k_zp];
                        extra_matrices.insert(
                            "S".to_string(),
                            StataMatrix::new(
                                k_zp,
                                k_zp,
                                z_p_stripes.clone(),
                                z_p_stripes.clone(),
                                zeros.clone(),
                            ),
                        );
                        extra_matrices.insert(
                            "W".to_string(),
                            StataMatrix::new(
                                k_zp,
                                k_zp,
                                z_p_stripes.clone(),
                                z_p_stripes.clone(),
                                zeros,
                            ),
                        );
                    }
                    set(&mut scalars, "rankS", 0.0);
                    set(&mut scalars, "rankV", 0.0);
                    set(&mut scalars, "Fdf1", 0.0);
                    scalars.insert("F".to_string(), StataScalar::Missing(StataMissing::Dot));
                    scalars.insert("Fp".to_string(), StataScalar::Missing(StataMissing::Dot));
                    scalars.insert("j".to_string(), StataScalar::Missing(StataMissing::Dot));
                    scalars.remove("jp");
                }
            } else {
                // Recompute post-partial `e(F)`, `e(Fdf1)`, `e(Fp)` directly via `stata_invsym`
                // on the kept `V` submatrix (handles singular clustered `V`).
                if !k_left.is_empty() {
                    let kl = k_left.len();
                    let df1 = kl as f64;
                    set(&mut scalars, "Fdf1", df1);
                    let v_left: Vec<f64> = k_left
                        .iter()
                        .flat_map(|&i| k_left.iter().map(move |&j| (i, j)))
                        .map(|(i, j)| v_full[i * n_cols + j])
                        .collect();
                    let b_left: Vec<f64> = k_left.iter().map(|&i| b_full[i]).collect();
                    let (vinv, v_rank) = stata_invsym(&v_left, kl);
                    if v_rank == 0 || new_nk <= 1e-9 {
                        scalars.insert("F".to_string(), StataScalar::Missing(StataMissing::Dot));
                        scalars.insert("Fp".to_string(), StataScalar::Missing(StataMissing::Dot));
                    } else {
                        let mut wald_val = 0.0f64;
                        for r_i in 0..kl {
                            for c_i in 0..kl {
                                wald_val += b_left[r_i] * vinv[r_i * kl + c_i] * b_left[c_i];
                            }
                        }
                        let mut f_val = wald_val / df1;
                        if !effective_small {
                            if let Some(g_cl) = get(&scalars, "N_clust")
                                && g_cl > 1.0
                                && big_n > 1.0
                            {
                                f_val *= (new_nk / (big_n - 1.0)) * ((g_cl - 1.0) / g_cl);
                            } else if big_n > 0.0 {
                                f_val *= new_nk / big_n;
                            }
                        }
                        if f_val.is_finite() {
                            set(&mut scalars, "F", f_val);
                            set(&mut scalars, "Fp", civ_ftail(df1, fdf2, f_val));
                        } else {
                            scalars
                                .insert("F".to_string(), StataScalar::Missing(StataMissing::Dot));
                            scalars
                                .insert("Fp".to_string(), StataScalar::Missing(StataMissing::Dot));
                        }
                    }
                }
                if non_iid_vce {
                    let (_, rv) = stata_invsym(&v_new, k);
                    if scalars.contains_key("rankV") {
                        set(&mut scalars, "rankV", rv as f64);
                    }
                    if let (Some(rs_old), Some(rzz_new)) =
                        (get(&scalars, "rankS"), get(&scalars, "rankzz"))
                    {
                        set(&mut scalars, "rankS", rs_old.min(rzz_new));
                    }
                } else {
                    if scalars.contains_key("rankV") {
                        let rv_val = (0..k).filter(|&i| v_new[i * k + i] != 0.0).count() as f64;
                        set(&mut scalars, "rankV", rv_val);
                    }
                    if let Some(rzz_new) = get(&scalars, "rankzz")
                        && scalars.contains_key("rankS")
                    {
                        set(&mut scalars, "rankS", rzz_new);
                    }
                    // Recompute IID post-partial `e(S)` and `e(W)`.
                    let l_act = active_zp_slots.len();
                    if k_zp > 0 && l_act > 0 && rss.is_finite() && sw > 0.0 {
                        let mut z_act_refs: Vec<&[f64]> = Vec::with_capacity(l_act);
                        for (v, _, _) in &in_tilde_owned {
                            z_act_refs.push(v.as_slice());
                        }
                        for (_, v, _, _) in &ex_tilde_owned {
                            z_act_refs.push(v.as_slice());
                        }
                        let zz_p = civ_gram(&z_act_refs, &z_act_refs, &dw);
                        let (zz_p_inv, _) = stata_invsym_scaled(&zz_p, l_act);
                        let s_scale = rss / (sw * sw);
                        let w_scale = if rss > 0.0 { (sw * sw) / rss } else { 0.0 };
                        let mut s_full = vec![0.0f64; k_zp * k_zp];
                        let mut w_full = vec![0.0f64; k_zp * k_zp];
                        for (r, &rs) in active_zp_slots.iter().enumerate() {
                            if let Some(rk) = z_p_slots.iter().position(|(s, _)| *s == rs) {
                                for (c, &cs) in active_zp_slots.iter().enumerate() {
                                    if let Some(ck) = z_p_slots.iter().position(|(s, _)| *s == cs) {
                                        s_full[rk * k_zp + ck] = zz_p[r * l_act + c] * s_scale;
                                        w_full[rk * k_zp + ck] = zz_p_inv[r * l_act + c] * w_scale;
                                    }
                                }
                            }
                        }
                        extra_matrices.insert(
                            "S".to_string(),
                            StataMatrix::new(
                                k_zp,
                                k_zp,
                                z_p_stripes.clone(),
                                z_p_stripes.clone(),
                                s_full.into_iter().map(f64_cell).collect(),
                            ),
                        );
                        extra_matrices.insert(
                            "W".to_string(),
                            StataMatrix::new(
                                k_zp,
                                k_zp,
                                z_p_stripes.clone(),
                                z_p_stripes.clone(),
                                w_full.into_iter().map(f64_cell).collect(),
                            ),
                        );
                    }
                }
            }
            if opt_gmm2s || kclass.is_some() {
                let mut x_gmm: Vec<(usize, Vec<f64>)> = Vec::new();
                for (ci, v, _) in &en_tilde_owned {
                    if let Some(pos) = keep.iter().position(|&ki| ki == *ci) {
                        x_gmm.push((pos, v.clone()));
                    }
                }
                let n_endog = x_gmm.len();
                for (ci, v, _, _) in &ex_tilde_owned {
                    if let Some(pos) = keep.iter().position(|&ki| ki == *ci) {
                        x_gmm.push((pos, v.clone()));
                    }
                }
                let mut z_gmm: Vec<Vec<f64>> = Vec::with_capacity(active_zp_slots.len());
                for (v, _, _) in &in_tilde_owned {
                    z_gmm.push(v.clone());
                }
                for (_, v, _, _) in &ex_tilde_owned {
                    z_gmm.push(v.clone());
                }
                gmm_partial_data = Some(GmmPartialData {
                    y: y_tilde.clone(),
                    x_cols: x_gmm,
                    n_endog,
                    z_cols: z_gmm,
                    z_slots_total: k_zp,
                    df_den: new_nk,
                });
            }
            if !endog_list.is_empty() || !orthog_list.is_empty() {
                let mut x_c: Vec<Vec<f64>> = Vec::new();
                let mut en_map: HashMap<String, Vec<f64>> = HashMap::new();
                for (_, v, name) in en_tilde_owned {
                    en_map.insert(name, v.clone());
                    x_c.push(v);
                }
                let mut z_c: Vec<Vec<f64>> = Vec::new();
                let mut z_n: Vec<String> = Vec::new();
                for (v, _, name) in in_tilde_owned {
                    z_c.push(v);
                    z_n.push(name);
                }
                for (_, v, _, name) in ex_tilde_owned {
                    x_c.push(v.clone());
                    z_c.push(v);
                    z_n.push(name);
                }
                partial_c_data = Some(PartialCData {
                    y: y_tilde,
                    x_cols: x_c,
                    z_cols: z_c,
                    z_names: z_n,
                    en_map,
                });
            }
            b_full = b_new;
            v_full = v_new;
            let old_cols = std::mem::take(&mut combined_spec.columns);
            combined_spec.columns = old_cols
                .into_iter()
                .enumerate()
                .filter(|(i, _)| keep.contains(i))
                .map(|(_, c)| c)
                .collect();
            if partial_cons {
                combined_spec.include_constant = false;
            }
        }

        // `endog()` and `orthog()` C-statistics run on the post-partial system (when `partial()`
        // is active) and report `.` (not `0`) when the main model's moment covariance `S` is
        // already rank-deficient (`e(j)` missing under non-IID VCE).
        if !endog_list.is_empty() || !orthog_list.is_empty() {
            let of_endog = kclass.as_ref().and_then(KClass::of_endog_test);
            let main_s_singular =
                non_iid_vce && matches!(scalars.get("j"), Some(StataScalar::Missing(_)));
            if main_s_singular {
                if !endog_list.is_empty() {
                    post_c_statistic(
                        &mut scalars,
                        &mut macros,
                        ("estat", "estatp", "estatdf", "elist"),
                        None,
                        true,
                        &endog_list,
                    );
                }
                if !orthog_list.is_empty() {
                    post_c_statistic(
                        &mut scalars,
                        &mut macros,
                        ("cstat", "cstatp", "cstatdf", "clist"),
                        None,
                        true,
                        &orthog_list,
                    );
                }
            } else if let Some(PartialCData {
                y: y_c,
                x_cols: x_c_owned,
                z_cols: z_c_owned,
                z_names: z_c_names,
                en_map: en_c_map,
            }) = &partial_c_data
            {
                let ctx_p = CivCtx {
                    y: y_c,
                    w: &dw,
                    rw: &rw,
                    vce: &civ_vce,
                };
                let x_c_refs: Vec<&[f64]> = x_c_owned.iter().map(Vec::as_slice).collect();
                let z_c_refs: Vec<&[f64]> = z_c_owned.iter().map(Vec::as_slice).collect();
                if !endog_list.is_empty() {
                    let mut z_eff = z_c_refs.clone();
                    let mut all_present = true;
                    for name in &endog_list {
                        if let Some(col) = en_c_map.get(name) {
                            z_eff.push(col.as_slice());
                        } else {
                            all_present = false;
                            break;
                        }
                    }
                    let sub: Vec<usize> = (0..z_c_refs.len()).collect();
                    let res = if all_present {
                        civ_c_statistic(&ctx_p, &x_c_refs, &z_eff, &sub, of_endog.as_ref())
                    } else {
                        None
                    };
                    post_c_statistic(
                        &mut scalars,
                        &mut macros,
                        ("estat", "estatp", "estatdf", "elist"),
                        res,
                        main_s_singular,
                        &endog_list,
                    );
                }
                if !orthog_list.is_empty() {
                    let sub: Vec<usize> = (0..z_c_refs.len())
                        .filter(|&i| !orthog_list.contains(&z_c_names[i]))
                        .collect();
                    post_c_statistic(
                        &mut scalars,
                        &mut macros,
                        ("cstat", "cstatp", "cstatdf", "clist"),
                        civ_c_statistic(&ctx_p, &x_c_refs, &z_c_refs, &sub, kclass.as_ref()),
                        main_s_singular,
                        &orthog_list,
                    );
                }
            } else {
                if !endog_list.is_empty() {
                    let mut z_eff = z_cols.clone();
                    for name in &endog_list {
                        let j = endog_names_eff
                            .iter()
                            .position(|n| n == name)
                            .expect("validated");
                        z_eff.push(&endog_work[j]);
                    }
                    let sub: Vec<usize> = (0..z_cols.len()).collect();
                    post_c_statistic(
                        &mut scalars,
                        &mut macros,
                        ("estat", "estatp", "estatdf", "elist"),
                        civ_c_statistic(&ctx_civ, &x_cols, &z_eff, &sub, of_endog.as_ref()),
                        main_s_singular,
                        &endog_list,
                    );
                }
                if !orthog_list.is_empty() {
                    let sub: Vec<usize> = (0..z_cols.len())
                        .filter(|&i| !orthog_list.contains(&z_names[i]))
                        .collect();
                    post_c_statistic(
                        &mut scalars,
                        &mut macros,
                        ("cstat", "cstatp", "cstatdf", "clist"),
                        civ_c_statistic(&ctx_civ, &x_cols, &z_cols, &sub, kclass.as_ref()),
                        main_s_singular,
                        &orthog_list,
                    );
                }
            }
        }
    }

    // Under `has_absorb`, if an unpartialled pre-FE non-collinear column of `X` or `Z` is
    // absorbed by `absorb(...)`, the post-FE Gram matrix is singular -> leave `e(condxx)` /
    // `e(condzz)` missing (`.`) matching Stata `ivreghdfe`.
    if has_absorb {
        let mut n_x_pre = 0usize;
        let mut any_x_abs = false;
        for j in 0..ne_eff {
            n_x_pre += 1;
            if fr_res.status.get(nx_eff + j).copied().unwrap_or(0) != 0 {
                any_x_abs = true;
            }
        }
        for (j, name) in eff_exog_names.iter().enumerate() {
            if !pre_fe_exog_collin.get(j).copied().unwrap_or(false)
                && !applied_partial_macros.contains(name)
            {
                n_x_pre += 1;
                if fr_res.status.get(j).copied().unwrap_or(0) != 0 {
                    any_x_abs = true;
                }
            }
        }
        if n_x_pre >= 2 && any_x_abs {
            scalars.insert(
                "condxx".to_string(),
                StataScalar::Missing(StataMissing::Dot),
            );
        }
        let mut n_z_pre = 0usize;
        let mut any_z_abs = false;
        for j in 0..ni_eff {
            if !pre_fe_inst_collin.get(j).copied().unwrap_or(false) {
                n_z_pre += 1;
                if fr_res.status.get(nx_eff + ne_eff + j).copied().unwrap_or(0) != 0 {
                    any_z_abs = true;
                }
            }
        }
        for (j, name) in eff_exog_names.iter().enumerate() {
            if !pre_fe_exog_collin.get(j).copied().unwrap_or(false)
                && !applied_partial_macros.contains(name)
            {
                n_z_pre += 1;
                if fr_res.status.get(j).copied().unwrap_or(0) != 0 {
                    any_z_abs = true;
                }
            }
        }
        if n_z_pre >= 2 && any_z_abs {
            scalars.insert(
                "condzz".to_string(),
                StataScalar::Missing(StataMissing::Dot),
            );
        }
    }

    // Emit `e(cdev)` and `e(ccev)` (1 x K1, descending, `cdev[K1-1] == e(cd)`) whenever the
    // model has endogenous regressors and finite `e(cd)`, matching Stata `ivreg2` / `ivreghdfe`.
    if !no_endog && matches!(scalars.get("cd"), Some(StataScalar::Float(_))) {
        let n_zero_ev = n_joint_endog_dropped + n_fe_endog_absorbed;
        let (ccev_vals, cdev_vals): (Vec<f64>, Vec<f64>) = if let Some(cc) = fallback_ccev {
            let cd: Vec<f64> = cc
                .iter()
                .map(|&c| c / (1.0 - c).max(2.0 * f64::EPSILON))
                .collect();
            (cc, cd)
        } else if let (Some(cc_m), Some(cd_m)) = (fr_res.matrix("ccev"), fr_res.matrix("cdev")) {
            let mut cc: Vec<f64> = cc_m
                .data
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            let mut cd: Vec<f64> = cd_m
                .data
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            cc.extend(std::iter::repeat_n(0.0, n_zero_ev));
            cd.extend(std::iter::repeat_n(0.0, n_zero_ev));
            (cc, cd)
        } else if n_zero_ev > 0 {
            (vec![0.0; n_zero_ev], vec![0.0; n_zero_ev])
        } else {
            (Vec::new(), Vec::new())
        };
        if !ccev_vals.is_empty() && ccev_vals.len() == cdev_vals.len() {
            let m = ccev_vals.len();
            let rn = vec![(String::new(), "r1".to_string())];
            let cn: Vec<(String, String)> =
                (1..=m).map(|i| (String::new(), format!("c{i}"))).collect();
            extra_matrices.insert(
                "cdev".to_string(),
                StataMatrix::new(
                    1,
                    m,
                    rn.clone(),
                    cn.clone(),
                    cdev_vals.into_iter().map(f64_cell).collect(),
                ),
            );
            extra_matrices.insert(
                "ccev".to_string(),
                StataMatrix::new(1, m, rn, cn, ccev_vals.into_iter().map(f64_cell).collect()),
            );
        }
    }

    // Two-step efficient GMM (`gmm2s`): invert the final Step-1 optimal moment covariance `e(S)`
    // (failing closed with `r(506)` when `e(S)` is non-PD / rank-deficient) and recompute Step-2
    // `(b, V, e(W), rss, mss, r2*, rmse, ll, j/sargan, F, rankV)` on the final (post-FE,
    // post-partial) active design.
    let second_step = opt_gmm2s || kclass.is_some();
    if second_step {
        if let Some(estimator) = &kclass {
            // The instruments and the first fit must have the same columns. Only a plain duplicate is
            // in neither.
            let (status, n_x, n_e) = (&fr_res.status, eff_exog.len(), eff_endog.len());
            let of_z = (status.iter().skip(n_x + n_e)).chain(status.iter().take(n_x));
            let in_z = |slot| z_keep_slots.iter().any(|&(kept, _)| kept == slot);
            let mut endogenous = status.iter().skip(n_x).take(n_e);
            let absorbed = has_absorb
                && (endogenous.any(|&s| s != 0)
                    || of_z.enumerate().any(|(slot, &s)| in_z(slot) != (s == 0))
                    || gmm_partial_data.is_some() && status.iter().any(|&s| s != 0));
            if split_single_fw_row || absorbed {
                return Err(SessionError::not_implemented(format!(
                    "{cmd_name} with {} and absorbed variables or a single row",
                    estimator.option()
                )));
            }
        }
        let l = extra_matrices.get("S").map_or(0, |s| s.rows);
        let step = second_step_design(
            &mut fr_session,
            &ctx,
            &fr_res,
            &sample,
            &solver_map,
            has_absorb,
            split_single_fw_row,
            report_constant && cons_kept,
            cons_combined_idx,
            tol,
            maxiter,
            &y_solver,
            &eff_exog,
            &eff_endog,
            inst_for_solver.as_deref().unwrap_or(&eff_inst),
            &z_keep_slots,
            gmm_partial_data.as_ref(),
            l,
        )?;
        if let Some(estimator) = &kclass {
            let lags = match (&declared, &ts_info, opt_bw) {
                (Some(declared), Some((tvar, _, delta)), Some(Bandwidth::Fixed(bw))) => {
                    let rows: Vec<usize> = (solver_map.solver_to_kept().iter())
                        .map(|&kept| sample.kept_rows()[kept])
                        .collect();
                    let times = kernel_factors(session.dataset(), declared, tvar, &rows).0;
                    let kernel = opt_kernel.unwrap_or(Kernel::Bartlett);
                    let keys = rows.iter().map(|&row| declared.keys[row]).collect();
                    Some(Lags::new(kernel, bw, &times, *delta, keys, declared.period))
                }
                _ => None,
            };
            let vce = KClassVce {
                robust: opt_robust,
                clusters: fr_session.clusters(),
                row_order: fr_session.absorber().row_order(),
                frequencies: sample.weight_kind() == Some(WeightKind::Frequency),
                lags,
                psd: opt_psd,
                threads,
            };
            estimator.apply(
                &step,
                &vce,
                effective_small,
                &mut b_full,
                &mut v_full,
                &mut scalars,
                &mut macros,
                &mut extra_matrices,
            )?;
        } else {
            apply_ivreg2_gmm2s(
                &step,
                effective_small,
                &mut b_full,
                &mut v_full,
                &mut scalars,
                &mut macros,
                &mut extra_matrices,
            )?;
        }
    }

    // Save residual variable (`_reghdfe_resid` / `resid(name)`) FIRST, then recovered FE
    // variables (`savefe` / `fe1=firm`), matching Stata `ivreghdfe 1.1.4`'s exact dataset column order.
    if resid_var.is_some() || want_any_fe {
        if second_step {
            let n_s = solver_map.n_solver();
            let mut u_raw = if let Some(ref pd) = gmm_partial_data {
                let mut u = pd.y.clone();
                for (pos, col) in &pd.x_cols {
                    let bj = b_full[*pos];
                    for (ui, &xi) in u.iter_mut().zip(col) {
                        *ui -= bj * xi;
                    }
                }
                u
            } else {
                let mut u = y_solver.clone();
                for &(ci, ref col) in &eff_endog {
                    let bj = b_full[ci];
                    for (ui, &xi) in u.iter_mut().zip(col) {
                        *ui -= bj * xi;
                    }
                }
                for &(ci, ref col) in &eff_exog {
                    let bj = b_full[ci];
                    for (ui, &xi) in u.iter_mut().zip(col) {
                        *ui -= bj * xi;
                    }
                }
                if let Some(ci) = cons_combined_idx {
                    let b0 = b_full[ci];
                    for ui in &mut u {
                        *ui -= b0;
                    }
                }
                u
            };
            if has_absorb {
                let mut split_u = Vec::new();
                let u_slice: &[f64] = if split_single_fw_row {
                    split_u.push(u_raw[0]);
                    split_u.push(u_raw[0]);
                    &split_u
                } else {
                    &u_raw
                };
                let rows_u = fr_session
                    .gather(&[u_slice], &ctx)
                    .map_err(map_fixreg_error)?;
                let ols_spec = Spec {
                    tol,
                    maxiter,
                    dof: DofOptions::default(),
                    noconstant: true,
                    want_resid: resid_var.is_some(),
                    want_d: false,
                    want_fe: want_any_fe,
                    want_groupvar: false,
                    iv: IvOptions::default(),
                };
                let ols_layout = Layout {
                    nx: 0,
                    nendog: 0,
                    ninst: 0,
                };
                let gmm_fe_res = fr_session
                    .ols(rows_u, &ols_layout, &ols_spec, &ctx)
                    .map_err(map_fixreg_error)?;
                write_iv_resid_and_fe(
                    session,
                    &gmm_fe_res,
                    resid_var.as_deref(),
                    want_any_fe,
                    &absorb_terms,
                    split_single_fw_row,
                    &solver_map,
                    n_obs,
                )?;
            } else if let Some(rv) = &resid_var {
                if u_raw.len() > n_s {
                    u_raw.truncate(n_s);
                }
                write_solver_double_var(session, rv, "Residuals", &solver_map, &u_raw, n_obs)?;
            }
        } else {
            write_iv_resid_and_fe(
                session,
                &fr_res,
                resid_var.as_deref(),
                want_any_fe,
                &absorb_terms,
                split_single_fw_row,
                &solver_map,
                n_obs,
            )?;
        }
    }

    let stripes = canonicalize_eb_stripes(combined_spec.stripes());
    let result_title = match &kclass {
        Some(estimator) => estimator.title(),
        None if opt_gmm2s => "2-Step GMM estimation",
        None => "IV (2SLS) estimation",
    };
    let result = EstimationResult {
        cmd: cmd_name.to_string(),
        depvar,
        title: result_title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: solver_map.esample_mask(),
        design: combined_spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: effective_small,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };

    for name in &dropped_first {
        crate::estimation::estimates::drop_named_results(session, name);
    }
    for (name, store) in first_slots {
        if save_first_has_esample {
            crate::estimation::estimates::store_named_results(
                session,
                &name,
                store,
                None,
                solver_map.esample_mask(),
            )?;
        } else {
            crate::estimation::estimates::drop_named_results(session, &name);
            session.store_estimate_slot(StoredEstimateSlot {
                name,
                e_returns: store,
                estimation: None,
                sample_var: None,
            });
        }
    }
    result.publish_to_session_at_level(session, level)
}

/// Split `[exog...] (endog = inst) [exog...]` into `(exog, endog, inst, has_iv_paren)`.
fn split_iv_clauses(raw: &str) -> Result<(String, String, String, bool), SessionError> {
    let mut exog_parts: Vec<String> = Vec::new();
    let mut endog_parts: Vec<String> = Vec::new();
    let mut inst_parts: Vec<String> = Vec::new();
    let mut has_iv_paren = false;

    let mut depth = 0usize;
    let mut outside_start = 0usize;
    let mut paren_start = 0usize;
    // Depth inside an operator group glued to the token before it (`c.(w d)`, `i.(a b)`,
    // `ib(2).g`, `L(1/2).x`): part of a regressor, not an `(endog = inst)` clause.
    let mut group_depth = 0usize;
    let mut prev: Option<char> = None;

    for (idx, ch) in raw.char_indices() {
        let glued = prev.is_some_and(|p| !p.is_whitespace() && p != '(' && p != '=');
        prev = Some(ch);
        if group_depth > 0 || (depth == 0 && ch == '(' && glued) {
            match ch {
                '(' => group_depth += 1,
                ')' => group_depth -= 1,
                _ => {}
            }
            continue;
        }
        match ch {
            '(' => {
                if depth == 0 {
                    let piece = raw[outside_start..idx].trim();
                    if !piece.is_empty() {
                        exog_parts.push(piece.to_string());
                    }
                    paren_start = idx + 1;
                }
                depth += 1;
            }
            ')' => {
                if depth == 0 {
                    return Err(SessionError::syntax(
                        "unmatched closing parenthesis in IV specification",
                    ));
                }
                depth -= 1;
                if depth == 0 {
                    let inside = raw[paren_start..idx].trim();
                    let Some((lhs, rhs)) = inside.split_once('=') else {
                        return Err(SessionError::syntax(
                            "expected `=` inside `(endog = instruments)` clause",
                        ));
                    };
                    if rhs.contains('=') {
                        return Err(SessionError::syntax(
                            "multiple `=` inside `(endog = instruments)` clause",
                        ));
                    }
                    let lhs_t = lhs.trim();
                    let rhs_t = rhs.trim();
                    if rhs_t.is_empty() {
                        return Err(SessionError::syntax(
                            "expected excluded instrument(s) after `=`",
                        ));
                    }
                    has_iv_paren = true;
                    if !lhs_t.is_empty() {
                        endog_parts.push(lhs_t.to_string());
                    }
                    inst_parts.push(rhs_t.to_string());
                    outside_start = idx + 1;
                }
            }
            _ => {}
        }
    }

    if depth != 0 {
        return Err(SessionError::syntax(
            "unclosed parenthesis in `(endog = instruments)` clause",
        ));
    }

    let trailing = raw[outside_start..].trim();
    if !trailing.is_empty() {
        exog_parts.push(trailing.to_string());
    }

    Ok((
        exog_parts.join(" "),
        endog_parts.join(" "),
        inst_parts.join(" "),
        has_iv_paren,
    ))
}

struct GmmPartialData {
    y: Vec<f64>,
    x_cols: Vec<(usize, Vec<f64>)>,
    /// The endogenous ones come first in `x_cols`.
    n_endog: usize,
    z_cols: Vec<Vec<f64>>,
    z_slots_total: usize,
    df_den: f64,
}

/// Scale-invariant strict Cholesky inverse of a symmetric positive-definite `n x n` matrix.
/// Returns `None` if any diagonal is non-positive/non-finite or the scaled correlation matrix
/// fails Cholesky (rank-deficient or indefinite), matching `ivreg2, gmm2s`'s `r(506)` guard.
fn cholesky_inv_scaled_strict(a: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let mut sd = vec![0.0f64; n];
    for i in 0..n {
        let d = a[i * n + i];
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        sd[i] = d.sqrt();
    }
    let mut r = vec![0.0f64; n * n];
    for i in 0..n {
        r[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let v = 0.5 * (a[i * n + j] + a[j * n + i]) / (sd[i] * sd[j]);
            if !v.is_finite() {
                return None;
            }
            r[i * n + j] = v;
            r[j * n + i] = v;
        }
    }
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = r[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !s.is_finite() || s <= 1e-12 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    let mut linv = vec![0.0f64; n * n];
    for i in 0..n {
        linv[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut s = 0.0f64;
            for k in j..i {
                s += l[i * n + k] * linv[k * n + j];
            }
            linv[i * n + j] = -s / l[i * n + i];
        }
    }
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0f64;
            for k in j..n {
                s += linv[k * n + i] * linv[k * n + j];
            }
            let val = s / (sd[i] * sd[j]);
            if !val.is_finite() {
                return None;
            }
            inv[i * n + j] = val;
            inv[j * n + i] = val;
        }
    }
    Some(inv)
}

#[allow(clippy::too_many_arguments)]
fn write_iv_resid_and_fe(
    session: &mut StataSession,
    res: &fixreg_core::api::EstResult,
    resid_var: Option<&str>,
    want_any_fe: bool,
    absorb_terms: &[ParsedAbsorbTerm],
    split_single_fw_row: bool,
    solver_map: &crate::estimation::sample::SolverSampleMap,
    n_obs: usize,
) -> Result<(), SessionError> {
    if let Some(rv) = resid_var {
        let resid_vals = res.resid.as_deref().ok_or_else(|| {
            SessionError::runtime(198, "fixreg-core did not return requested residuals")
        })?;
        let resid_slice = if split_single_fw_row {
            &resid_vals[..1]
        } else {
            resid_vals
        };
        write_solver_double_var(session, rv, "Residuals", solver_map, resid_slice, n_obs)?;
    }
    if want_any_fe {
        let mut fe_iter = res.fe.iter();
        for term in absorb_terms {
            let Some(base_name) = &term.save_name else {
                continue;
            };
            if term.intercept {
                let fe_vals = fe_iter.next().ok_or_else(|| {
                    SessionError::runtime(
                        198,
                        "fixreg-core returned fewer FE vectors than expected",
                    )
                })?;
                let label = format!("[FE] 1.{}", term.raw_expr);
                write_solver_double_var(session, base_name, &label, solver_map, fe_vals, n_obs)?;
            }
            for (s_idx, sv) in term.slope_vars.iter().enumerate() {
                let fe_vals = fe_iter.next().ok_or_else(|| {
                    SessionError::runtime(198, "fixreg-core returned fewer FE slope vectors")
                })?;
                let vname = if !term.intercept && term.slope_vars.len() == 1 {
                    base_name.clone()
                } else {
                    format!("{base_name}_slope{}", s_idx + 1)
                };
                let label = format!("[FE] 1.{}#c.{sv}", term.factor_vars.join("#"));
                write_solver_double_var(session, &vname, &label, solver_map, fe_vals, n_obs)?;
            }
        }
    }
    Ok(())
}

/// The model on which a second step works, over the solver rows: after the fixed effects and
/// `partial()`, without omitted columns, and with the instruments in the order of `e(S)`.
struct SecondStep {
    y: Vec<f64>,
    /// Every regressor with its place in `e(b)`, the endogenous ones first.
    x: Vec<(usize, Vec<f64>)>,
    n_endog: usize,
    x_is_cons: Vec<bool>,
    z: Vec<Vec<f64>>,
    /// The weights, of which aweights and pweights add up to the number of rows.
    w: Vec<f64>,
    /// The sum of `w`.
    sw: f64,
    df_den: f64,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn second_step_design(
    fr_session: &mut FrSession,
    ctx: &fixreg_core::api::Ctx<'_>,
    fr_res: &fixreg_core::api::EstResult,
    sample: &crate::estimation::sample::SampleIndexMap,
    solver_map: &crate::estimation::sample::SolverSampleMap,
    has_absorb: bool,
    split_single_fw_row: bool,
    has_cons: bool,
    cons_combined_idx: Option<usize>,
    tol: f64,
    maxiter: usize,
    y_solver: &[f64],
    eff_exog: &[(usize, Vec<f64>)],
    eff_endog: &[(usize, Vec<f64>)],
    eff_inst: &[Vec<f64>],
    z_keep_slots: &[(usize, String)],
    partial_data: Option<&GmmPartialData>,
    l: usize,
) -> Result<SecondStep, SessionError> {
    let n_s = solver_map.n_solver();
    let w_solver: Option<Vec<f64>> = sample.weights().map(|ws| {
        solver_map
            .solver_to_kept()
            .iter()
            .map(|&ki| ws[ki])
            .collect()
    });
    let dw: Vec<f64> = match (sample.weight_kind(), w_solver) {
        (Some(WeightKind::Frequency | WeightKind::Importance), Some(w)) => w,
        (Some(_), Some(w)) => {
            let total: f64 = w.iter().sum();
            w.iter().map(|v| v * n_s as f64 / total).collect()
        }
        _ => vec![1.0; n_s],
    };
    let sw: f64 = dw.iter().sum();
    if !sw.is_finite() || sw <= 0.0 {
        return Err(SessionError::runtime(506, "matrix not positive definite"));
    }

    // Assemble active post-FE / post-partial `(y_act, x_act, z_act)` matching `e(S)` column order.
    let nx_eff = eff_exog.len();
    let ne_eff = eff_endog.len();
    let ni_eff = eff_inst.len();
    let (y, x, n_endog, x_is_cons, z, df_den) = if let Some(pd) = partial_data {
        if pd.z_slots_total != l || pd.z_cols.len() != l {
            return Err(SessionError::runtime(506, "matrix not positive definite"));
        }
        let is_c = vec![false; pd.x_cols.len()];
        (
            pd.y.clone(),
            pd.x_cols.clone(),
            pd.n_endog,
            is_c,
            pd.z_cols.clone(),
            pd.df_den,
        )
    } else {
        if z_keep_slots.len() != l {
            return Err(SessionError::runtime(506, "matrix not positive definite"));
        }
        let (y_w, ex_w, en_w, in_w) = if has_absorb && !split_single_fw_row {
            let r_dm = 1 + nx_eff + ne_eff + ni_eff;
            let mut slices: Vec<&[f64]> = Vec::with_capacity(r_dm);
            slices.push(y_solver);
            for (_, c) in eff_exog {
                slices.push(c.as_slice());
            }
            for (_, c) in eff_endog {
                slices.push(c.as_slice());
            }
            for c in eff_inst {
                slices.push(c.as_slice());
            }
            let mut rows = fr_session.gather(&slices, ctx).map_err(map_fixreg_error)?;
            let solve_opts = fixreg_core::absorber::SolveOpts {
                tol,
                maxiter,
                want_coefs: false,
            };
            fixreg_core::par::with_pool(1, |pool| {
                fr_session
                    .absorber_mut()
                    .residualize(&mut rows, r_dm, &solve_opts, None, pool, ctx)
            })
            .map_err(map_fixreg_error)?
            .map_err(map_fixreg_error)?;
            let row_order = fr_session.absorber().row_order();
            let mut y_dm = vec![0.0f64; n_s];
            let mut ex_dm = vec![vec![0.0f64; n_s]; nx_eff];
            let mut en_dm = vec![vec![0.0f64; n_s]; ne_eff];
            let mut in_dm = vec![vec![0.0f64; n_s]; ni_eff];
            for i in 0..n_s {
                let dst = row_order[i] as usize;
                let row = &rows[i * r_dm..(i + 1) * r_dm];
                y_dm[dst] = row[0];
                for j in 0..nx_eff {
                    ex_dm[j][dst] = row[1 + j];
                }
                for j in 0..ne_eff {
                    en_dm[j][dst] = row[1 + nx_eff + j];
                }
                for j in 0..ni_eff {
                    in_dm[j][dst] = row[1 + nx_eff + ne_eff + j];
                }
            }
            (y_dm, ex_dm, en_dm, in_dm)
        } else {
            (
                y_solver.to_vec(),
                eff_exog.iter().map(|(_, c)| c.clone()).collect(),
                eff_endog.iter().map(|(_, c)| c.clone()).collect(),
                eff_inst.to_vec(),
            )
        };

        let mut x_list: Vec<(usize, Vec<f64>)> = Vec::new();
        let mut is_c: Vec<bool> = Vec::new();
        for (j, &(ci, _)) in eff_endog.iter().enumerate() {
            if fr_res.status.get(nx_eff + j).copied().unwrap_or(0) == 0 {
                x_list.push((ci, en_w[j].clone()));
                is_c.push(false);
            }
        }
        let n_endog = x_list.len();
        for (j, &(ci, _)) in eff_exog.iter().enumerate() {
            if fr_res.status.get(j).copied().unwrap_or(0) == 0 {
                x_list.push((ci, ex_w[j].clone()));
                is_c.push(false);
            }
        }
        if has_cons && let Some(ci) = cons_combined_idx {
            x_list.push((ci, vec![1.0; n_s]));
            is_c.push(true);
        }

        let mut z_list: Vec<Vec<f64>> = Vec::with_capacity(l);
        for &(slot, _) in z_keep_slots {
            if slot < ni_eff {
                z_list.push(in_w[slot].clone());
            } else if slot < ni_eff + nx_eff {
                z_list.push(ex_w[slot - ni_eff].clone());
            } else {
                z_list.push(vec![1.0; n_s]);
            }
        }
        let sdof = fr_res.scalar("sdofminus").unwrap_or(0.0);
        let den = sw - (x_list.len() as f64) - sdof;
        (y_w, x_list, n_endog, is_c, z_list, den)
    };

    if x.is_empty() {
        return Err(SessionError::runtime(506, "matrix not positive definite"));
    }
    Ok(SecondStep {
        y,
        x,
        n_endog,
        x_is_cons,
        z,
        w: dw,
        sw,
        df_den,
    })
}

/// What a second step estimates, for the columns of [`SecondStep`].
struct SecondStepFit {
    b: Vec<f64>,
    v: Vec<f64>,
    rank_v: usize,
    /// The factor of `small` on the variance.
    small_factor: f64,
    /// Hansen's J or Sargan's statistic, if `S` has an inverse.
    j: Option<f64>,
}

fn float_scalar(scalars: &BTreeMap<String, StataScalar>, name: &str) -> Option<f64> {
    match scalars.get(name) {
        Some(StataScalar::Float(value)) => Some(*value),
        _ => None,
    }
}

fn set_sc(scalars: &mut BTreeMap<String, StataScalar>, name: &str, value: f64) {
    let value = match value.is_finite() {
        true => StataScalar::from_f64(value),
        false => StataScalar::Missing(StataMissing::Dot),
    };
    scalars.insert(name.into(), value);
}

impl SecondStep {
    fn small_factor(
        &self,
        scalars: &BTreeMap<String, StataScalar>,
        effective_small: bool,
    ) -> Result<f64, SessionError> {
        let (sw, df_den) = (self.sw, self.df_den);
        match float_scalar(scalars, "N_clust") {
            _ if df_den <= 1e-9 && effective_small => {
                Err(SessionError::runtime(504, "matrix has missing values"))
            }
            _ if df_den <= 1e-9 => Ok(0.0),
            None => Ok(sw / df_den),
            Some(g) if g > 1.0 && sw > 1.0 => Ok((g / (g - 1.0)) * ((sw - 1.0) / df_den)),
            Some(_) => Ok(0.0),
        }
    }

    /// Store `fit` with the statistics that follow from it and its residuals `u2`.
    #[allow(clippy::too_many_arguments)]
    fn store(
        &self,
        fit: &SecondStepFit,
        u2: &[f64],
        effective_small: bool,
        invert: fn(&[f64], usize) -> (Vec<f64>, usize),
        b_full: &mut [f64],
        v_full: &mut [f64],
        scalars: &mut BTreeMap<String, StataScalar>,
    ) {
        let (x, x_is_cons, dw) = (&self.x, &self.x_is_cons, &self.w);
        let (sw, df_den, k_act) = (self.sw, self.df_den, x.len());
        // Embed active `(fit.b, fit.v)` back into `(b_full, v_full)`.
        let n_b = b_full.len();
        b_full.fill(0.0);
        v_full.fill(0.0);
        for (ai, &(ci, _)) in x.iter().enumerate() {
            b_full[ci] = fit.b[ai];
            for (aj, &(cj, _)) in x.iter().enumerate() {
                v_full[ci * n_b + cj] = fit.v[ai * k_act + aj];
            }
        }

        let rss: f64 = u2.iter().zip(dw).map(|(&u, &w)| w * u * u).sum();
        let yy = float_scalar(scalars, "yy").unwrap_or(f64::NAN);
        let yyc = float_scalar(scalars, "yyc").unwrap_or(f64::NAN);
        let cons_flag = float_scalar(scalars, "cons").unwrap_or(0.0);
        let use_centered = cons_flag >= 0.5;
        let tss_main = if use_centered { yyc } else { yy };
        let r2u = if yy > 0.0 { 1.0 - rss / yy } else { f64::NAN };
        let r2c = if yyc > 0.0 { 1.0 - rss / yyc } else { f64::NAN };
        let r2 = if use_centered { r2c } else { r2u };
        let mss = tss_main - rss;
        let df_num = sw - cons_flag;
        let r2_a = if df_den > 1e-9 && r2.is_finite() {
            1.0 - (1.0 - r2) * (df_num / df_den)
        } else {
            f64::NAN
        };
        let rmse = match effective_small {
            true if df_den <= 1e-9 => f64::NAN,
            true => (rss / df_den).sqrt(),
            false => (rss / sw).sqrt(),
        };
        let ll = if rss > 0.0 && sw > 0.0 {
            -0.5 * sw * ((2.0 * std::f64::consts::PI * rss / sw).ln() + 1.0)
        } else {
            f64::NAN
        };

        set_sc(scalars, "rss", rss);
        set_sc(scalars, "mss", mss);
        set_sc(scalars, "rmse", rmse);
        set_sc(scalars, "r2", r2);
        set_sc(scalars, "r2_a", r2_a);
        if scalars.contains_key("r2u") {
            set_sc(scalars, "r2u", r2u);
        }
        if scalars.contains_key("r2c") {
            set_sc(scalars, "r2c", r2c);
        }
        if ll.is_finite() {
            set_sc(scalars, "ll", ll);
        }

        let jdf = float_scalar(scalars, "jdf").unwrap_or(0.0);
        let j_val = fit.j.unwrap_or(f64::NAN);
        set_sc(scalars, "j", j_val);
        let jp = (ChiSquared::new(jdf).ok())
            .filter(|_| jdf > 0.0 && j_val.is_finite())
            .map(|d| d.sf(j_val.max(0.0)));
        if let Some(p) = jp {
            set_sc(scalars, "jp", p);
        } else {
            scalars.remove("jp");
        }
        if scalars.contains_key("sargan") {
            set_sc(scalars, "sargan", j_val);
            if let Some(p) = jp {
                set_sc(scalars, "sarganp", p);
            } else {
                scalars.remove("sarganp");
            }
        }

        // Recompute model F / Fp and rankV.
        set_sc(scalars, "rankV", fit.rank_v as f64);
        let slope_idx: Vec<usize> = (0..k_act).filter(|&a| !x_is_cons[a]).collect();
        if !slope_idx.is_empty() {
            let ks = slope_idx.len();
            let df1 = ks as f64;
            let fdf2 = float_scalar(scalars, "Fdf2").unwrap_or(df_den.max(0.0));
            let mut v_sub = vec![0.0f64; ks * ks];
            for (ri, &a) in slope_idx.iter().enumerate() {
                for (ci, &b) in slope_idx.iter().enumerate() {
                    v_sub[ri * ks + ci] = fit.v[a * k_act + b];
                }
            }
            let (v_sub_inv, r_sub) = invert(&v_sub, ks);
            let mut wald = 0.0f64;
            for (ri, &a) in slope_idx.iter().enumerate() {
                for (ci, &b) in slope_idx.iter().enumerate() {
                    wald += fit.b[a] * v_sub_inv[ri * ks + ci] * fit.b[b];
                }
            }
            let f_val = match effective_small {
                _ if r_sub == 0 || df_den <= 1e-9 => f64::NAN,
                true => wald / df1,
                // One cluster has the factor 0, and Stata shows 0.
                false if fit.small_factor == 0.0 => 0.0,
                false => wald / df1 / fit.small_factor,
            };
            set_sc(scalars, "F", f_val);
            set_sc(scalars, "Fp", civ_ftail(df1, fdf2, f_val));
        }
    }
}

/// Two-step efficient GMM: with the inverse of the `e(S)` of the 2SLS fit, or r(506) without one.
fn apply_ivreg2_gmm2s(
    step: &SecondStep,
    effective_small: bool,
    b_full: &mut [f64],
    v_full: &mut [f64],
    scalars: &mut BTreeMap<String, StataScalar>,
    macros: &mut BTreeMap<String, String>,
    extra_matrices: &mut BTreeMap<String, StataMatrix>,
) -> Result<(), SessionError> {
    let s_mat = extra_matrices
        .get("S")
        .ok_or_else(|| SessionError::runtime(506, "matrix not positive definite"))?
        .clone();
    let l = s_mat.rows;
    if l == 0 || s_mat.cols != l {
        return Err(SessionError::runtime(506, "matrix not positive definite"));
    }
    let mut s_vals = vec![0.0f64; l * l];
    for (dst, cell) in s_vals.iter_mut().zip(&s_mat.values) {
        match *cell {
            MatrixCell::Finite(v) => *dst = v,
            _ => return Err(SessionError::runtime(506, "matrix not positive definite")),
        }
    }
    let w_vals = cholesky_inv_scaled_strict(&s_vals, l)
        .ok_or_else(|| SessionError::runtime(506, "matrix not positive definite"))?;

    let SecondStep {
        x: x_act,
        z: z_act,
        w: dw,
        sw,
        ..
    } = step;
    let (sw, n_s) = (*sw, dw.len());
    let k_act = x_act.len();

    // Q_xz = (X' W_obs Z) / N  (k_act x l),  Q_zy = (Z' W_obs y) / N  (l).
    let mut q_xz = vec![0.0f64; k_act * l];
    for a in 0..k_act {
        let xa = &x_act[a].1;
        for b in 0..l {
            let zb = &z_act[b];
            let mut s = 0.0f64;
            for i in 0..n_s {
                s += dw[i] * xa[i] * zb[i];
            }
            q_xz[a * l + b] = s / sw;
        }
    }
    let mut q_zy = vec![0.0f64; l];
    for b in 0..l {
        let zb = &z_act[b];
        let mut s = 0.0f64;
        for i in 0..n_s {
            s += dw[i] * zb[i] * step.y[i];
        }
        q_zy[b] = s / sw;
    }

    // qw = Q_xz * W (k_act x l),  A = Q_xz * W * Q_xz' (k_act x k_act).
    let mut qw = vec![0.0f64; k_act * l];
    for a in 0..k_act {
        for c in 0..l {
            let mut s = 0.0f64;
            for b in 0..l {
                s += q_xz[a * l + b] * w_vals[b * l + c];
            }
            qw[a * l + c] = s;
        }
    }
    let mut a_mat = vec![0.0f64; k_act * k_act];
    for i in 0..k_act {
        for j in i..k_act {
            let mut s = 0.0f64;
            for c in 0..l {
                s += qw[i * l + c] * q_xz[j * l + c];
            }
            a_mat[i * k_act + j] = s;
            a_mat[j * k_act + i] = s;
        }
    }
    let (a_inv, rank_a) = stata_invsym_scaled(&a_mat, k_act);
    if rank_a < k_act {
        return Err(SessionError::runtime(506, "matrix not positive definite"));
    }

    let mut rhs = vec![0.0f64; k_act];
    for a in 0..k_act {
        let mut s = 0.0f64;
        for c in 0..l {
            s += qw[a * l + c] * q_zy[c];
        }
        rhs[a] = s;
    }
    let mut b_act = vec![0.0f64; k_act];
    for i in 0..k_act {
        let mut s = 0.0f64;
        for j in 0..k_act {
            s += a_inv[i * k_act + j] * rhs[j];
        }
        b_act[i] = s;
    }

    let small_mult = step.small_factor(scalars, effective_small)?;
    let v_mult = if effective_small { small_mult } else { 1.0 };
    let v_act: Vec<f64> = a_inv.iter().map(|&v| v * v_mult / sw).collect();

    // Update `e(W)` to `S^{-1}` with exact matching stripes.
    extra_matrices.insert(
        "W".to_string(),
        StataMatrix::new(
            l,
            l,
            s_mat.row_stripes.clone(),
            s_mat.col_stripes.clone(),
            w_vals.iter().copied().map(f64_cell).collect(),
        ),
    );

    let x_cols: Vec<&[f64]> = x_act.iter().map(|(_, col)| col.as_slice()).collect();
    let u2 = kclass::residuals(&step.y, &x_cols, &b_act);
    // Hansen's J.
    let jdf = float_scalar(scalars, "jdf").unwrap_or(0.0);
    let mut g2 = vec![0.0f64; l];
    for b in 0..l {
        let zb = &z_act[b];
        let mut s = 0.0f64;
        for i in 0..n_s {
            s += dw[i] * zb[i] * u2[i];
        }
        g2[b] = s / sw;
    }
    let j_val = if jdf <= 0.0 {
        0.0
    } else {
        let mut q = 0.0f64;
        for i in 0..l {
            for j in 0..l {
                q += g2[i] * w_vals[i * l + j] * g2[j];
            }
        }
        (sw * q).max(0.0)
    };
    let fit = SecondStepFit {
        b: b_act,
        v: v_act,
        rank_v: rank_a,
        small_factor: small_mult,
        j: Some(j_val),
    };
    step.store(
        &fit,
        &u2,
        effective_small,
        stata_invsym_scaled,
        b_full,
        v_full,
        scalars,
    );
    macros.insert("model".to_string(), "gmm2s".to_string());
    macros.insert("title".to_string(), "2-Step GMM estimation".to_string());
    Ok(())
}

// =============================================================================================
// Unified Stata `fvexpand` + `ivreg2`/`ivreghdfe` factor/paren/base/omission/dedup engine
// =============================================================================================

/// Explicit mark on a single-level factor atom (`1.g`, `1b.g`, `1o.g`, `1bn.g`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SingleMark {
    Plain,
    Base,
    Omitted,
    BaseNone,
}

/// Raw parsed atom retaining `#bn.` and `ib#.` distinctions lost by `factor::FactorAtom`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RawAtom {
    Continuous {
        var: String,
        omitted: bool,
    },
    Factor {
        var: String,
        base: BaseSpec,
        omitted: bool,
        omitted_levels: Vec<i64>,
    },
    SingleLevel {
        var: String,
        level: i64,
        mark: SingleMark,
    },
}

impl RawAtom {
    fn var_name(&self) -> &str {
        match self {
            Self::Continuous { var, .. }
            | Self::Factor { var, .. }
            | Self::SingleLevel { var, .. } => var,
        }
    }

    const fn is_factor(&self) -> bool {
        !matches!(self, Self::Continuous { .. })
    }
}

/// Factor level tag emitted by `fvexpand` (distinguishing `0bno.k` from `0o.k`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FvLevelTag {
    Normal,
    Base,
    BaseNone,
    BaseNoneOmitted,
    Omitted,
}

/// One component of a concrete column emitted by `fvexpand`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum FvExpandedAtom {
    Continuous {
        var: String,
        omitted: bool,
    },
    FactorLevel {
        var: String,
        level: i64,
        tag: FvLevelTag,
    },
}

/// One concrete expanded column emitted by `fvexpand`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FvExpandedCol {
    /// True for a plain continuous main effect (`x`, `o.x`, `L.x`, `oL.x`).
    plain: bool,
    atoms: Vec<FvExpandedAtom>,
    is_base: bool,
    is_empty: bool,
    is_omitted: bool,
    stripe: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum IvCellKey {
    Plain(String),
    Cell {
        factors: BTreeMap<String, i64>,
        conts: BTreeMap<String, usize>,
    },
}

/// Ordered cell identity for cross-list `ivreg2` deduplication (`e(dups)`):
/// `c.u#c.r` vs `c.r#c.u` and `1.g#1.h` vs `1.h#1.g` stay distinct (dropped via `e(collin)`),
/// while `1.g#c.r` and `c.r#1.g` both expand to `1.g#c.r` (factors before continuous) and dedupe.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum IvOrderedCellKey {
    Plain(String),
    Cell {
        factors: Vec<(String, i64)>,
        conts: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct IvTermGroupSig {
    factors: BTreeSet<String>,
    conts: BTreeMap<String, usize>,
}

impl FvExpandedCol {
    fn format_stripe(atoms: &[FvExpandedAtom], is_omitted: bool) -> String {
        if atoms.len() == 1 {
            match &atoms[0] {
                FvExpandedAtom::Continuous { var, omitted } => {
                    if *omitted || is_omitted {
                        omitted_term_name(var)
                    } else {
                        var.clone()
                    }
                }
                FvExpandedAtom::FactorLevel { var, level, tag } => match tag {
                    FvLevelTag::Base => format!("{level}b.{var}"),
                    FvLevelTag::BaseNone => {
                        if is_omitted {
                            format!("{level}bno.{var}")
                        } else {
                            format!("{level}bn.{var}")
                        }
                    }
                    FvLevelTag::BaseNoneOmitted => format!("{level}bno.{var}"),
                    FvLevelTag::Omitted => format!("{level}o.{var}"),
                    FvLevelTag::Normal => {
                        if is_omitted {
                            format!("{level}o.{var}")
                        } else {
                            format!("{level}.{var}")
                        }
                    }
                },
            }
        } else {
            let parts: Vec<String> = atoms
                .iter()
                .map(|a| match a {
                    FvExpandedAtom::Continuous { var, omitted } => {
                        if *omitted || is_omitted {
                            prefix_op("co", var)
                        } else {
                            prefix_op("c", var)
                        }
                    }
                    FvExpandedAtom::FactorLevel { var, level, tag } => match tag {
                        FvLevelTag::Base => format!("{level}b.{var}"),
                        FvLevelTag::BaseNone => {
                            if is_omitted {
                                format!("{level}bno.{var}")
                            } else {
                                format!("{level}bn.{var}")
                            }
                        }
                        FvLevelTag::BaseNoneOmitted => format!("{level}bno.{var}"),
                        FvLevelTag::Omitted => format!("{level}o.{var}"),
                        FvLevelTag::Normal => {
                            if is_omitted {
                                format!("{level}o.{var}")
                            } else {
                                format!("{level}.{var}")
                            }
                        }
                    },
                })
                .collect();
            parts.join("#")
        }
    }

    fn new(
        plain: bool,
        atoms: Vec<FvExpandedAtom>,
        is_base: bool,
        is_empty: bool,
        is_omitted: bool,
    ) -> Self {
        let stripe = Self::format_stripe(&atoms, is_omitted);
        Self {
            plain,
            atoms,
            is_base,
            is_empty,
            is_omitted,
            stripe,
        }
    }

    fn mark_omitted(&mut self) {
        self.is_omitted = true;
        for atom in &mut self.atoms {
            match atom {
                FvExpandedAtom::Continuous { omitted, .. } => *omitted = true,
                FvExpandedAtom::FactorLevel { tag, .. } => match *tag {
                    FvLevelTag::Normal => *tag = FvLevelTag::Omitted,
                    FvLevelTag::BaseNone => *tag = FvLevelTag::BaseNoneOmitted,
                    FvLevelTag::Base | FvLevelTag::BaseNoneOmitted | FvLevelTag::Omitted => {}
                },
            }
        }
        self.stripe = Self::format_stripe(&self.atoms, true);
    }

    fn set_plain_omitted(&mut self, omit: bool) {
        if self.plain
            && let [FvExpandedAtom::Continuous { omitted, .. }] = self.atoms.as_mut_slice()
        {
            *omitted = omit;
            self.is_omitted = omit;
            self.stripe = Self::format_stripe(&self.atoms, omit);
        }
    }

    fn cell_key(&self) -> IvCellKey {
        if self.plain
            && let [FvExpandedAtom::Continuous { var, .. }] = self.atoms.as_slice()
        {
            return IvCellKey::Plain(var.clone());
        }
        let mut factors = BTreeMap::new();
        let mut conts = BTreeMap::new();
        for a in &self.atoms {
            match a {
                FvExpandedAtom::FactorLevel { var, level, .. } => {
                    factors.insert(var.clone(), *level);
                }
                FvExpandedAtom::Continuous { var, .. } => {
                    *conts.entry(var.clone()).or_insert(0) += 1;
                }
            }
        }
        IvCellKey::Cell { factors, conts }
    }

    fn ordered_cell_key(&self) -> IvOrderedCellKey {
        if self.plain
            && let [FvExpandedAtom::Continuous { var, .. }] = self.atoms.as_slice()
        {
            return IvOrderedCellKey::Plain(var.clone());
        }
        let mut factors = Vec::new();
        let mut conts = Vec::new();
        for a in &self.atoms {
            match a {
                FvExpandedAtom::FactorLevel { var, level, .. } => {
                    factors.push((var.clone(), *level));
                }
                FvExpandedAtom::Continuous { var, .. } => {
                    conts.push(var.clone());
                }
            }
        }
        IvOrderedCellKey::Cell { factors, conts }
    }

    fn term_group_sig(&self) -> IvTermGroupSig {
        let mut factors = BTreeSet::new();
        let mut conts = BTreeMap::new();
        for a in &self.atoms {
            match a {
                FvExpandedAtom::FactorLevel { var, .. } => {
                    factors.insert(var.clone());
                }
                FvExpandedAtom::Continuous { var, .. } => {
                    *conts.entry(var.clone()).or_insert(0) += 1;
                }
            }
        }
        IvTermGroupSig { factors, conts }
    }

    fn factor_var_order(&self) -> Vec<String> {
        self.atoms
            .iter()
            .filter_map(|a| match a {
                FvExpandedAtom::FactorLevel { var, .. } => Some(var.clone()),
                FvExpandedAtom::Continuous { .. } => None,
            })
            .collect()
    }

    fn level_tuple_in_order(&self, order: &[String]) -> Vec<i64> {
        order
            .iter()
            .map(|v| {
                self.atoms
                    .iter()
                    .find_map(|a| match a {
                        FvExpandedAtom::FactorLevel { var, level, .. } if var == v => Some(*level),
                        _ => None,
                    })
                    .unwrap_or(0)
            })
            .collect()
    }

    fn reordered_fresh(&self, order: &[String]) -> Self {
        let mut atoms = Vec::with_capacity(self.atoms.len());
        for v in order {
            if let Some(level) = self.atoms.iter().find_map(|a| match a {
                FvExpandedAtom::FactorLevel { var, level, .. } if var == v => Some(*level),
                _ => None,
            }) {
                atoms.push(FvExpandedAtom::FactorLevel {
                    var: v.clone(),
                    level,
                    tag: FvLevelTag::Normal,
                });
            }
        }
        for a in &self.atoms {
            if let FvExpandedAtom::Continuous { var, .. } = a {
                atoms.push(FvExpandedAtom::Continuous {
                    var: var.clone(),
                    omitted: false,
                });
            }
        }
        Self::new(false, atoms, false, false, false)
    }

    /// Strip base / `bn.` / omission marks for a non-plain column whose cell was dropped from a
    /// combined `endog + exog` `fvexpand` pass. Empty cells also shed their pre-solver `o.` mark
    /// so the solver drops them as collinear (`e(collin)`), matching black-box Stata `ivreg2`
    /// (`B095`, `B148`).
    fn stripped_for_cross_list(&self) -> Self {
        let atoms = self
            .atoms
            .iter()
            .map(|a| match a {
                FvExpandedAtom::FactorLevel { var, level, .. } => FvExpandedAtom::FactorLevel {
                    var: var.clone(),
                    level: *level,
                    tag: FvLevelTag::Normal,
                },
                FvExpandedAtom::Continuous { var, .. } => FvExpandedAtom::Continuous {
                    var: var.clone(),
                    omitted: false,
                },
            })
            .collect();
        Self::new(self.plain, atoms, false, false, false)
    }
}

/// Stata-compatible symmetric generalized inverse `invsym(A)` via complete diagonal pivoting
/// (selecting the largest remaining diagonal element, breaking ties left-to-right, matching
/// black-box Stata/Mata `invsym()`, including the exact `1e-19` absolute pivot floor).
/// Returns `(A_inv, rank)`.
fn stata_invsym(a: &[f64], n: usize) -> (Vec<f64>, usize) {
    const ABS_FLOOR: f64 = 1e-19;
    let mut m = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    let orig_diag: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    let max_diag = orig_diag.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if !max_diag.is_finite() || max_diag < ABS_FLOOR {
        return (vec![0.0f64; n * n], 0);
    }
    let mut used = vec![false; n];
    let mut zeroed = vec![false; n];
    let mut rank = 0usize;
    let tol = 1e-10;
    let mut row_k = vec![0.0f64; n];
    for _ in 0..n {
        let mut best_k = 0usize;
        let mut best_d = f64::NEG_INFINITY;
        let mut found = false;
        for i in 0..n {
            if !used[i] {
                let d = m[i * n + i];
                if !found || d > best_d + 1e-12 * best_d.abs() {
                    best_k = i;
                    best_d = d;
                    found = true;
                }
            }
        }
        let k = best_k;
        used[k] = true;
        let d = m[k * n + k];
        if !d.is_finite() || d < ABS_FLOOR || d <= tol * orig_diag[k].abs() {
            zeroed[k] = true;
            for i in 0..n {
                m[k * n + i] = 0.0;
                m[i * n + k] = 0.0;
            }
            continue;
        }
        rank += 1;
        row_k.copy_from_slice(&m[k * n..(k + 1) * n]);
        let inv_d = 1.0 / d;
        for i in 0..n {
            let ri = row_k[i] * inv_d;
            for j in 0..n {
                m[i * n + j] -= ri * row_k[j];
            }
        }
        for i in 0..n {
            let val = row_k[i] * inv_d;
            m[k * n + i] = val;
            m[i * n + k] = val;
        }
        m[k * n + k] = -inv_d;
    }
    for v in &mut m {
        *v = -*v;
    }
    for k in 0..n {
        if zeroed[k] {
            for i in 0..n {
                m[k * n + i] = 0.0;
                m[i * n + k] = 0.0;
            }
        }
    }
    (m, rank)
}

/// Scale-invariant wrapper around [`stata_invsym`] for Gram matrices (`X2'X2`, `Z'Z`, `X'P_Z X`):
/// normalizes each non-zero diagonal to 1 before pivoting so small regressor/instrument scales
/// (`1e-8`, `1e-10`) do not prematurely trip `invsym`'s `1e-19` absolute pivot floor, then
/// unscales the generalized inverse back to original coordinates.
fn stata_invsym_scaled(a: &[f64], n: usize) -> (Vec<f64>, usize) {
    let mut d = vec![0.0f64; n];
    for i in 0..n {
        let v = a[i * n + i].abs();
        if v.is_finite() && v > 0.0 {
            d[i] = 1.0 / v.sqrt();
        }
    }
    let mut scaled = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            scaled[i * n + j] = a[i * n + j] * d[i] * d[j];
        }
    }
    let (mut inv, rank) = stata_invsym(&scaled, n);
    for i in 0..n {
        for j in 0..n {
            inv[i * n + j] *= d[i] * d[j];
        }
    }
    (inv, rank)
}

/// Scale-invariant symmetric eigensolver returning eigenvalues in descending order and
/// corresponding column-orthonormal eigenvectors (row-major `n x n`, column `j` is eigenvector `j`).
fn sym_eigen_desc(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mat = vec![0.0f64; n * n];
    let mut scale = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let v = 0.5 * (a[i * n + j] + a[j * n + i]);
            mat[i * n + j] = v;
            scale = scale.max(v.abs());
        }
    }
    let mut vecs = vec![0.0f64; n * n];
    for i in 0..n {
        vecs[i * n + i] = 1.0;
    }
    if n == 0 || !scale.is_finite() || scale == 0.0 {
        return (vec![0.0; n], vecs);
    }
    let fa = faer::Mat::<f64>::from_fn(n, n, |i, j| mat[i * n + j] / scale);
    if let Ok(eig) = rustata_mata::dense::symmetric_eigen(fa.as_ref()) {
        let s = eig.S().column_vector();
        let u = eig.U();
        let vals: Vec<f64> = (0..n).map(|i| s[i] * scale).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
        let sorted_vals: Vec<f64> = order.iter().map(|&i| vals[i]).collect();
        let mut sorted_vecs = vec![0.0f64; n * n];
        for r in 0..n {
            for (c, &src_c) in order.iter().enumerate() {
                sorted_vecs[r * n + c] = u[(r, src_c)];
            }
        }
        return (sorted_vals, sorted_vecs);
    }
    // Scale-normalized Jacobi fallback.
    for v in &mut mat {
        *v /= scale;
    }
    let max_sweeps = (n * n).max(1) * 50;
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 0usize;
        let mut max_off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = mat[i * n + j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        let app = mat[p * n + p];
        let aqq = mat[q * n + q];
        let apq = mat[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        for i in 0..n {
            if i != p && i != q {
                let aip = mat[i * n + p];
                let aiq = mat[i * n + q];
                let nip = c * aip - s * aiq;
                let niq = s * aip + c * aiq;
                mat[i * n + p] = nip;
                mat[p * n + i] = nip;
                mat[i * n + q] = niq;
                mat[q * n + i] = niq;
            }
        }
        mat[p * n + p] = app - t * apq;
        mat[q * n + q] = aqq + t * apq;
        mat[p * n + q] = 0.0;
        mat[q * n + p] = 0.0;
        for i in 0..n {
            let vip = vecs[i * n + p];
            let viq = vecs[i * n + q];
            vecs[i * n + p] = c * vip - s * viq;
            vecs[i * n + q] = s * vip + c * viq;
        }
    }
    let vals: Vec<f64> = (0..n).map(|i| mat[i * n + i] * scale).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
    let sorted_vals: Vec<f64> = order.iter().map(|&i| vals[i]).collect();
    let mut sorted_vecs = vec![0.0f64; n * n];
    for r in 0..n {
        for (c, &src_c) in order.iter().enumerate() {
            sorted_vecs[r * n + c] = vecs[r * n + src_c];
        }
    }
    (sorted_vals, sorted_vecs)
}

/// Lower Cholesky factor `L` (`a = L L'`) of symmetric PD `n x n` row-major matrix `a`.
fn dense_chol(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= l[j * n + k] * l[j * n + k];
        }
        if !s.is_finite() || s <= 0.0 {
            return None;
        }
        let d = s.sqrt();
        l[j * n + j] = d;
        for i in (j + 1)..n {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = sum / d;
        }
    }
    Some(l)
}

/// Inverse of a lower triangular `n x n` row-major matrix `l`.
fn dense_tri_lower_inv(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0f64; n * n];
    for j in 0..n {
        inv[j * n + j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let mut s = 0.0;
            for k in j..i {
                s += l[i * n + k] * inv[k * n + j];
            }
            inv[i * n + j] = -s / l[i * n + i];
        }
    }
    inv
}

/// General square matrix inverse via partial-pivoting Gauss-Jordan.
fn dense_inv_general(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for p in 0..n {
        let mut piv = p;
        let mut best = m[p * n + p].abs();
        for r in (p + 1)..n {
            let v = m[r * n + p].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !best.is_finite() || best == 0.0 {
            return None;
        }
        if piv != p {
            for j in 0..n {
                m.swap(p * n + j, piv * n + j);
                inv.swap(p * n + j, piv * n + j);
            }
        }
        let d = m[p * n + p];
        for j in 0..n {
            m[p * n + j] /= d;
            inv[p * n + j] /= d;
        }
        for i in 0..n {
            if i == p {
                continue;
            }
            let f = m[i * n + p];
            if f == 0.0 {
                continue;
            }
            for j in 0..n {
                m[i * n + j] -= f * m[p * n + j];
                inv[i * n + j] -= f * inv[p * n + j];
            }
        }
    }
    Some(inv)
}

fn dense_mul(a: &[f64], ar: usize, ac: usize, b: &[f64], bc: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; ar * bc];
    for i in 0..ar {
        for k in 0..ac {
            let aik = a[i * ac + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..bc {
                out[i * bc + j] += aik * b[k * bc + j];
            }
        }
    }
    out
}

fn dense_transpose(a: &[f64], ar: usize, ac: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; ar * ac];
    for i in 0..ar {
        for j in 0..ac {
            out[j * ar + i] = a[i * ac + j];
        }
    }
    out
}

fn dense_kron(a: &[f64], ar: usize, ac: usize, b: &[f64], br: usize, bc: usize) -> Vec<f64> {
    let rr = ar * br;
    let cc = ac * bc;
    let mut out = vec![0.0f64; rr * cc];
    for i in 0..rr {
        for j in 0..cc {
            out[i * cc + j] = a[(i / br) * ac + (j / bc)] * b[(i % br) * bc + (j % bc)];
        }
    }
    out
}

fn dense_sqrtm_psd(a: &[f64], n: usize) -> Vec<f64> {
    let (vals, u) = sym_eigen_desc(a, n);
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += u[i * n + k] * vals[k].max(0.0).sqrt() * u[j * n + k];
            }
            out[i * n + j] = s;
        }
    }
    out
}

struct ClusterPsdRepair {
    k: usize,
    x_combined_idx: Vec<usize>,
    v_out: Vec<f64>,
    omega: Vec<f64>,
    wmat: Vec<f64>,
    rank_s: usize,
    rank_v: usize,
    j: Option<f64>,
    jp: Option<f64>,
    f: Option<f64>,
    fp: Option<f64>,
}

/// Apply `psd0` / `psda` eigen-repair to the 2-way cluster score covariance `omega` and
/// recompute `V`, `rankS`, `rankV`, Hansen `j`/`jp`, and model `F`/`Fp` matching Stata `ivreg2`.
#[allow(clippy::too_many_arguments)]
fn apply_cluster_psd_repair(
    fr_session: &mut FrSession,
    ctx: &fixreg_core::api::Ctx,
    has_absorb: bool,
    cons_kept: bool,
    effective_small: bool,
    opt_psd: Psd,
    tol: f64,
    maxiter: usize,
    y_solver: &[f64],
    active_ex_cols: &[(usize, &[f64])],
    active_en_cols: &[(usize, &[f64])],
    active_in_cols: &[&[f64]],
    cons_combined_idx: Option<usize>,
    sdof: f64,
    threads: usize,
) -> Option<ClusterPsdRepair> {
    let n = fr_session.n();
    let k2_no_cons = active_ex_cols.len();
    let k1 = active_en_cols.len();
    let l1 = active_in_cols.len();
    if n < 2 || l1 < k1 {
        return None;
    }
    let add_cons = !has_absorb && cons_kept;
    let k2 = k2_no_cons + usize::from(add_cons);
    let k = k1 + k2;
    let l = l1 + k2;
    if k == 0 || l == 0 {
        return None;
    }
    let r = 1 + k2_no_cons + k1 + l1;
    let mut slices: Vec<&[f64]> = Vec::with_capacity(r);
    slices.push(y_solver);
    for (_, c) in active_ex_cols {
        slices.push(c);
    }
    for (_, c) in active_en_cols {
        slices.push(c);
    }
    slices.extend_from_slice(active_in_cols);
    let mut rows = fr_session.gather(&slices, ctx).ok()?;
    if has_absorb {
        let opts = fixreg_core::absorber::SolveOpts {
            tol,
            maxiter,
            want_coefs: false,
        };
        let res = fixreg_core::par::with_pool(1, |pool| {
            fr_session
                .absorber_mut()
                .residualize(&mut rows, r, &opts, None, pool, ctx)
        })
        .ok()?;
        res.ok()?;
    }

    let row_order = fr_session.absorber().row_order();
    let (wv, rw, big_n): (Vec<f64>, Vec<f64>, f64) =
        match (fr_session.weight_kind(), fr_session.weights()) {
            (fixreg_core::api::WeightKind::Fweight, Some(raw)) => {
                let wv: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = wv.iter().sum();
                (wv.clone(), wv, s)
            }
            (
                fixreg_core::api::WeightKind::Aweight | fixreg_core::api::WeightKind::Pweight,
                Some(raw),
            ) => {
                let raw_ord: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = raw_ord.iter().sum();
                if s <= 0.0 {
                    return None;
                }
                let scale = (n as f64) / s;
                let wv: Vec<f64> = raw_ord.into_iter().map(|v| v * scale).collect();
                let rw: Vec<f64> = wv.iter().map(|v| v * v).collect();
                (wv, rw, n as f64)
            }
            _ => (vec![1.0; n], vec![1.0; n], n as f64),
        };
    if big_n <= 1.0 {
        return None;
    }

    // Build `X = [endog, exog, cons?]` (`n x k`) and `Z = [inst, exog, cons?]` (`n x l`).
    let mut x_mat = vec![0.0f64; n * k];
    let mut z_mat = vec![0.0f64; n * l];
    let mut y_vec = vec![0.0f64; n];
    for i in 0..n {
        let row = &rows[i * r..(i + 1) * r];
        y_vec[i] = row[0];
        for c in 0..k1 {
            x_mat[i * k + c] = row[1 + k2_no_cons + c];
        }
        for c in 0..k2_no_cons {
            x_mat[i * k + k1 + c] = row[1 + c];
            z_mat[i * l + l1 + c] = row[1 + c];
        }
        for c in 0..l1 {
            z_mat[i * l + c] = row[1 + k2_no_cons + k1 + c];
        }
        if add_cons {
            x_mat[i * k + k1 + k2_no_cons] = 1.0;
            z_mat[i * l + l1 + k2_no_cons] = 1.0;
        }
    }

    // Gram matrices `zz = Z' W Z`, `xz = X' W Z`, `zy = Z' W y`.
    let (x, z) = (Table::rows(&x_mat, k), Table::rows(&z_mat, l));
    let mut zz = products(z, &wv, z, Cells::Upper, threads);
    mirror_upper(&mut zz, l);
    let xz = products(x, &wv, z, Cells::All, threads);
    let zy = products(z, &wv, Table::rows(&y_vec, 1), Cells::All, threads);
    let (zz_inv, zz_rank) = stata_invsym_scaled(&zz, l);
    if zz_rank == 0 {
        return None;
    }
    let xz_zzinv = dense_mul(&xz, k, l, &zz_inv, l);
    let xz_t = dense_transpose(&xz, k, l);
    let mut xpzx = dense_mul(&xz_zzinv, k, l, &xz_t, k);
    for a in 0..k {
        for b in 0..a {
            let avg = 0.5 * (xpzx[a * k + b] + xpzx[b * k + a]);
            xpzx[a * k + b] = avg;
            xpzx[b * k + a] = avg;
        }
    }
    let (xpzx_inv, xpzx_rank) = stata_invsym_scaled(&xpzx, k);
    if xpzx_rank < k {
        return None;
    }
    let bmat = dense_mul(&xpzx_inv, k, k, &xz_zzinv, l); // k x l
    let beta = dense_mul(&bmat, k, l, &zy, 1);
    let mut resid = vec![0.0f64; n];
    fitted(&mut resid, &[(x, &beta)]);
    let mut rss = 0.0;
    for ((e, y), w) in resid.iter_mut().zip(&y_vec).zip(&wv) {
        *e = y - *e;
        rss += w * *e * *e;
    }
    let wmat: Vec<f64> = if rss > 0.0 && rss.is_finite() {
        let wscale = (big_n * big_n) / rss;
        zz_inv.iter().map(|&v| v * wscale).collect()
    } else {
        vec![0.0f64; l * l]
    };

    // Build robust / 1-way / CGM multi-way cluster meat `omega = s_raw / big_n` (`l x l`).
    let dims = fr_session.clusters();
    let d_cnt = dims.len();
    if d_cnt > 4 {
        return None;
    }
    let s_raw = if d_cnt == 0 {
        robust_moments(&rw, &resid, z, threads)
    } else {
        let errors = [weighted(&wv, &resid)];
        ClusterSets::new(dims, row_order).outer_products(&errors, z, threads)
    };
    let mut omega: Vec<f64> = s_raw.iter().map(|&v| v / big_n).collect();
    if opt_psd != Psd::None {
        let (evals, evecs) = sym_eigen_desc(&omega, l);
        let mut omega_psd = vec![0.0f64; l * l];
        for i in 0..l {
            for j in 0..l {
                let mut acc = 0.0;
                for m in 0..l {
                    let lam = match opt_psd {
                        Psd::Abs => evals[m].abs(),
                        Psd::Zero => evals[m].max(0.0),
                        Psd::None => evals[m],
                    };
                    acc += evecs[i * l + m] * lam * evecs[j * l + m];
                }
                omega_psd[i * l + j] = acc;
            }
        }
        for a in 0..l {
            for b in 0..a {
                let avg = 0.5 * (omega_psd[a * l + b] + omega_psd[b * l + a]);
                omega_psd[a * l + b] = avg;
                omega_psd[b * l + a] = avg;
            }
        }
        omega = omega_psd;
    }
    let s_psd: Vec<f64> = omega.iter().map(|&v| v * big_n).collect();
    let bmat_t = dense_transpose(&bmat, k, l);
    let mut v_unadj = dense_mul(&dense_mul(&bmat, k, l, &s_psd, l), k, l, &bmat_t, k);
    for a in 0..k {
        for b in 0..a {
            let avg = 0.5 * (v_unadj[a * k + b] + v_unadj[b * k + a]);
            v_unadj[a * k + b] = avg;
            v_unadj[b * k + a] = avg;
        }
    }
    let denom_df = big_n - k as f64 - sdof;
    let (small_adj_opt, fdf2_opt) = if d_cnt == 0 {
        if denom_df > 0.0 {
            (Some(big_n / denom_df), Some(denom_df))
        } else {
            (None, None)
        }
    } else {
        let g_min = dims.iter().map(|c| c.g).min().unwrap_or(0) as f64;
        if g_min > 1.0 && denom_df > 0.0 {
            (
                Some((big_n - 1.0) / denom_df * g_min / (g_min - 1.0)),
                Some(g_min - 1.0),
            )
        } else {
            (None, None)
        }
    };
    if effective_small && small_adj_opt.is_none() {
        return None;
    }
    let (_, rank_v) = stata_invsym(&v_unadj, k);
    let v_out = if effective_small {
        let adj = small_adj_opt?;
        v_unadj.iter().map(|&v| v * adj).collect()
    } else {
        v_unadj
    };
    let (omega_inv, rank_s) = stata_invsym(&omega, l);

    let (j, jp) = if rank_s < l {
        (None, None)
    } else if l == k {
        (Some(0.0), None)
    } else {
        // Scale `aux3 = X'Z * omega_inv * Z'X` by `omega_scale` before `stata_invsym` so
        // huge outcome scales (`y * 1e12`, where `omega_inv ~ 1e-24`) do not trigger `invsym`'s
        // `1e-19` absolute pivot floor on the auxiliary 2-step matrix.
        let omega_scale = omega
            .iter()
            .fold(0.0f64, |acc, &v| acc.max(v.abs()))
            .max(1.0);
        let a_mat = dense_mul(&xz, k, l, &omega_inv, l);
        let mut aux3 = dense_mul(&a_mat, k, l, &xz_t, k);
        for a in 0..k {
            for b in 0..a {
                let avg = 0.5 * (aux3[a * k + b] + aux3[b * k + a]);
                aux3[a * k + b] = avg;
                aux3[b * k + a] = avg;
            }
        }
        let aux3_scaled: Vec<f64> = aux3.iter().map(|&v| v * omega_scale).collect();
        let (aux3_inv_scaled, _) = stata_invsym(&aux3_scaled, k);
        let aux3_inv: Vec<f64> = aux3_inv_scaled.iter().map(|&v| v * omega_scale).collect();
        let a_zy = dense_mul(&a_mat, k, l, &zy, 1);
        let b2s = dense_mul(&aux3_inv, k, k, &a_zy, 1);
        let zx_b2s = dense_mul(&xz_t, l, k, &b2s, 1);
        let ze2: Vec<f64> = zy.iter().zip(&zx_b2s).map(|(a, b)| a - b).collect();
        let mut q = 0.0;
        for a in 0..l {
            for b in 0..l {
                q += ze2[a] * omega_inv[a * l + b] * ze2[b];
            }
        }
        let j_val = q / big_n;
        let jdf = (l - k) as f64;
        let jp_val = ChiSquared::new(jdf).ok().map(|c| c.sf(j_val));
        (Some(j_val), jp_val)
    };

    let k_nc = k - usize::from(add_cons);
    let (f, fp) = if k_nc == 0 {
        (None, None)
    } else if let (Some(small_adj), Some(fdf2)) = (small_adj_opt, fdf2_opt) {
        // Invert `v_out` (stored `e(V)`) rather than `v_small` so Stata's `1e-19` absolute
        // `invsym` pivot floor matches live Stata 19.5 for both `small` and asymptotic fits.
        let mut v_nc = vec![0.0f64; k_nc * k_nc];
        for r_i in 0..k_nc {
            for c_i in 0..k_nc {
                v_nc[r_i * k_nc + c_i] = v_out[r_i * k + c_i];
            }
        }
        let (vinv, v_nc_rank) = stata_invsym(&v_nc, k_nc);
        if v_nc_rank == 0 {
            (None, None)
        } else {
            let mut wald = 0.0;
            for r_i in 0..k_nc {
                for c_i in 0..k_nc {
                    wald += beta[r_i] * vinv[r_i * k_nc + c_i] * beta[c_i];
                }
            }
            let adj_wald = if effective_small {
                wald
            } else {
                wald / small_adj
            };
            let f_val = adj_wald / (k_nc as f64);
            let fp_val = civ_ftail(k_nc as f64, fdf2, f_val);
            (Some(f_val), Some(fp_val))
        }
    } else {
        (None, None)
    };

    let mut x_combined_idx = Vec::with_capacity(k);
    for &(ci, _) in active_en_cols {
        x_combined_idx.push(ci);
    }
    for &(ci, _) in active_ex_cols {
        x_combined_idx.push(ci);
    }
    if add_cons && let Some(ci) = cons_combined_idx {
        x_combined_idx.push(ci);
    }
    if x_combined_idx.len() != k {
        return None;
    }
    Some(ClusterPsdRepair {
        k,
        x_combined_idx,
        v_out,
        omega,
        wmat,
        rank_s,
        rank_v,
        j,
        jp,
        f,
        fp,
    })
}

/// Compute `rank(omega)` (`S_raw / N`) via `stata_invsym` for non-IID VCEs when rescaled
/// outcomes push `omega` diagonals near Stata's `1e-19` absolute `invsym` floor.
#[allow(clippy::too_many_arguments)]
fn compute_non_iid_rank_s(
    fr_session: &mut FrSession,
    ctx: &fixreg_core::api::Ctx,
    has_absorb: bool,
    cons_kept: bool,
    tol: f64,
    maxiter: usize,
    y_col: &[f64],
    active_ex_cols: &[(usize, &[f64])],
    active_en_cols: &[(usize, &[f64])],
    active_in_cols: &[&[f64]],
    threads: usize,
) -> Option<(usize, usize)> {
    let n = fr_session.n();
    let k2_no_cons = active_ex_cols.len();
    let k1 = active_en_cols.len();
    let l1 = active_in_cols.len();
    let add_cons = !has_absorb && cons_kept;
    let k = k1 + k2_no_cons + usize::from(add_cons);
    let l = l1 + k2_no_cons + usize::from(add_cons);
    if n < 2 || k == 0 || l < k {
        return None;
    }
    let ones = vec![1.0; if add_cons { y_col.len() } else { 0 }];
    let mut slices: Vec<&[f64]> = vec![y_col];
    slices.extend(active_en_cols.iter().map(|(_, c)| *c));
    slices.extend(active_in_cols);
    slices.extend(active_ex_cols.iter().map(|(_, c)| *c));
    slices.extend(add_cons.then_some(&ones[..]));
    let r = slices.len();
    let mut rows = fr_session.gather(&slices, ctx).ok()?;
    if has_absorb {
        let opts = fixreg_core::absorber::SolveOpts {
            tol,
            maxiter,
            want_coefs: false,
        };
        let res = fixreg_core::par::with_pool(1, |pool| {
            fr_session
                .absorber_mut()
                .residualize(&mut rows, r, &opts, None, pool, ctx)
        })
        .ok()?;
        res.ok()?;
    }
    let row_order = fr_session.absorber().row_order();
    let (wv, rw, big_n): (Vec<f64>, Vec<f64>, f64) =
        match (fr_session.weight_kind(), fr_session.weights()) {
            (fixreg_core::api::WeightKind::Fweight, Some(raw)) => {
                let wv: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = wv.iter().sum();
                (wv.clone(), wv, s)
            }
            (
                fixreg_core::api::WeightKind::Aweight | fixreg_core::api::WeightKind::Pweight,
                Some(raw),
            ) => {
                let raw_ord: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = raw_ord.iter().sum();
                if s <= 0.0 {
                    return None;
                }
                let scale = (n as f64) / s;
                let wv: Vec<f64> = raw_ord.into_iter().map(|v| v * scale).collect();
                let rw: Vec<f64> = wv.iter().map(|v| v * v).collect();
                (wv, rw, n as f64)
            }
            _ => (vec![1.0; n], vec![1.0; n], n as f64),
        };
    if big_n <= 1.0 {
        return None;
    }
    let columns = |from: usize, cols: usize| Table::columns(&rows, r, from..from + cols);
    let (endog, z) = (columns(1, k1), columns(1 + k1, l));
    // `[exog..., _cons?]`, which `x` and `z` end with.
    let shared = columns(1 + k1 + l1, l - l1);
    let mut zz = products(z, &wv, z, Cells::Upper, threads);
    mirror_upper(&mut zz, l);
    let zy = products(z, &wv, columns(0, 1), Cells::All, threads);
    let mut xz = products(endog, &wv, z, Cells::All, threads);
    if fr_session.weights().is_none() {
        xz.extend_from_slice(&zz[l1 * l..]);
    } else {
        // `(w x) z` and `(w z) x` round differently.
        xz.extend(products(shared, &wv, z, Cells::All, threads));
    }
    let (zz_inv, zz_rank) = stata_invsym_scaled(&zz, l);
    if zz_rank == 0 {
        return None;
    }
    let xz_zzinv = dense_mul(&xz, k, l, &zz_inv, l);
    let xz_t = dense_transpose(&xz, k, l);
    let mut xpzx = dense_mul(&xz_zzinv, k, l, &xz_t, k);
    for a in 0..k {
        for b in 0..a {
            let avg = 0.5 * (xpzx[a * k + b] + xpzx[b * k + a]);
            xpzx[a * k + b] = avg;
            xpzx[b * k + a] = avg;
        }
    }
    let (xpzx_inv, _) = stata_invsym_scaled(&xpzx, k);
    let bmat = dense_mul(&xpzx_inv, k, k, &xz_zzinv, l);
    let beta = dense_mul(&bmat, k, l, &zy, 1);
    let mut resid = vec![0.0f64; n];
    fitted(&mut resid, &[(endog, &beta[..k1]), (shared, &beta[k1..])]);
    for (resid, row) in resid.iter_mut().zip(rows.chunks_exact(r)) {
        *resid = row[0] - *resid;
    }
    let dims = fr_session.clusters();
    let s_raw = match dims.len() {
        0 => robust_moments(&rw, &resid, z, threads),
        1..=4 => {
            ClusterSets::new(dims, row_order).outer_products(&[weighted(&wv, &resid)], z, threads)
        }
        _ => return None,
    };
    let omega: Vec<f64> = s_raw.iter().map(|&v| v / big_n).collect();
    let (_, rank_s) = stata_invsym(&omega, l);
    Some((rank_s, l))
}

/// Recompute 2SLS `(b, V)` in Stata's `[endog..., exog..., _cons?]` column order with
/// `stata_invsym` when joint reclassification left an endogenous column collinear with
/// `eff_exog` (so the last collinear `exog` column is zeroed rather than the `endog` column).
#[allow(clippy::too_many_arguments)]
fn recompute_joint_endog_2sls(
    fr_session: &mut FrSession,
    cons_kept: bool,
    effective_small: bool,
    opt_robust: bool,
    y_col: &[f64],
    active_ex_cols: &[(usize, &[f64])],
    all_en_cols: &[(usize, &[f64])],
    active_in_cols: &[&[f64]],
    cons_combined_idx: Option<usize>,
    sdof: f64,
    threads: usize,
) -> Option<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    let n = fr_session.n();
    let k1 = all_en_cols.len();
    let k2_no_cons = active_ex_cols.len();
    let l1 = active_in_cols.len();
    let add_cons = cons_kept && cons_combined_idx.is_some();
    let k = k1 + k2_no_cons + usize::from(add_cons);
    let l = l1 + k2_no_cons + usize::from(add_cons);
    if n < 2 || k == 0 || l == 0 {
        return None;
    }
    let row_order = fr_session.absorber().row_order();
    let (wv, rw, big_n): (Vec<f64>, Vec<f64>, f64) =
        match (fr_session.weight_kind(), fr_session.weights()) {
            (fixreg_core::api::WeightKind::Fweight, Some(raw)) => {
                let wv: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = wv.iter().sum();
                (wv.clone(), wv, s)
            }
            (
                fixreg_core::api::WeightKind::Aweight | fixreg_core::api::WeightKind::Pweight,
                Some(raw),
            ) => {
                let raw_ord: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = raw_ord.iter().sum();
                if s <= 0.0 {
                    return None;
                }
                let scale = (n as f64) / s;
                let wv: Vec<f64> = raw_ord.into_iter().map(|v| v * scale).collect();
                let rw: Vec<f64> = wv.iter().map(|v| v * v).collect();
                (wv, rw, n as f64)
            }
            _ => (vec![1.0; n], vec![1.0; n], n as f64),
        };
    if big_n <= 1.0 {
        return None;
    }
    let mut x_mat = vec![0.0f64; n * k];
    let mut z_mat = vec![0.0f64; n * l];
    let mut y_vec = vec![0.0f64; n];
    for i in 0..n {
        let src = row_order[i] as usize;
        y_vec[i] = y_col[src];
        for (c, &(_, col)) in all_en_cols.iter().enumerate() {
            x_mat[i * k + c] = col[src];
        }
        for (c, &(_, col)) in active_ex_cols.iter().enumerate() {
            x_mat[i * k + k1 + c] = col[src];
            z_mat[i * l + l1 + c] = col[src];
        }
        for (c, &col) in active_in_cols.iter().enumerate() {
            z_mat[i * l + c] = col[src];
        }
        if add_cons {
            x_mat[i * k + k1 + k2_no_cons] = 1.0;
            z_mat[i * l + l1 + k2_no_cons] = 1.0;
        }
    }
    let (x, z) = (Table::rows(&x_mat, k), Table::rows(&z_mat, l));
    let mut zz = products(z, &wv, z, Cells::Upper, threads);
    mirror_upper(&mut zz, l);
    let xz = products(x, &wv, z, Cells::All, threads);
    let zy = products(z, &wv, Table::rows(&y_vec, 1), Cells::All, threads);
    let (zz_inv, zz_rank) = stata_invsym(&zz, l);
    if zz_rank == 0 {
        return None;
    }
    let xz_zzinv = dense_mul(&xz, k, l, &zz_inv, l);
    let xz_t = dense_transpose(&xz, k, l);
    let mut xpzx = dense_mul(&xz_zzinv, k, l, &xz_t, k);
    for a in 0..k {
        for b in 0..a {
            let avg = 0.5 * (xpzx[a * k + b] + xpzx[b * k + a]);
            xpzx[a * k + b] = avg;
            xpzx[b * k + a] = avg;
        }
    }
    let (xpzx_inv, rank_x) = stata_invsym(&xpzx, k);
    if rank_x == 0 {
        return None;
    }
    let bmat = dense_mul(&xpzx_inv, k, k, &xz_zzinv, l);
    let beta = dense_mul(&bmat, k, l, &zy, 1);
    let mut resid = vec![0.0f64; n];
    fitted(&mut resid, &[(x, &beta)]);
    let mut rss = 0.0;
    for ((e, y), w) in resid.iter_mut().zip(&y_vec).zip(&wv) {
        *e = y - *e;
        rss += w * *e * *e;
    }
    let dims = fr_session.clusters();
    let d_cnt = dims.len();
    let mut v_out = if d_cnt > 0 {
        if d_cnt > 4 {
            return None;
        }
        let errors = [weighted(&wv, &resid)];
        let s_raw = ClusterSets::new(dims, row_order).outer_products(&errors, z, threads);
        let bmat_t = dense_transpose(&bmat, k, l);
        let mut v = dense_mul(&dense_mul(&bmat, k, l, &s_raw, l), k, l, &bmat_t, k);
        if effective_small {
            let g_min = dims.iter().map(|c| c.g).min().unwrap_or(0) as f64;
            let denom = big_n - rank_x as f64 - sdof;
            if g_min <= 1.0 || denom <= 0.0 {
                return None;
            }
            let adj = (big_n - 1.0) / denom * g_min / (g_min - 1.0);
            for val in &mut v {
                *val *= adj;
            }
        }
        v
    } else if opt_robust {
        let s_raw = robust_moments(&rw, &resid, z, threads);
        let bmat_t = dense_transpose(&bmat, k, l);
        let mut v = dense_mul(&dense_mul(&bmat, k, l, &s_raw, l), k, l, &bmat_t, k);
        if effective_small {
            let denom = big_n - rank_x as f64 - sdof;
            if denom <= 0.0 {
                return None;
            }
            let adj = big_n / denom;
            for val in &mut v {
                *val *= adj;
            }
        }
        v
    } else {
        let denom = if effective_small {
            big_n - rank_x as f64 - sdof
        } else {
            big_n
        };
        if denom <= 0.0 {
            return None;
        }
        let s2 = rss / denom;
        xpzx_inv.iter().map(|&v| v * s2).collect()
    };
    for a in 0..k {
        for b in 0..a {
            let avg = 0.5 * (v_out[a * k + b] + v_out[b * k + a]);
            v_out[a * k + b] = avg;
            v_out[b * k + a] = avg;
        }
    }
    let mut x_combined_idx = Vec::with_capacity(k);
    for &(ci, _) in all_en_cols {
        x_combined_idx.push(ci);
    }
    for &(ci, _) in active_ex_cols {
        x_combined_idx.push(ci);
    }
    if add_cons && let Some(ci) = cons_combined_idx {
        x_combined_idx.push(ci);
    }
    if x_combined_idx.len() != k {
        return None;
    }
    Some((x_combined_idx, beta, v_out))
}

/// Recompute Kleibergen-Paap rk Wald F (`e(rkf)` / `e(widstat)`) and rk LM (`e(idstat)`) using
/// unit-variance-normalized partialled `Z` and Stata's complete-diagonal-pivoting `invsym`.
/// When `force_recompute == false`, returns `Some(val)` only when `invsym` drops a pivot
/// (`rank < dim`), preserving `fixreg-core`'s exact full-rank values. When `force_recompute ==
/// true` (used when `ccev[0] == 1.0` with `k1 >= 2`), returns both `rkf` and `idstat` unconditionally.
#[allow(clippy::too_many_arguments)]
fn compute_cluster_kp_invsym(
    fr_session: &mut FrSession,
    ctx: &fixreg_core::api::Ctx,
    has_absorb: bool,
    cons_kept: bool,
    tol: f64,
    maxiter: usize,
    active_ex_cols: &[&[f64]],
    active_en_cols: &[&[f64]],
    active_in_cols: &[&[f64]],
    sdof: f64,
    use_robust: bool,
    force_recompute: bool,
    threads: usize,
) -> (Option<f64>, Option<f64>) {
    let n = fr_session.n();
    let k2_no_cons = active_ex_cols.len();
    let k1 = active_en_cols.len();
    let l1 = active_in_cols.len();
    if n < 2 || k1 == 0 || l1 < k1 {
        return (None, None);
    }
    let add_cons = !has_absorb && cons_kept;
    let k2 = k2_no_cons + usize::from(add_cons);
    let r = k2_no_cons + k1 + l1;
    let mut slices: Vec<&[f64]> = Vec::with_capacity(r);
    slices.extend_from_slice(active_ex_cols);
    slices.extend_from_slice(active_en_cols);
    slices.extend_from_slice(active_in_cols);
    let Ok(mut rows) = fr_session.gather(&slices, ctx) else {
        return (None, None);
    };
    if has_absorb {
        let opts = fixreg_core::absorber::SolveOpts {
            tol,
            maxiter,
            want_coefs: false,
        };
        let Ok(res) = fixreg_core::par::with_pool(1, |pool| {
            fr_session
                .absorber_mut()
                .residualize(&mut rows, r, &opts, None, pool, ctx)
        }) else {
            return (None, None);
        };
        if res.is_err() {
            return (None, None);
        }
    }

    let row_order = fr_session.absorber().row_order();
    let (wv, rw, big_n): (Vec<f64>, Vec<f64>, f64) =
        match (fr_session.weight_kind(), fr_session.weights()) {
            (fixreg_core::api::WeightKind::Fweight, Some(raw)) => {
                let wv: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = wv.iter().sum();
                (wv.clone(), wv, s)
            }
            (
                fixreg_core::api::WeightKind::Aweight | fixreg_core::api::WeightKind::Pweight,
                Some(raw),
            ) => {
                let raw_ord: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = raw_ord.iter().sum();
                if s <= 0.0 {
                    return (None, None);
                }
                let scale = (n as f64) / s;
                let wv: Vec<f64> = raw_ord.into_iter().map(|v| v * scale).collect();
                let rw: Vec<f64> = wv.iter().map(|v| v * v).collect();
                (wv, rw, n as f64)
            }
            _ => (vec![1.0; n], vec![1.0; n], n as f64),
        };
    if big_n <= 1.0 {
        return (None, None);
    }

    // Residualized `py` (`n x k1`) and `pz` (`n x l1`) after partialling out `X2`.
    let columns = |from: usize, cols: usize| Table::columns(&rows, r, from..from + cols);
    let mut py = copied(n, columns(k2_no_cons, k1));
    let mut pz = copied(n, columns(k2_no_cons + k1, l1));
    let mut pred = vec![0.0f64; n];
    if k2 > 0 {
        // `X2' W [X2, Y, Z]`, where `X2` is `[exog..., _cons?]`.
        let (x2, all) = (columns(0, k2_no_cons), columns(0, r));
        let mut moments = products(x2, &wv, all, Cells::Upper, threads);
        if add_cons {
            moments.extend(products(ONES, &wv, all, Cells::All, threads));
        }
        let mut x2x2 = vec![0.0f64; k2 * k2];
        let mut x2y = vec![0.0f64; k2 * k1];
        let mut x2z = vec![0.0f64; k2 * l1];
        for (a, moments) in moments.chunks_exact(r).enumerate() {
            let (with_x2, rest) = moments.split_at(k2_no_cons);
            let (with_y, with_z) = rest.split_at(k1);
            x2x2[a * k2..][..k2_no_cons].copy_from_slice(with_x2);
            x2y[a * k1..][..k1].copy_from_slice(with_y);
            x2z[a * l1..][..l1].copy_from_slice(with_z);
        }
        if add_cons {
            for a in 0..k2_no_cons {
                x2x2[a * k2 + k2_no_cons] = x2x2[k2_no_cons * k2 + a];
            }
            x2x2[k2 * k2 - 1] = wv.iter().fold(0.0, |sum, w| sum + w);
        }
        mirror_upper(&mut x2x2, k2);
        let (x2_inv, _) = stata_invsym_scaled(&x2x2, k2);
        for (part, with_x2, cols) in [(&mut py, &x2y, k1), (&mut pz, &x2z, l1)] {
            let b = dense_mul(&x2_inv, k2, k2, with_x2, cols);
            let b = dense_transpose(&b, k2, cols);
            for (c, b) in b.chunks_exact(k2).enumerate() {
                let (b, b_cons) = b.split_at(k2_no_cons);
                let cons = (ONES, b_cons);
                fitted(&mut pred, &[&[(x2, b)], &[cons][..b_cons.len()]].concat());
                for (v, pred) in part.iter_mut().skip(c).step_by(cols).zip(&pred) {
                    *v -= pred;
                }
            }
        }
    }

    // Normalize partialled `Y` (`py`) and `Z` (`pz`) columns by their unweighted sample SDs so
    // `Qyy`, `Qzz`, `Qzy`, `Shat`, and `vlab` are O(1) and invariant to rescaling `X`/`Z`/`Y`
    // (e.g. `1e-8`), while preserving Stata `ranktest`'s exact pivot selection on singular or
    // indefinite `Shat` under `[fw]`/`[aw]`/`[pw]` and unweighted fits.
    for (part, cols) in [(&mut py, k1), (&mut pz, l1)] {
        let scale = inverse_deviations(part, cols);
        for row in part.chunks_exact_mut(cols) {
            row.iter_mut()
                .zip(&scale)
                .for_each(|(v, scale)| *v *= scale);
        }
    }

    // Moment matrices `Qyy` (`k1 x k1`), `Qzz` (`l1 x l1`), `Qzy` (`l1 x k1`).
    let (y, z) = (Table::rows(&py, k1), Table::rows(&pz, l1));
    let mut qyy = products(y, &wv, y, Cells::Upper, threads);
    let mut qzz = products(z, &wv, z, Cells::Upper, threads);
    let mut qzy = products(z, &wv, y, Cells::All, threads);
    mirror_upper(&mut qyy, k1);
    mirror_upper(&mut qzz, l1);
    for v in &mut qyy {
        *v /= big_n;
    }
    for v in &mut qzz {
        *v /= big_n;
    }
    for v in &mut qzy {
        *v /= big_n;
    }

    let (qzz_inv, qzz_rank) = stata_invsym_scaled(&qzz, l1);
    if qzz_rank < l1 {
        return (None, None);
    }
    let pihat = dense_mul(&qzz_inv, l1, l1, &qzy, k1);
    let mut vhat = py.clone();
    for (c, b) in dense_transpose(&pihat, l1, k1).chunks_exact(l1).enumerate() {
        fitted(&mut pred, &[(z, b)]);
        for (v, pred) in vhat.iter_mut().skip(c).step_by(k1).zip(&pred) {
            *v -= pred;
        }
    }

    let dims = fr_session.clusters();
    let d_cnt = dims.len();
    if !use_robust && (d_cnt == 0 || d_cnt > 4) {
        return (None, None);
    }
    let mdim = k1 * l1;
    let sets = (!use_robust).then(|| ClusterSets::new(dims, row_order));
    let build_shat = |err_mat: &[f64]| -> Vec<f64> {
        let mut shat = vec![0.0f64; mdim * mdim];
        if let Some(sets) = &sets {
            let errors: Vec<Vec<f64>> = (0..k1)
                .map(|c| {
                    let errors = err_mat.iter().skip(c).step_by(k1);
                    errors.zip(&wv).map(|(e, w)| w * e).collect()
                })
                .collect();
            for (sign, sums) in sets.scores(&errors, z) {
                let of_cluster = Table::rows(&sums, mdim);
                let signs = vec![sign; sums.len() / mdim];
                let cells = Cells::Upper;
                add_products(&mut shat, of_cluster, &signs, of_cluster, cells, threads);
            }
        } else {
            // A block of rows at a time: all of them have `k1 * l1` products each.
            const ROWS: usize = 1024;
            let mut row_ez = Vec::with_capacity(ROWS.min(n) * mdim);
            for (block, rw) in rw.chunks(ROWS).enumerate() {
                row_ez.clear();
                for i in (block * ROWS..).take(rw.len()) {
                    for e in &err_mat[i * k1..][..k1] {
                        row_ez.extend(z.row(i).iter().map(|z| e * z));
                    }
                }
                let ez = Table::rows(&row_ez, mdim);
                add_products(&mut shat, ez, rw, ez, Cells::Upper, 1);
            }
        }
        mirror_upper(&mut shat, mdim);
        for v in &mut shat {
            *v /= big_n;
        }
        shat
    };

    let shat_w = build_shat(&vhat);
    let shat_lm = build_shat(&py);

    let (wald_opt, lm_opt) = if k1 == 1 {
        // `py` and `pz` are already normalized by unweighted sample SD above, so `qzy`, `shat_w`,
        // and `shat_lm` are O(1) and carry `ranktest`'s exact pivot order.
        let (sinv_w, rank_w) = stata_invsym(&shat_w, l1);
        let wald_res = if rank_w == 0 {
            Some(0.0)
        } else if rank_w < l1 || force_recompute {
            let mut q = 0.0;
            for a in 0..l1 {
                for b in 0..l1 {
                    q += qzy[a] * sinv_w[a * l1 + b] * qzy[b];
                }
            }
            Some(q * big_n)
        } else {
            None
        };
        let (sinv_lm, rank_lm) = stata_invsym(&shat_lm, l1);
        let lm_res = if rank_lm > 0 && (rank_lm < l1 || force_recompute) {
            let mut q = 0.0;
            for a in 0..l1 {
                for b in 0..l1 {
                    q += qzy[a] * sinv_lm[a * l1 + b] * qzy[b];
                }
            }
            Some(q * big_n)
        } else {
            None
        };
        (wald_res, lm_res)
    } else {
        let Some(ly) = dense_chol(&qyy, k1) else {
            return (None, None);
        };
        let Some(lz) = dense_chol(&qzz, l1) else {
            return (None, None);
        };
        let lyi = dense_tri_lower_inv(&ly, k1);
        let lzi = dense_tri_lower_inv(&lz, l1);
        let lz_t = dense_transpose(&lz, l1, l1);
        let lyi_t = dense_transpose(&lyi, k1, k1);
        let that = dense_mul(&dense_mul(&lz_t, l1, l1, &pihat, k1), l1, k1, &lyi_t, k1);
        let fa = faer::Mat::<f64>::from_fn(l1, k1, |i, j| that[i * k1 + j]);
        let Ok(svd) = rustata_mata::dense::svd(fa.as_ref()) else {
            return (None, None);
        };
        let (fu, fs, fv) = (svd.U(), svd.S().column_vector(), svd.V());
        let s_min = l1.min(k1);
        let mut order: Vec<usize> = (0..s_min).collect();
        order.sort_by(|&a, &b| fs[b].total_cmp(&fs[a]));
        let mut u = vec![0.0f64; l1 * l1];
        for i in 0..l1 {
            for j in 0..l1 {
                let src = if j < s_min { order[j] } else { j };
                u[i * l1 + j] = fu[(i, src)];
            }
        }
        let mut v = vec![0.0f64; k1 * k1];
        for i in 0..k1 {
            for j in 0..k1 {
                let src = if j < s_min { order[j] } else { j };
                v[i * k1 + j] = fv[(i, src)];
            }
        }
        let kron = dense_kron(&lyi, k1, k1, &lzi, l1, l1);
        let kron_t = dense_transpose(&kron, mdim, mdim);
        let kk = k1 - 1;
        let rl = l1 - kk;
        let rk = k1 - kk; // == 1
        let mut u22 = vec![0.0f64; rl * rl];
        for i in 0..rl {
            for j in 0..rl {
                u22[i * rl + j] = u[(kk + i) * l1 + (kk + j)];
            }
        }
        let mut v22 = vec![0.0f64; rk * rk];
        for i in 0..rk {
            for j in 0..rk {
                v22[i * rk + j] = v[(kk + i) * k1 + (kk + j)];
            }
        }
        let u22_t = dense_transpose(&u22, rl, rl);
        let v22_t = dense_transpose(&v22, rk, rk);
        let u22h = dense_sqrtm_psd(&dense_mul(&u22, rl, rl, &u22_t, rl), rl);
        let v22h = dense_sqrtm_psd(&dense_mul(&v22, rk, rk, &v22_t, rk), rk);
        let mut ucol = vec![0.0f64; l1 * rl];
        for i in 0..l1 {
            for j in 0..rl {
                ucol[i * rl + j] = u[i * l1 + (kk + j)];
            }
        }
        let mut vcol = vec![0.0f64; k1 * rk];
        for i in 0..k1 {
            for j in 0..rk {
                vcol[i * rk + j] = v[i * k1 + (kk + j)];
            }
        }
        let Some(u22_inv) = dense_inv_general(&u22, rl) else {
            return (None, None);
        };
        let Some(v22t_inv) = dense_inv_general(&v22_t, rk) else {
            return (None, None);
        };
        let aq = dense_mul(&dense_mul(&ucol, l1, rl, &u22_inv, rl), l1, rl, &u22h, rl);
        let vcol_t = dense_transpose(&vcol, k1, rk);
        let bq = dense_mul(
            &dense_mul(&v22h, rk, rk, &v22t_inv, rk),
            rk,
            rk,
            &vcol_t,
            k1,
        );
        let aq_t = dense_transpose(&aq, l1, rl);
        let t_mat = dense_kron(&bq, rk, k1, &aq_t, rl, l1); // (rk * rl) x mdim
        let vdim = rk * rl;
        let mut that_vec = Vec::with_capacity(mdim);
        for c in 0..k1 {
            for r_idx in 0..l1 {
                that_vec.push(that[r_idx * k1 + c]);
            }
        }
        let lab = dense_mul(&t_mat, vdim, mdim, &that_vec, 1);
        let t_mat_t = dense_transpose(&t_mat, vdim, mdim);
        let eval_quad = |s_mat: &[f64], zero_on_rank0: bool| -> Option<f64> {
            let mut kpvar = dense_mul(
                &dense_mul(&kron, mdim, mdim, s_mat, mdim),
                mdim,
                mdim,
                &kron_t,
                mdim,
            );
            for a in 0..mdim {
                for b in 0..a {
                    let avg = 0.5 * (kpvar[a * mdim + b] + kpvar[b * mdim + a]);
                    kpvar[a * mdim + b] = avg;
                    kpvar[b * mdim + a] = avg;
                }
            }
            let mut vlab = dense_mul(
                &dense_mul(&t_mat, vdim, mdim, &kpvar, mdim),
                vdim,
                mdim,
                &t_mat_t,
                vdim,
            );
            for a in 0..vdim {
                for b in 0..a {
                    let avg = 0.5 * (vlab[a * vdim + b] + vlab[b * vdim + a]);
                    vlab[a * vdim + b] = avg;
                    vlab[b * vdim + a] = avg;
                }
            }
            let (vinv, rank) = stata_invsym(&vlab, vdim);
            if rank == 0 {
                return zero_on_rank0.then_some(0.0);
            }
            if rank == vdim && !force_recompute {
                return None;
            }
            let mut q = 0.0;
            for a in 0..vdim {
                for b in 0..vdim {
                    q += lab[a] * vinv[a * vdim + b] * lab[b];
                }
            }
            Some(q * big_n)
        };
        (eval_quad(&shat_w, true), eval_quad(&shat_lm, false))
    };

    let l_tot = (l1 + k2) as f64;
    let rkf_out = wald_opt.and_then(|wald| {
        let rkf = if use_robust {
            wald / big_n * (big_n - l_tot - sdof) / (l1 as f64)
        } else {
            let g_min = dims.iter().map(|c| c.g).min().unwrap_or(0) as f64;
            if g_min <= 1.0 {
                return None;
            }
            wald / (big_n - 1.0) * (big_n - l_tot - sdof) * (g_min - 1.0) / g_min / (l1 as f64)
        };
        rkf.is_finite().then_some(rkf)
    });
    let id_out = lm_opt.filter(|v| v.is_finite());
    (rkf_out, id_out)
}

/// Compute all squared canonical correlations (sorted descending) between `endog` and `inst`
/// after partialling out `exog` under weights `sqrt_w` (used when `ccev[0] == 1.0` with `k1 >= 2`
/// so both `e(ccev)`/`e(cdev)` and `e(cd)` from `ccev[k1 - 1]` are well-defined).
fn iid_canonical_corrs(
    endog: &[&[f64]],
    exog: &[Vec<f64>],
    inst: &[&[f64]],
    sqrt_w: &[f64],
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Option<Vec<f64>>, SessionError> {
    let n = sqrt_w.len();
    let k1 = endog.len();
    if k1 == 0 || inst.is_empty() || n == 0 {
        return Ok(None);
    }
    let ex_slices: Vec<&[f64]> = exog.iter().map(Vec::as_slice).collect();
    let (c_mat, rz, ky, n_zero_y) =
        canonical_correlation_cross_matrix(&ex_slices, endog, inst, sqrt_w, threads, cancel)?;
    if ky == 0 {
        return Ok(Some(vec![0.0; k1]));
    }
    let mut m = vec![0.0f64; ky * ky];
    for a in 0..ky {
        for b in a..ky {
            let s: f64 = (0..rz).map(|i| c_mat[i * ky + a] * c_mat[i * ky + b]).sum();
            m[a * ky + b] = s;
            m[b * ky + a] = s;
        }
    }
    let (evals, _) = sym_eigen_desc(&m, ky);
    let mut corrs: Vec<f64> = evals.into_iter().map(|v| v.clamp(0.0, 1.0)).collect();
    corrs.extend(std::iter::repeat_n(0.0, n_zero_y));
    corrs.sort_by(|a, b| b.total_cmp(a));
    if corrs.iter().all(|v| v.is_finite()) {
        Ok(Some(corrs))
    } else {
        Ok(None)
    }
}

/// Canonicalize `e(b)` / `e(V)` column stripes matching Stata `ereturn post`:
/// 1. Reorder factor and continuous atoms inside later occurrences of the same interaction
///    signature to match the first occurrence's atom order (`2.h#1.g` + `1o.g#2o.h` -> `2o.h#1o.g`,
///    `c.q#c.r` + `co.r#co.q` -> `co.q#co.r`).
/// 2. Propagate `#b.` base levels across all occurrences of the same categorical variable in the
///    stripe (`1b.g` propagates onto `1.g#2.h` -> `1b.g#2.h`; `0b.h` onto `2.g#0.h` -> `2.g#0b.h`).
/// 3. Strip `bn.` from single-level factor variables (`2bno.g` -> `2o.g`, `2bn.g` -> `2.g`).
/// 4. For multi-level factor variables with no `#b.` base anywhere in `e(b)`, mark only the
///    first-seen level of that factor with `bn.`.
fn canonicalize_eb_stripes(stripes: Vec<(String, String)>) -> Vec<(String, String)> {
    #[derive(Clone)]
    enum EbAtom {
        Factor {
            level: i64,
            var: String,
            base: bool,
            bn: bool,
            omit: bool,
        },
        Other(String),
    }

    let atom_sort_key = |a: &EbAtom| -> (bool, String) {
        match a {
            EbAtom::Factor { var, .. } => (false, var.clone()),
            EbAtom::Other(s) => {
                let norm = s
                    .strip_prefix("co.")
                    .map(|r| format!("c.{r}"))
                    .unwrap_or_else(|| s.clone());
                (true, norm)
            }
        }
    };

    let parse_atom = |part: &str| -> EbAtom {
        if let Some((op, var)) = part.split_once('.')
            && !var.contains('.')
        {
            let digits_end = op.bytes().take_while(u8::is_ascii_digit).count();
            if digits_end > 0
                && let Ok(level) = op[..digits_end].parse::<i64>()
            {
                let (base, bn, omit) = match &op[digits_end..] {
                    "" => (false, false, false),
                    "b" => (true, false, false),
                    "bn" => (false, true, false),
                    "o" => (false, false, true),
                    "bno" => (false, true, true),
                    _ => return EbAtom::Other(part.to_string()),
                };
                return EbAtom::Factor {
                    level,
                    var: var.to_string(),
                    base,
                    bn,
                    omit,
                };
            }
        }
        EbAtom::Other(part.to_string())
    };

    let mut parsed: Vec<(String, Vec<EbAtom>)> = stripes
        .into_iter()
        .map(|(eq, name)| {
            let atoms = name.split('#').map(parse_atom).collect();
            (eq, atoms)
        })
        .collect();

    // Pass 1: canonicalize interaction atom ordering (both categorical factors and continuous
    // `c.`/`co.` terms) to first-seen atom order per unordered signature.
    type EbAtomKey = (bool, String);
    let mut first_order: HashMap<BTreeMap<EbAtomKey, usize>, Vec<EbAtomKey>> = HashMap::new();
    for (_, atoms) in &mut parsed {
        if atoms.len() < 2 {
            continue;
        }
        let mut keys_in_order: Vec<(bool, String)> = Vec::with_capacity(atoms.len());
        let mut sig: BTreeMap<(bool, String), usize> = BTreeMap::new();
        for a in atoms.iter() {
            let k = atom_sort_key(a);
            *sig.entry(k.clone()).or_insert(0) += 1;
            keys_in_order.push(k);
        }
        if let Some(target_order) = first_order.get(&sig) {
            if keys_in_order != *target_order {
                let mut old = std::mem::take(atoms);
                for tk in target_order {
                    if let Some(pos) = old.iter().position(|a| atom_sort_key(a) == *tk) {
                        atoms.push(old.remove(pos));
                    }
                }
                atoms.extend(old);
            }
        } else {
            first_order.insert(sig, keys_in_order);
        }
    }

    // Pass 2: collect per-factor levels, first-seen level, and `#b.` base level across the
    // entire stripe, then propagate `#b.`, strip single-level `bn.`, and normalize baseless `bn.`.
    let mut levels: HashMap<String, BTreeSet<i64>> = HashMap::new();
    let mut first_level: HashMap<String, i64> = HashMap::new();
    let mut base_level: HashMap<String, i64> = HashMap::new();
    for (_, atoms) in &parsed {
        for a in atoms {
            if let EbAtom::Factor {
                level, var, base, ..
            } = a
            {
                levels.entry(var.clone()).or_default().insert(*level);
                first_level.entry(var.clone()).or_insert(*level);
                if *base {
                    base_level.entry(var.clone()).or_insert(*level);
                }
            }
        }
    }
    for (_, atoms) in &mut parsed {
        for a in atoms {
            if let EbAtom::Factor {
                level,
                var,
                base,
                bn,
                omit,
            } = a
            {
                if *base {
                    continue;
                }
                if !*bn && base_level.get(var) == Some(level) {
                    *base = true;
                    *omit = false;
                    continue;
                }
                let n_lvls = levels.get(var).map_or(0, BTreeSet::len);
                if n_lvls <= 1 {
                    *bn = false;
                } else if !base_level.contains_key(var) {
                    *bn = first_level.get(var) == Some(level);
                }
            }
        }
    }

    parsed
        .into_iter()
        .map(|(eq, atoms)| {
            let name = atoms
                .into_iter()
                .map(|a| match a {
                    EbAtom::Other(s) => s,
                    EbAtom::Factor {
                        level,
                        var,
                        base,
                        bn,
                        omit,
                    } => {
                        if base {
                            format!("{level}b.{var}")
                        } else if bn && omit {
                            format!("{level}bno.{var}")
                        } else if bn {
                            format!("{level}bn.{var}")
                        } else if omit {
                            format!("{level}o.{var}")
                        } else {
                            format!("{level}.{var}")
                        }
                    }
                })
                .collect::<Vec<_>>()
                .join("#");
            (eq, name)
        })
        .collect()
}

/// Normalize every case-insensitive `oc.` operator prefix (at token start or after whitespace,
/// `(`, or `#`) to canonical `co.` so grouped and interaction operands parse uniformly.
fn normalize_oc_operators(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary =
            i == 0 || matches!(bytes[i - 1], b' ' | b'\t' | b'\n' | b'\r' | b'(' | b'#');
        if at_boundary
            && i + 3 <= bytes.len()
            && bytes[i].eq_ignore_ascii_case(&b'o')
            && bytes[i + 1].eq_ignore_ascii_case(&b'c')
            && bytes[i + 2] == b'.'
        {
            out.push_str("co.");
            i += 3;
            continue;
        }
        let ch = raw[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn prefix_op(op: &str, var: &str) -> String {
    if var.contains('.') {
        format!("{op}{var}")
    } else {
        format!("{op}.{var}")
    }
}

/// The name Stata reports for the omitted plain term `var`: `o.u`, `oL.u`.
fn omitted_term_name(var: &str) -> String {
    prefix_op("o", var)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmittedBase {
    Level(i64),
    NoBase,
}

/// Validate that a flat list of `FvExpandedCol` emits at most one base specification (`#b.` or
/// `bn.`) per categorical variable (matching Stata's `_rmcoll` / second-pass `fvexpand`).
fn check_emitted_bases(cols: &[FvExpandedCol], raw: &str) -> Result<(), SessionError> {
    let mut seen: HashMap<&str, EmittedBase> = HashMap::new();
    for col in cols {
        for atom in &col.atoms {
            let FvExpandedAtom::FactorLevel { var, level, tag } = atom else {
                continue;
            };
            let eb = match tag {
                FvLevelTag::Base => Some(EmittedBase::Level(*level)),
                FvLevelTag::BaseNone | FvLevelTag::BaseNoneOmitted => Some(EmittedBase::NoBase),
                FvLevelTag::Normal | FvLevelTag::Omitted => None,
            };
            if let Some(eb) = eb {
                if let Some(&prev) = seen.get(var.as_str()) {
                    if prev != eb {
                        return Err(SessionError::runtime(
                            198,
                            format!("{raw}: conflicting base specifications for {var}"),
                        ));
                    }
                } else {
                    seen.insert(var.as_str(), eb);
                }
            }
        }
    }
    Ok(())
}

/// Whether `token` is a bare parenthesized group `(...)` whose opening `(` at byte 0 matches
/// the closing `)` at the last byte (not `(a b)#c`, `c.(a b)`, or `ib(freq).g`).
fn is_bare_paren_group(token: &str) -> bool {
    if !token.starts_with('(') || !token.ends_with(')') || token.len() < 2 {
        return false;
    }
    let mut depth = 0usize;
    let last = token.len() - 1;
    for (idx, ch) in token.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && idx != last {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

/// Flatten nested bare parenthesized groups `(...)` inside a top-level bare group while leaving
/// operator-glued groups (`c.(u r)`, `ib(freq).u`, `(2b.u co.r)#1.u`) intact. Empty bare groups
/// (`()`, `(())`) expand to nothing, matching Stata `fvexpand`.
fn flatten_bare_parens(raw: &str) -> Result<Vec<String>, SessionError> {
    let mut out = Vec::new();
    for token in split_varlist_tokens(raw)? {
        if is_bare_paren_group(&token) {
            let inner = token[1..token.len() - 1].trim();
            if inner.is_empty() {
                continue;
            }
            out.extend(flatten_bare_parens(inner)?);
        } else {
            out.push(token);
        }
    }
    Ok(out)
}

/// Resolve an abbreviated variable name against `dataset`; exact, ambiguous, unknown, and
/// time-series names are returned unchanged.
fn resolve_var_abbrev(dataset: &StataDataset, raw: &str) -> String {
    if raw.contains('.') || dataset.variable_index(raw).is_some() {
        return raw.to_string();
    }
    crate::commands::abbreviated_variable_index(dataset, raw)
        .map(|idx| dataset.variables()[idx].name.clone())
        .unwrap_or_else(|_| raw.to_string())
}

fn resolve_atom_abbrev(dataset: &StataDataset, atom: &mut FactorAtom) {
    let (FactorAtom::Continuous { var, .. }
    | FactorAtom::Factor { var, .. }
    | FactorAtom::SingleLevel { var, .. }) = atom;
    if var.contains('.') || dataset.variable_index(var).is_some() {
        return;
    }
    if let Ok(idx) = crate::commands::abbreviated_variable_index(dataset, var) {
        *var = dataset.variables()[idx].name.clone();
    }
}

/// Detect `<prefix>.(<inner>)` where the `.(` opens a trailing parenthesized variable group
/// matching the final `)`.
fn split_prefix_paren_group(raw: &str) -> Option<(&str, &str)> {
    let bytes = raw.as_bytes();
    if bytes.last() != Some(&b')') {
        return None;
    }
    // Scan backwards from the final `)` to find its matching `(`.
    let mut depth = 0usize;
    let mut open_idx = None;
    for i in (0..bytes.len()).rev() {
        match bytes[i] {
            b')' => depth += 1,
            b'(' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    open_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let open = open_idx?;
    if open < 2 || bytes[open - 1] != b'.' {
        return None;
    }
    let prefix = &raw[..open - 1];
    let inner = &raw[open + 1..raw.len() - 1];
    Some((prefix, inner))
}

/// Rewrite a leaf interaction atom's `o.` / `oc.` / `co.` (including TS forms `oL.`, `ocL.`,
/// `coL.`) to canonical `co[ts].`, rejecting `io.` with `r(198)`.
fn normalize_interaction_omission_atom(atom: &str) -> Result<String, SessionError> {
    let Some((ops, rest)) = atom.split_once('.') else {
        return Ok(atom.to_string());
    };
    let lower = ops.to_ascii_lowercase();
    if lower == "io" {
        return Err(SessionError::runtime(
            198,
            format!("{atom}: invalid interaction"),
        ));
    }
    let ts = lower
        .strip_prefix("oc")
        .or_else(|| lower.strip_prefix("co"))
        .or_else(|| lower.strip_prefix('o'));
    match ts {
        Some("") => Ok(format!("co.{rest}")),
        Some(ts) if parse_op_chunk(ts).is_some() => {
            Ok(format!("co{}.{rest}", &ops[ops.len() - ts.len()..]))
        }
        _ => Ok(atom.to_string()),
    }
}

/// Split `norm` on its first `.` at parenthesis depth 0 (so `i(1.5).g` splits as
/// `("i(1.5)", "g")` rather than `("i(1", "5).g")`).
fn split_once_dot_depth0(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => return Some((&s[..idx], &s[idx + 1..])),
            _ => {}
        }
    }
    None
}

/// Parse a Stata factor-level numlist inside `i(<spec>).<var>` (matching black-box Stata 19.5
/// `fvexpand` / `ivreg2` syntax and `r(111)` vs `r(198)` error codes):
/// - Accepts non-negative integers (`0`, `1`, `-0`), ranges `a/b` (ascending or descending, with
///   optional whitespace around `/`), stepped ranges `a(step)b` (non-zero integer `step`, taking
///   `|step|` in direction from `a` toward `b`, with optional whitespace around `(step)`),
///   separated by whitespace and/or single commas (trailing comma allowed).
/// - Rejects `+` signs, letters (`a`, `to`, `1e1`), colons `:`, brackets `[...]`, etc. with
///   `r(111)`, and rejects empty specs, negative integers (`-1`), decimals (`1.5`, `1.0`),
///   zero step (`0(0)2`), missing endpoints (`0/`, `/2`, `0(2)`), leading/double commas with
///   `r(198)`.
fn parse_factor_numlist(
    inner: &str,
    trimmed: &str,
    n_existing_vars: usize,
) -> Result<Vec<i64>, SessionError> {
    // Black-box Stata/SE 19.5 (`c(maxvar) = 5000`, max matsize `11_000`) factor-numlist limits:
    // - > 11_000 elements -> `r(198)` (`numlist has too many elements`)
    // - >= 5_000 unique elements -> `r(907)` (`maxvar too small`)
    // - existing dataset variables + unique levels > 4_991 (Stata/SE `c(maxvar) = 5000` minus
    //   `ivreg2` working tempvars) -> `r(900)` (`no room to add more variables`).
    const MAX_SYNTAX_LEVELS: usize = 11_000;
    const MAXVAR_LEVELS: usize = 5_000;
    const MAX_TOTAL_VARS: usize = 4_990;

    #[derive(Debug, Clone)]
    enum NTok {
        Int(i64),
        Slash,
        LParen,
        RParen,
    }

    let s = inner.trim();
    if s.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("{trimmed}: invalid factor numlist"),
        ));
    }

    // Validate comma placement: no leading comma, no consecutive commas; trailing comma is allowed.
    let mut chunks: Vec<&str> = Vec::new();
    let raw_parts: Vec<&str> = s.split(',').collect();
    for (idx, part) in raw_parts.iter().enumerate() {
        let p = part.trim();
        if p.is_empty() {
            if idx + 1 == raw_parts.len() && idx > 0 {
                // Trailing comma (e.g. `i(0,).g`) is accepted by Stata.
                continue;
            }
            return Err(SessionError::runtime(
                198,
                format!("{trimmed}: invalid factor numlist"),
            ));
        }
        chunks.push(p);
    }
    if chunks.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("{trimmed}: invalid factor numlist"),
        ));
    }

    let mut lvls: Vec<i64> = Vec::new();
    for chunk in chunks {
        let bytes = chunk.as_bytes();
        let mut i = 0usize;
        let mut toks: Vec<NTok> = Vec::new();
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            match b {
                b'/' => {
                    toks.push(NTok::Slash);
                    i += 1;
                }
                b'(' => {
                    toks.push(NTok::LParen);
                    i += 1;
                }
                b')' => {
                    toks.push(NTok::RParen);
                    i += 1;
                }
                b'-' | b'0'..=b'9' | b'.' => {
                    let start = i;
                    if b == b'-' {
                        i += 1;
                        if i >= bytes.len() || (!bytes[i].is_ascii_digit() && bytes[i] != b'.') {
                            return Err(SessionError::runtime(
                                198,
                                format!("{trimmed}: invalid factor level"),
                            ));
                        }
                    }
                    let mut saw_dot = false;
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                        if bytes[i] == b'.' {
                            saw_dot = true;
                        }
                        i += 1;
                    }
                    // Hyphen directly glued after a number (e.g. `1-0`, `0-1`) -> `r(198)`
                    // (`-` is not a range operator in factor numlists).
                    if i < bytes.len() && bytes[i] == b'-' {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: invalid factor numlist"),
                        ));
                    }
                    // Trailing letters/signs glued to a number (e.g. `1e1`, `1a`, `1+2`) -> r(111).
                    if i < bytes.len()
                        && !bytes[i].is_ascii_whitespace()
                        && !matches!(bytes[i], b'/' | b'(' | b')')
                    {
                        return Err(SessionError::runtime(
                            111,
                            format!("{trimmed}: invalid factor numlist"),
                        ));
                    }
                    if saw_dot {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: non-integer factor level"),
                        ));
                    }
                    let num_str = &chunk[start..i];
                    let val: i64 = num_str.parse().map_err(|_| {
                        SessionError::runtime(198, format!("{trimmed}: invalid factor level"))
                    })?;
                    toks.push(NTok::Int(val));
                }
                // Any other character (`+`, letters like `a`/`to`, `:`, `[`, `]`, etc.) -> r(111).
                _ => {
                    return Err(SessionError::runtime(
                        111,
                        format!("{trimmed}: invalid factor numlist"),
                    ));
                }
            }
        }

        let mut pos = 0usize;
        while pos < toks.len() {
            let NTok::Int(a) = toks[pos] else {
                return Err(SessionError::runtime(
                    198,
                    format!("{trimmed}: invalid factor numlist"),
                ));
            };
            if a < 0 {
                return Err(SessionError::runtime(
                    198,
                    format!("{trimmed}: invalid factor level"),
                ));
            }
            pos += 1;
            match toks.get(pos) {
                Some(NTok::Slash) => {
                    pos += 1;
                    let Some(&NTok::Int(b)) = toks.get(pos) else {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: invalid factor range"),
                        ));
                    };
                    if b < 0 {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: invalid factor level"),
                        ));
                    }
                    pos += 1;
                    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                    let count = (hi - lo).saturating_add(1) as usize;
                    if lvls.len().saturating_add(count) > MAX_SYNTAX_LEVELS {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: numlist has too many elements"),
                        ));
                    }
                    for v in lo..=hi {
                        lvls.push(v);
                    }
                }
                Some(NTok::LParen) => {
                    pos += 1;
                    let Some(&NTok::Int(step_raw)) = toks.get(pos) else {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: invalid numlist step"),
                        ));
                    };
                    pos += 1;
                    if !matches!(toks.get(pos), Some(NTok::RParen)) {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: invalid numlist step"),
                        ));
                    }
                    pos += 1;
                    let Some(&NTok::Int(b)) = toks.get(pos) else {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: invalid stepped range endpoint"),
                        ));
                    };
                    if b < 0 || step_raw == 0 {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: invalid factor numlist"),
                        ));
                    }
                    pos += 1;
                    let step = step_raw.unsigned_abs();
                    if a <= b {
                        let mut cur = a as u64;
                        let end = b as u64;
                        while cur <= end {
                            if lvls.len() >= MAX_SYNTAX_LEVELS {
                                return Err(SessionError::runtime(
                                    198,
                                    format!("{trimmed}: numlist has too many elements"),
                                ));
                            }
                            lvls.push(cur as i64);
                            match cur.checked_add(step) {
                                Some(next) => cur = next,
                                None => break,
                            }
                        }
                    } else {
                        let mut cur = a as u64;
                        let end = b as u64;
                        while cur >= end {
                            if lvls.len() >= MAX_SYNTAX_LEVELS {
                                return Err(SessionError::runtime(
                                    198,
                                    format!("{trimmed}: numlist has too many elements"),
                                ));
                            }
                            lvls.push(cur as i64);
                            match cur.checked_sub(step) {
                                Some(next) => cur = next,
                                None => break,
                            }
                        }
                    }
                }
                _ => {
                    if lvls.len() >= MAX_SYNTAX_LEVELS {
                        return Err(SessionError::runtime(
                            198,
                            format!("{trimmed}: numlist has too many elements"),
                        ));
                    }
                    lvls.push(a);
                }
            }
        }
    }

    if lvls.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("{trimmed}: invalid factor numlist"),
        ));
    }
    lvls.sort_unstable();
    lvls.dedup();
    if lvls.len() >= MAXVAR_LEVELS {
        return Err(SessionError::runtime(
            907,
            format!("{trimmed}: maxvar too small"),
        ));
    }
    if n_existing_vars.saturating_add(lvls.len()) > MAX_TOTAL_VARS {
        return Err(SessionError::runtime(
            900,
            format!("{trimmed}: no room to add more variables"),
        ));
    }
    Ok(lvls)
}

/// Parse one non-`#` token or one `#`-interaction operand into `Vec<RawAtom>`, retaining `#bn.`
/// (`SingleMark::BaseNone`), resolving abbreviations, and rejecting `io.`.
fn parse_raw_atoms(
    dataset: &StataDataset,
    raw: &str,
    in_interaction: bool,
) -> Result<Vec<RawAtom>, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("empty factor-variable atom"));
    }
    if is_bare_paren_group(trimmed) {
        let inner = trimmed[1..trimmed.len() - 1].trim();
        if inner.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for member in split_varlist_tokens(inner)? {
            out.extend(parse_raw_atoms(dataset, &member, in_interaction)?);
        }
        return Ok(out);
    }
    if let Some((prefix, inner)) = split_prefix_paren_group(trimmed) {
        let lower_prefix = prefix.to_ascii_lowercase();
        if lower_prefix == "io" {
            return Err(SessionError::runtime(
                198,
                format!("{trimmed}: invalid operator"),
            ));
        }
        let drop_omitted_prefix =
            !in_interaction && matches!(lower_prefix.as_str(), "o" | "co" | "oc");
        let members = split_varlist_tokens(inner)?;
        if members.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for member in members {
            let combined = if drop_omitted_prefix {
                member
            } else {
                format!("{prefix}.{member}")
            };
            out.extend(parse_raw_atoms(dataset, &combined, in_interaction)?);
        }
        return Ok(out);
    }

    // Normalize `oc.` -> `co.` (and `o.`/`oc.`/`co.` -> `co.` inside interactions) and TS ops.
    let norm = if in_interaction {
        normalize_interaction_omission_atom(trimmed)?
    } else {
        match trimmed.get(..3) {
            Some(head) if head.eq_ignore_ascii_case("oc.") => format!("co.{}", &trimmed[3..]),
            _ => trimmed.to_string(),
        }
    };
    let norm = canonical_term(&norm);

    if let Some((op, rhs)) = split_once_dot_depth0(&norm) {
        let lower = op.to_ascii_lowercase();
        if lower == "io" {
            return Err(SessionError::runtime(
                198,
                format!("{trimmed}: invalid operator"),
            ));
        }
        // Support `ib(<arg>).<var>` (`ib(0).g`, `ib(2).g`, `ib(none).g`, rejecting invalid
        // numeric/stepped forms like `ib(+1).g`, `ib(-1).g`, `ib(0(1)1).g` with `r(111)`).
        if lower.starts_with("ib(") && lower.ends_with(')') && !rhs.contains('.') {
            let inner = op[3..op.len() - 1].trim();
            let inner_lc = inner.to_ascii_lowercase();
            if !matches!(inner_lc.as_str(), "first" | "last" | "freq" | "frequent") {
                if inner_lc == "none" {
                    let _ = parse_factor_varlist(&format!("0.{rhs}"))?;
                    let var = resolve_var_abbrev(dataset, rhs);
                    return Ok(vec![RawAtom::Factor {
                        var,
                        base: BaseSpec::None,
                        omitted: false,
                        omitted_levels: Vec::new(),
                    }]);
                }
                if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_digit()) {
                    let level: i64 = inner.parse().map_err(|_| {
                        SessionError::runtime(111, format!("{trimmed}: invalid base level"))
                    })?;
                    let _ = parse_factor_varlist(&format!("0.{rhs}"))?;
                    let var = resolve_var_abbrev(dataset, rhs);
                    return Ok(vec![RawAtom::Factor {
                        var,
                        base: BaseSpec::Level(level),
                        omitted: false,
                        omitted_levels: Vec::new(),
                    }]);
                }
                return Err(SessionError::runtime(
                    111,
                    format!("{trimmed}: invalid base specification"),
                ));
            }
        }
        // Support `o(<numlist>).<var>` (e.g. `o(0 1).g`, `o(0(2)2).g`, `o(99).g`): outside an
        // interaction expands to full `i.<var>` with the listed levels omitted; inside `#`/`##`
        // expands to full `i.<var>` without extra omissions (black-box Stata 19.5 `ivreg2`).
        if lower.starts_with("o(") && lower.ends_with(')') && !rhs.contains('.') {
            let inner = &op[2..op.len() - 1];
            let lvls = parse_factor_numlist(inner, trimmed, dataset.variables().len())?;
            let _ = parse_factor_varlist(&format!("0.{rhs}"))?;
            let var = resolve_var_abbrev(dataset, rhs);
            return Ok(vec![RawAtom::Factor {
                var,
                base: BaseSpec::Default,
                omitted: false,
                omitted_levels: if in_interaction { Vec::new() } else { lvls },
            }]);
        }
        // Support `i(<numlist>).<var>` and `i(<numlist>)o.<var>` (e.g. `i(0(2)2).g`, `i(0/2).g`),
        // expanding into explicit sorted non-negative integer single-level atoms.
        if lower.starts_with("i(") && !rhs.contains('.') {
            let (inner, suffix) = if let Some(inner) =
                op.strip_prefix(|c: char| c.eq_ignore_ascii_case(&'i'))
                && let Some(rest) = inner.strip_prefix('(')
                && let Some(close) = rest.rfind(')')
            {
                (&rest[..close], &rest[close + 1..])
            } else {
                ("", "BAD")
            };
            let suffix_lc = suffix.to_ascii_lowercase();
            if !suffix_lc.is_empty() && suffix_lc != "o" && suffix_lc != "bn" {
                return Err(SessionError::runtime(
                    198,
                    format!("{trimmed}: invalid operator"),
                ));
            }
            let lvls = parse_factor_numlist(inner, trimmed, dataset.variables().len())?;
            let _ = parse_factor_varlist(&format!("0.{rhs}"))?;
            let var = resolve_var_abbrev(dataset, rhs);
            let is_bn = suffix_lc == "bn";
            return Ok(lvls
                .into_iter()
                .enumerate()
                .map(|(idx, level)| RawAtom::SingleLevel {
                    var: var.clone(),
                    level,
                    mark: if is_bn && idx == 0 {
                        SingleMark::BaseNone
                    } else {
                        SingleMark::Plain
                    },
                })
                .collect());
        }
        // Detect `<digits>bn.<var>` directly so `SingleMark::BaseNone` is preserved.
        let digits_end = lower.bytes().take_while(u8::is_ascii_digit).count();
        if digits_end > 0 && &lower[digits_end..] == "bn" && !rhs.contains('.') {
            // Validate identifier syntax via `parse_factor_varlist`.
            let mut parsed = parse_factor_varlist(&norm)?.terms;
            if let Some(term) = parsed.pop()
                && let [FactorAtom::SingleLevel { var, level, .. }] = term.atoms.as_slice()
            {
                return Ok(vec![RawAtom::SingleLevel {
                    var: resolve_var_abbrev(dataset, var),
                    level: *level,
                    mark: SingleMark::BaseNone,
                }]);
            }
        }
    }

    let atoms: Vec<FactorAtom> = if in_interaction {
        let k = parse_factor_varlist(&norm)?.terms.len().max(1);
        parse_factor_varlist(&format!("{norm}#{norm}"))?
            .terms
            .iter()
            .step_by(k)
            .map(|t| t.atoms[0].clone())
            .collect()
    } else {
        parse_factor_varlist(&norm)?
            .terms
            .into_iter()
            .flat_map(|t| t.atoms)
            .collect()
    };

    let mut out = Vec::with_capacity(atoms.len());
    for mut atom in atoms {
        resolve_atom_abbrev(dataset, &mut atom);
        match atom {
            FactorAtom::Continuous { var, omitted, .. } => {
                out.push(RawAtom::Continuous { var, omitted });
            }
            FactorAtom::Factor { var, base, omitted } => {
                out.push(RawAtom::Factor {
                    var,
                    base,
                    omitted,
                    omitted_levels: Vec::new(),
                });
            }
            FactorAtom::SingleLevel {
                var,
                level,
                base,
                base_none,
                omitted,
            } => {
                let mark = if base {
                    SingleMark::Base
                } else if base_none {
                    SingleMark::BaseNone
                } else if omitted {
                    SingleMark::Omitted
                } else {
                    SingleMark::Plain
                };
                out.push(RawAtom::SingleLevel { var, level, mark });
            }
        }
    }
    Ok(out)
}

/// Merge two `BaseSpec` policies within a single binding scope / interaction token.
fn merge_base_policy(
    cur: BaseSpec,
    incoming: BaseSpec,
    ctx: &str,
    var: &str,
) -> Result<BaseSpec, SessionError> {
    if incoming == BaseSpec::Default {
        return Ok(cur);
    }
    if cur == BaseSpec::Default || cur == incoming {
        return Ok(incoming);
    }
    Err(SessionError::runtime(
        198,
        format!("{ctx}: conflicting base specifications for {var}"),
    ))
}

/// Validate repeated same-variable categorical marks inside one `#` / `##` interaction token.
///
/// Exact 144/144 black-box StataNow/SE 19.5 truth table:
/// - Conflicting non-`Default` base policies (`ib0` vs `ib1`, `ib0` vs `ibn`, `0b` vs `1b`,
///   `0b` vs `ibn`, `0bn` vs `0b`, `ib(first)` vs `0b`, etc.) -> `r(198)`.
/// - Left-to-right `has_mark` state:
///   - `SingleLevel(Base | Omitted)` errors `r(198)` if `has_mark` is already `true`, else sets
///     `has_mark = true`.
///   - `Factor(BaseSpec::Level(_))` (`ib#.`) sets `has_mark = true` without erroring if already
///     `true` (so `ib0.g#1o.g` is `r(198)` while `1o.g#ib0.g` and `0b.g#ib0.g` succeed, and
///     `ibn.k#0bn.k#co.r` succeeds).
fn validate_token_factor_marks(
    token: &str,
    operand_combos: &[Vec<Vec<RawAtom>>],
) -> Result<(), SessionError> {
    let mut policy: HashMap<&str, BaseSpec> = HashMap::new();
    let mut has_mark: HashMap<&str, bool> = HashMap::new();
    for atom in operand_combos.iter().flatten().flatten() {
        match atom {
            RawAtom::Factor { var, base, .. } => {
                let p = policy.entry(var.as_str()).or_insert(BaseSpec::Default);
                *p = merge_base_policy(*p, *base, token, var)?;
                if matches!(base, BaseSpec::Level(_)) {
                    has_mark.insert(var.as_str(), true);
                }
            }
            RawAtom::SingleLevel { var, level, mark } => {
                let incoming_pol = match mark {
                    SingleMark::Base => BaseSpec::Level(*level),
                    SingleMark::BaseNone => BaseSpec::None,
                    SingleMark::Plain | SingleMark::Omitted => BaseSpec::Default,
                };
                let p = policy.entry(var.as_str()).or_insert(BaseSpec::Default);
                *p = merge_base_policy(*p, incoming_pol, token, var)?;
                if matches!(mark, SingleMark::Base | SingleMark::Omitted) {
                    let m = has_mark.entry(var.as_str()).or_insert(false);
                    if *m {
                        return Err(SessionError::runtime(
                            198,
                            format!("{token}: invalid interaction"),
                        ));
                    }
                    *m = true;
                }
            }
            RawAtom::Continuous { .. } => {}
        }
    }
    Ok(())
}

/// Recursively parse one `#` / `##` interaction operand into its list of atom-combos, handling
/// arbitrarily nested parentheses (`((g))`, `(((g)))`, `((g h))`, `((g) (h))`, `i.((g))`), empty
/// bare parentheses (`()`, `(())` -> empty list), and nested `#` / `##` inside parens
/// (`((g#h))#k`, `((g##h))#k`, `g#(h##k)`).
fn parse_interaction_operand_combos(
    dataset: &StataDataset,
    raw: &str,
) -> Result<Vec<Vec<RawAtom>>, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("empty interaction operand"));
    }
    if is_bare_paren_group(trimmed) {
        let inner = trimmed[1..trimmed.len() - 1].trim();
        if inner.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for member in split_varlist_tokens(inner)? {
            out.extend(parse_interaction_operand_combos(dataset, &member)?);
        }
        return Ok(out);
    }
    let (sub_ops, sub_ff) = split_interaction_operands_checked(trimmed)?;
    if sub_ops.len() > 1 {
        let mut parsed_sub: Vec<Vec<Vec<RawAtom>>> = Vec::with_capacity(sub_ops.len());
        for sop in &sub_ops {
            parsed_sub.push(parse_interaction_operand_combos(dataset, sop)?);
        }
        let mut seqs: Vec<Vec<usize>> = vec![vec![0]];
        for (i, &full) in sub_ff.iter().enumerate() {
            let crossed: Vec<Vec<usize>> = seqs
                .iter()
                .map(|seq| seq.iter().copied().chain([i + 1]).collect())
                .collect();
            if full {
                seqs.push(vec![i + 1]);
                seqs.extend(crossed);
            } else {
                seqs = crossed;
            }
        }
        let mut out = Vec::new();
        for seq in seqs {
            let mut combos: Vec<Vec<RawAtom>> = vec![Vec::new()];
            for i in seq {
                combos = combos
                    .iter()
                    .flat_map(|prefix| {
                        parsed_sub[i].iter().map(move |sub_combo| {
                            let mut next = prefix.clone();
                            next.extend(sub_combo.iter().cloned());
                            next
                        })
                    })
                    .collect();
            }
            out.extend(combos);
        }
        return Ok(out);
    }
    let atoms = parse_raw_atoms(dataset, trimmed, true)?;
    Ok(atoms.into_iter().map(|a| vec![a]).collect())
}

/// Representative level recorded for a `Factor` slot when a positional mismatch later flips
/// `is_full` from `true` to `false` without any `SingleLevel` for that variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum RepLevel {
    Exact(i64),
    DefaultBase,
}

/// Coordinate for a recorded cell in an interaction (resolved to `i64` once `sample_rows` is known).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CellCoord {
    Exact(i64),
    DefaultBase,
}

#[derive(Debug, Clone)]
struct ContribFactorSlot {
    var: String,
    is_full: bool,
    policy: BaseSpec,
    explicit_levels: Vec<i64>,
    rep_levels: Vec<RepLevel>,
}

#[derive(Debug, Clone)]
enum TokenContrib {
    Plain {
        var: String,
        omitted: bool,
    },
    MainFactor {
        var: String,
        is_full: bool,
        policy: BaseSpec,
        /// `(level, explicit_omitted, explicit_base)`
        levels: Vec<(i64, bool, bool)>,
        /// True when emitted by a `#`/`##` interaction token rather than a standalone main token.
        from_interaction: bool,
    },
    Interaction {
        /// Original factor order as seen in this contribution.
        factors: Vec<ContribFactorSlot>,
        /// Continuous variables in order (repeats preserved, e.g. `c.r#c.r`).
        conts: Vec<String>,
        /// Concrete cells recorded by this contribution: `(coords_in_factors_order, explicit_omit)`.
        /// `Some(omit)` carries an explicit omission decision (first-wins); `None` records only the
        /// representative tuple for `all_not_full` emission without overriding a later explicit mark.
        cells: Vec<(Vec<CellCoord>, Option<bool>)>,
        /// Single-level factor variables whose main effect was emitted by the same `##` token:
        /// when the variable had no prior standalone main effect in the block, resolves to base,
        /// and interacts with another multi-level factor, all cells on that base level are
        /// structurally omitted.
        dh_base_omit_vars: HashSet<String>,
        /// Pure-continuous interaction omission flag (`co.u#co.r`).
        cont_only_omitted: bool,
        /// True when a full factor×continuous interaction (`i.k#co.r`, `ib(freq).k#co.r#k`)
        /// contained an explicitly omitted continuous atom (`co.r`), so later narrowing to
        /// `all_not_full` (`1.k#c.r` / `1.k#co.r`) omits the narrowed cells (`1o.k#co.r`).
        full_had_omitted_cont: bool,
    },
}

/// Left-to-right mark propagation across an uncollapsed interaction combo (each atom tagged with
/// its top-level operand index) for one concrete cell coordinate assignment `chosen_coord`
/// (matching black-box StataNow/SE 19.5 Reviews #5–#8 and all `ib#.` / `co.` / `#o.` interactions).
fn eval_combo_cell_omission(
    combo: &[(usize, RawAtom)],
    chosen_coord: &HashMap<&str, CellCoord>,
    marked_continuous_prefix: &[HashSet<&str>],
    operand_marked_levels: &[HashSet<(&str, i64)>],
    no_base_vars: &HashSet<&str>,
) -> bool {
    let mut f_mark: HashMap<&str, bool> = HashMap::new();
    let mut pending_f_marks: HashSet<(&str, i64)> = HashSet::new();
    let mut c_vars: Vec<&str> = Vec::new();
    let mut c_mark: HashMap<&str, bool> = HashMap::new();
    let mut omit = false;

    for (op_idx, atom) in combo {
        let op_idx = *op_idx;
        for &(mvar, mlvl) in &operand_marked_levels[op_idx] {
            if chosen_coord.get(mvar) == Some(&CellCoord::Exact(mlvl)) {
                if let Some(fm) = f_mark.get_mut(mvar) {
                    *fm = true;
                } else {
                    pending_f_marks.insert((mvar, mlvl));
                }
            }
        }
        match atom {
            RawAtom::Continuous { var, omitted } => {
                let v = var.as_str();
                c_vars.push(v);
                let m = *omitted || marked_continuous_prefix[op_idx].contains(v);
                c_mark.entry(v).and_modify(|cur| *cur |= m).or_insert(m);
                if f_mark.len() + c_vars.len() == 1 {
                    omit = c_mark[v];
                } else {
                    omit = f_mark.values().all(|&b| b) && c_vars.iter().all(|cv| c_mark[cv]);
                    if !omit {
                        for fm in f_mark.values_mut() {
                            *fm = false;
                        }
                        pending_f_marks.clear();
                    }
                }
            }
            RawAtom::Factor {
                var, base, omitted, ..
            } => {
                let v = var.as_str();
                let chosen = chosen_coord.get(v).copied();
                let is_num_base = matches!(
                    (base, chosen),
                    (BaseSpec::Level(b), Some(CellCoord::Exact(l))) if *b == l
                );
                let pending = matches!(
                    chosen,
                    Some(CellCoord::Exact(l)) if pending_f_marks.contains(&(v, l))
                );
                let m = ((*omitted || is_num_base) && !no_base_vars.contains(v)) || pending;
                if let Some(fm) = f_mark.get_mut(v) {
                    *fm |= m;
                    if c_vars.is_empty() {
                        omit = f_mark.len() >= 2 && f_mark.values().all(|&b| b);
                    }
                } else {
                    f_mark.insert(v, m);
                    if f_mark.len() + c_vars.len() == 1 {
                        omit = false;
                    } else {
                        omit = f_mark.values().all(|&b| b) && c_vars.iter().all(|cv| c_mark[cv]);
                        if !omit && !c_vars.is_empty() {
                            for fm in f_mark.values_mut() {
                                *fm = false;
                            }
                            pending_f_marks.clear();
                        }
                    }
                }
            }
            RawAtom::SingleLevel { var, level, mark } => {
                let v = var.as_str();
                let chosen = chosen_coord.get(v).copied();
                let same_level = chosen == Some(CellCoord::Exact(*level));
                let no_base = no_base_vars.contains(v);
                let pending = matches!(
                    chosen,
                    Some(CellCoord::Exact(l)) if pending_f_marks.contains(&(v, l))
                );
                let explicit_mark = match mark {
                    SingleMark::Base => same_level && !no_base,
                    SingleMark::Omitted => same_level,
                    SingleMark::Plain | SingleMark::BaseNone => false,
                };
                let m = explicit_mark || pending;
                if let Some(fm) = f_mark.get_mut(v) {
                    *fm |= m;
                    if c_vars.is_empty() {
                        omit = f_mark.len() >= 2 && f_mark.values().all(|&b| b);
                    }
                } else {
                    f_mark.insert(v, m);
                    if f_mark.len() + c_vars.len() == 1 {
                        omit = false;
                    } else {
                        omit = f_mark.values().all(|&b| b) && c_vars.iter().all(|cv| c_mark[cv]);
                        if !omit && !c_vars.is_empty() {
                            for fm in f_mark.values_mut() {
                                *fm = false;
                            }
                            pending_f_marks.clear();
                        }
                    }
                }
            }
        }
    }
    omit
}

/// Expand one `#` / `##` token into its ordered list of [`TokenContrib`] entries.
fn expand_interaction_token(
    dataset: &StataDataset,
    token: &str,
) -> Result<Vec<TokenContrib>, SessionError> {
    let (operands, full_factorial) = split_interaction_operands_checked(token)?;
    let mut operand_combos: Vec<Vec<Vec<RawAtom>>> = Vec::with_capacity(operands.len());
    for op in &operands {
        operand_combos.push(parse_interaction_operand_combos(dataset, op)?);
    }
    validate_token_factor_marks(token, &operand_combos)?;

    // Left-associative `#` / `##` operand sequences.
    let mut sequences: Vec<Vec<usize>> = vec![vec![0]];
    for (i, &full) in full_factorial.iter().enumerate() {
        let crossed: Vec<Vec<usize>> = sequences
            .iter()
            .map(|seq| seq.iter().copied().chain([i + 1]).collect())
            .collect();
        if full {
            sequences.push(vec![i + 1]);
            sequences.extend(crossed);
        } else {
            sequences = crossed;
        }
    }

    let marked_continuous_all: HashSet<&str> = operand_combos
        .iter()
        .flatten()
        .flatten()
        .filter_map(|atom| match atom {
            RawAtom::Continuous { var, omitted: true } => Some(var.as_str()),
            _ => None,
        })
        .collect();
    let mut marked_continuous_prefix: Vec<HashSet<&str>> = Vec::with_capacity(operand_combos.len());
    let mut running_c: HashSet<&str> = HashSet::new();
    for combos in &operand_combos {
        for atom in combos.iter().flatten() {
            if let RawAtom::Continuous { var, omitted: true } = atom {
                running_c.insert(var.as_str());
            }
        }
        marked_continuous_prefix.push(running_c.clone());
    }
    let operand_marked_levels: Vec<HashSet<(&str, i64)>> = operand_combos
        .iter()
        .map(|combos| {
            combos
                .iter()
                .flatten()
                .filter_map(|atom| match atom {
                    RawAtom::SingleLevel {
                        var,
                        level,
                        mark: SingleMark::Base | SingleMark::Omitted,
                    } => Some((var.as_str(), *level)),
                    RawAtom::Factor {
                        var,
                        base: BaseSpec::Level(b),
                        ..
                    } => Some((var.as_str(), *b)),
                    _ => None,
                })
                .collect()
        })
        .collect();
    // Token-wide factor policies and single-level sets (for `##` propagation such as
    // `1.u#co.r##2b.u`, `ibn.u#1.u##2.u`, `1.u#(2b.u co.r)`).
    let mut token_policy: HashMap<&str, BaseSpec> = HashMap::new();
    let mut token_single_levels: HashMap<&str, Vec<i64>> = HashMap::new();
    let mut token_no_base: HashSet<&str> = HashSet::new();
    for atom in operand_combos.iter().flatten().flatten() {
        match atom {
            RawAtom::Factor { var, base, .. } => {
                if *base != BaseSpec::Default {
                    token_policy.insert(var.as_str(), *base);
                }
                if *base == BaseSpec::None {
                    token_no_base.insert(var.as_str());
                }
            }
            RawAtom::SingleLevel { var, level, mark } => {
                let entry = token_single_levels.entry(var.as_str()).or_default();
                if !entry.contains(level) {
                    entry.push(*level);
                }
                match mark {
                    SingleMark::Base => {
                        token_policy.insert(var.as_str(), BaseSpec::Level(*level));
                    }
                    SingleMark::BaseNone => {
                        token_policy.insert(var.as_str(), BaseSpec::None);
                        token_no_base.insert(var.as_str());
                    }
                    SingleMark::Plain | SingleMark::Omitted => {}
                }
            }
            RawAtom::Continuous { .. } => {}
        }
    }
    for lvls in token_single_levels.values_mut() {
        lvls.sort_unstable();
    }

    // Repeated same-variable factor narrowing inside a `#`/`##` token (`i.h#(2b.h k)`,
    // `(ib0.h 1o.k)#1.h`, `0.h#ibn.g##ib(first).h`, `1.h#c.r##ib2.h`, `ib2.h#c.r##1.h`):
    // whenever a combo repeats a categorical variable `v` at least twice with at least one
    // `SingleLevel`, its narrowed level set (including any leading `ib#` before the first
    // `SingleLevel` in that combo) narrows `v` across sibling combos of the same token.
    let mut same_var_narrowed_levels: HashMap<&str, Vec<i64>> = HashMap::new();
    for seq in &sequences {
        let mut combos: Vec<Vec<&RawAtom>> = vec![Vec::new()];
        for &i in seq {
            combos = combos
                .iter()
                .flat_map(|prefix| {
                    operand_combos[i].iter().map(move |sub| {
                        let mut combo = prefix.clone();
                        combo.extend(sub.iter());
                        combo
                    })
                })
                .collect();
        }
        for combo in combos {
            if combo.len() < 2 {
                continue;
            }
            let mut per_var: HashMap<&str, Vec<&RawAtom>> = HashMap::new();
            for &atom in &combo {
                if atom.is_factor() {
                    per_var.entry(atom.var_name()).or_default().push(atom);
                }
            }
            for (var, atoms) in per_var {
                if atoms.len() < 2
                    || !atoms
                        .iter()
                        .any(|a| matches!(a, RawAtom::SingleLevel { .. }))
                {
                    continue;
                }
                let mut saw_single = false;
                let mut leading_ib: Option<i64> = None;
                let entry = same_var_narrowed_levels.entry(var).or_default();
                for atom in atoms {
                    match atom {
                        RawAtom::Factor { base, .. } => {
                            if let BaseSpec::Level(b) = *base
                                && !saw_single
                            {
                                leading_ib = Some(b);
                            }
                        }
                        RawAtom::SingleLevel { level, .. } => {
                            if !saw_single {
                                saw_single = true;
                                if let Some(b) = leading_ib
                                    && !entry.contains(&b)
                                {
                                    entry.push(b);
                                }
                            }
                            if !entry.contains(level) {
                                entry.push(*level);
                            }
                        }
                        RawAtom::Continuous { .. } => {}
                    }
                }
            }
        }
    }
    for lvls in same_var_narrowed_levels.values_mut() {
        lvls.sort_unstable();
        lvls.dedup();
    }

    // Track per-term contributions within this token so higher-order `##` sequences update
    // earlier same-signature entries (`1.u##co.r#1b.u`, `1.u#co.r##1b.u#co.w`) and same-order
    // siblings OR omission (`(1b.u 1.u)#co.r`), while duplicate plain vars within one `##`
    // (`c.w##c.w`) emit once.
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum WithinTokenKey {
        Plain(String),
        Main(String),
        Inter(BTreeSet<String>, BTreeMap<String, usize>),
    }

    let mut staged: Vec<(WithinTokenKey, usize, TokenContrib)> = Vec::new();
    let mut seen_plain: HashSet<String> = HashSet::new();

    for seq in sequences {
        let mut tagged_combos: Vec<Vec<(usize, RawAtom)>> = vec![Vec::new()];
        for &i in &seq {
            tagged_combos = tagged_combos
                .iter()
                .flat_map(|prefix| {
                    operand_combos[i].iter().map(move |sub| {
                        let mut combo = prefix.clone();
                        combo.extend(sub.iter().cloned().map(|a| (i, a)));
                        combo
                    })
                })
                .collect();
        }
        for tagged_combo in tagged_combos {
            let combo: Vec<RawAtom> = tagged_combo.iter().map(|(_, a)| a.clone()).collect();
            let combo_ord = combo.len();
            let has_factor = combo.iter().any(RawAtom::is_factor);
            if !has_factor {
                if combo.len() == 1 {
                    let var = combo[0].var_name().to_string();
                    if seen_plain.insert(var.clone()) {
                        staged.push((
                            WithinTokenKey::Plain(var.clone()),
                            combo_ord,
                            TokenContrib::Plain {
                                var,
                                omitted: false,
                            },
                        ));
                    }
                } else {
                    let omit = combo.iter().all(|atom| match atom {
                        RawAtom::Continuous { var, .. } => {
                            marked_continuous_all.contains(var.as_str())
                        }
                        _ => false,
                    });
                    let conts: Vec<String> =
                        combo.iter().map(|a| a.var_name().to_string()).collect();
                    let mut cont_counts = BTreeMap::new();
                    for c in &conts {
                        *cont_counts.entry(c.clone()).or_insert(0) += 1;
                    }
                    let key = WithinTokenKey::Inter(BTreeSet::new(), cont_counts);
                    let contrib = TokenContrib::Interaction {
                        factors: Vec::new(),
                        conts,
                        cells: Vec::new(),
                        dh_base_omit_vars: HashSet::new(),
                        cont_only_omitted: omit,
                        full_had_omitted_cont: false,
                    };
                    if let Some((_, prev_ord, prev)) = staged.iter_mut().find(|(k, _, _)| *k == key)
                    {
                        if let TokenContrib::Interaction {
                            cont_only_omitted: prev_omit,
                            ..
                        } = prev
                        {
                            if combo_ord > *prev_ord {
                                *prev_ord = combo_ord;
                                *prev_omit = omit;
                            } else if combo_ord == *prev_ord {
                                *prev_omit |= omit;
                            }
                        }
                    } else {
                        staged.push((key, combo_ord, contrib));
                    }
                }
                continue;
            }

            // Collapse repeated categorical variables while preserving first-seen factor order.
            struct TempSlot {
                var: String,
                is_full: bool,
                policy: BaseSpec,
                explicit_levels: Vec<i64>,
                rep_levels: Vec<RepLevel>,
                saw_single_level: bool,
                leading_ib_level: Option<i64>,
                explicit_base_level: Option<i64>,
            }
            let mut slots: Vec<TempSlot> = Vec::new();
            let mut conts: Vec<String> = Vec::new();
            for atom in &combo {
                match atom {
                    RawAtom::Continuous { var, .. } => {
                        conts.push(var.clone());
                    }
                    RawAtom::Factor { var, base, .. } => {
                        let rep = match base {
                            BaseSpec::Level(b) => RepLevel::Exact(*b),
                            _ => RepLevel::DefaultBase,
                        };
                        if let Some(s) = slots.iter_mut().find(|s| s.var == *var) {
                            if *base != BaseSpec::Default {
                                s.policy = *base;
                            }
                            if let BaseSpec::Level(b) = *base {
                                s.explicit_base_level = Some(b);
                                if !s.saw_single_level {
                                    s.leading_ib_level = Some(b);
                                }
                            }
                            if !s.rep_levels.contains(&rep) {
                                s.rep_levels.push(rep);
                            }
                        } else {
                            slots.push(TempSlot {
                                var: var.clone(),
                                is_full: true,
                                policy: *base,
                                explicit_levels: Vec::new(),
                                rep_levels: vec![rep],
                                saw_single_level: false,
                                leading_ib_level: match *base {
                                    BaseSpec::Level(b) => Some(b),
                                    _ => None,
                                },
                                explicit_base_level: match *base {
                                    BaseSpec::Level(b) => Some(b),
                                    _ => None,
                                },
                            });
                        }
                    }
                    RawAtom::SingleLevel { var, level, mark } => {
                        let pol = match mark {
                            SingleMark::Base => BaseSpec::Level(*level),
                            SingleMark::BaseNone => BaseSpec::None,
                            SingleMark::Plain | SingleMark::Omitted => BaseSpec::Default,
                        };
                        if let Some(s) = slots.iter_mut().find(|s| s.var == *var) {
                            s.is_full = false;
                            if !s.saw_single_level {
                                s.saw_single_level = true;
                                if let Some(b) = s.leading_ib_level
                                    && !s.explicit_levels.contains(&b)
                                {
                                    s.explicit_levels.push(b);
                                }
                            }
                            if !s.explicit_levels.contains(level) {
                                s.explicit_levels.push(*level);
                            }
                            if pol != BaseSpec::Default {
                                s.policy = pol;
                            }
                            if *mark == SingleMark::Base {
                                s.explicit_base_level = Some(*level);
                            }
                        } else {
                            slots.push(TempSlot {
                                var: var.clone(),
                                is_full: false,
                                policy: pol,
                                explicit_levels: vec![*level],
                                rep_levels: Vec::new(),
                                saw_single_level: true,
                                leading_ib_level: None,
                                explicit_base_level: (*mark == SingleMark::Base).then_some(*level),
                            });
                        }
                    }
                }
            }

            // Propagate token-wide factor policies, grouped same-variable narrowings, and
            // single-level sets into collapsed slots.
            for s in &mut slots {
                if let Some(&tp) = token_policy.get(s.var.as_str())
                    && s.policy == BaseSpec::Default
                {
                    s.policy = tp;
                }
                if let Some(narrowed) = same_var_narrowed_levels.get(s.var.as_str()) {
                    s.is_full = false;
                    for &lvl in narrowed {
                        if !s.explicit_levels.contains(&lvl) {
                            s.explicit_levels.push(lvl);
                        }
                    }
                    s.explicit_levels.sort_unstable();
                } else if !s.is_full {
                    if let Some(tok_lvls) = token_single_levels.get(s.var.as_str()) {
                        for &lvl in tok_lvls {
                            if !s.explicit_levels.contains(&lvl) {
                                s.explicit_levels.push(lvl);
                            }
                        }
                    }
                    s.explicit_levels.sort_unstable();
                } else if let BaseSpec::Level(b) = s.policy {
                    s.explicit_levels.push(b);
                }
            }

            // Collapsed 1-variable main effect (e.g. `i.h#2.h`, `1.g#2.g`, `1o.k#ib0.k`, `1.u##1b.u`).
            if slots.len() == 1 && conts.is_empty() {
                let s = &slots[0];
                let key = WithinTokenKey::Main(s.var.clone());
                let base_lvl = match s.policy {
                    BaseSpec::Level(b) => Some(b),
                    _ => s.explicit_base_level,
                };
                let levels: Vec<(i64, bool, bool)> = if s.is_full {
                    Vec::new()
                } else {
                    s.explicit_levels
                        .iter()
                        .map(|&l| {
                            let is_b =
                                base_lvl == Some(l) && !token_no_base.contains(s.var.as_str());
                            (l, is_b, is_b)
                        })
                        .collect()
                };
                let contrib = TokenContrib::MainFactor {
                    var: s.var.clone(),
                    is_full: s.is_full,
                    policy: s.policy,
                    levels,
                    from_interaction: true,
                };
                if let Some((_, prev_ord, prev)) = staged.iter_mut().find(|(k, _, _)| *k == key) {
                    if let (
                        TokenContrib::MainFactor {
                            is_full: pf,
                            policy: pp,
                            levels: pl,
                            ..
                        },
                        TokenContrib::MainFactor {
                            is_full: nf,
                            policy: np,
                            levels: nl,
                            ..
                        },
                    ) = (prev, contrib)
                    {
                        if np != BaseSpec::Default {
                            *pp = np;
                        }
                        if !nf {
                            if *pf {
                                *pf = false;
                                if let BaseSpec::Level(b) = *pp
                                    && !nl.iter().any(|(l, _, _)| *l == b)
                                {
                                    pl.push((b, true, true));
                                }
                            }
                            for (l, o, b) in nl {
                                if let Some(ex) = pl.iter_mut().find(|(el, _, _)| *el == l) {
                                    ex.1 |= o;
                                    ex.2 |= b;
                                } else {
                                    pl.push((l, o, b));
                                }
                            }
                            pl.sort_by_key(|(l, _, _)| *l);
                        }
                        *prev_ord = (*prev_ord).max(combo_ord);
                    }
                } else {
                    staged.push((key, combo_ord, contrib));
                }
                continue;
            }

            // Interaction with >= 1 factor slot and (len(factors) >= 2 or !conts.is_empty()).
            let any_full = slots.iter().any(|s| s.is_full);
            let any_full_explicit_num_base = slots
                .iter()
                .any(|s| s.is_full && matches!(s.policy, BaseSpec::Level(_)));

            let mut cells: Vec<(Vec<CellCoord>, Option<bool>)> = Vec::new();
            if !any_full || any_full_explicit_num_base {
                let mut coord_choices: Vec<Vec<CellCoord>> = vec![Vec::new()];
                for s in &slots {
                    let opts: Vec<CellCoord> = if !s.is_full {
                        s.explicit_levels
                            .iter()
                            .copied()
                            .map(CellCoord::Exact)
                            .collect()
                    } else if let BaseSpec::Level(b) = s.policy {
                        vec![CellCoord::Exact(b)]
                    } else {
                        vec![CellCoord::DefaultBase]
                    };
                    coord_choices = coord_choices
                        .iter()
                        .flat_map(|prefix| {
                            opts.iter().map(move |&opt| {
                                let mut next = prefix.clone();
                                next.push(opt);
                                next
                            })
                        })
                        .collect();
                }
                for coords in coord_choices {
                    let mut coord_map: HashMap<&str, CellCoord> = HashMap::new();
                    for (s, &c) in slots.iter().zip(coords.iter()) {
                        coord_map.insert(s.var.as_str(), c);
                    }
                    let omit = eval_combo_cell_omission(
                        &tagged_combo,
                        &coord_map,
                        &marked_continuous_prefix,
                        &operand_marked_levels,
                        &token_no_base,
                    );
                    cells.push((coords, Some(omit)));
                }
            }

            let contrib_factors: Vec<ContribFactorSlot> = slots
                .into_iter()
                .map(|s| ContribFactorSlot {
                    var: s.var,
                    is_full: s.is_full,
                    policy: s.policy,
                    explicit_levels: s.explicit_levels,
                    rep_levels: s.rep_levels,
                })
                .collect();
            let fset: BTreeSet<String> = contrib_factors.iter().map(|s| s.var.clone()).collect();
            let mut ccounts: BTreeMap<String, usize> = BTreeMap::new();
            for c in &conts {
                *ccounts.entry(c.clone()).or_insert(0) += 1;
            }
            let key = WithinTokenKey::Inter(fset, ccounts);
            let full_had_omitted_cont = any_full
                && !conts.is_empty()
                && tagged_combo
                    .iter()
                    .any(|(_, a)| matches!(a, RawAtom::Continuous { omitted: true, .. }));
            let contrib = TokenContrib::Interaction {
                factors: contrib_factors,
                conts,
                cells,
                dh_base_omit_vars: HashSet::new(),
                cont_only_omitted: false,
                full_had_omitted_cont,
            };

            if let Some((_, prev_ord, prev)) = staged.iter_mut().find(|(k, _, _)| *k == key) {
                if let (
                    TokenContrib::Interaction {
                        factors: pf,
                        cells: pcells,
                        ..
                    },
                    TokenContrib::Interaction {
                        factors: nf,
                        cells: ncells,
                        ..
                    },
                ) = (prev, contrib)
                {
                    // When a higher-order `##` sequence collapses onto an earlier lower-order
                    // interaction (`1.u##1b.id#1b.u`), adopt the higher-order sequence's canonical
                    // factor order (`u#id`, not `id#u`).
                    if combo_ord > *prev_ord && pf.len() == nf.len() {
                        let new_order_from_old: Vec<usize> = nf
                            .iter()
                            .map(|ns| pf.iter().position(|ps| ps.var == ns.var).unwrap_or(0))
                            .collect();
                        let old_pf = std::mem::take(pf);
                        for &oi in &new_order_from_old {
                            pf.push(old_pf[oi].clone());
                        }
                        for (coords, _) in pcells.iter_mut() {
                            let reordered: Vec<CellCoord> =
                                new_order_from_old.iter().map(|&oi| coords[oi]).collect();
                            *coords = reordered;
                        }
                    }
                    // Within one `#`/`##` token, merge `is_full`, policy, and levels by variable
                    // name (`0.k##i.g##ibn.k`, `2.g##ibn.k##i.g`).
                    for ns in &nf {
                        if let Some(ps) = pf.iter_mut().find(|s| s.var == ns.var) {
                            ps.is_full &= ns.is_full;
                            if ns.policy != BaseSpec::Default {
                                ps.policy = ns.policy;
                            }
                            for &l in &ns.explicit_levels {
                                if !ps.explicit_levels.contains(&l) {
                                    ps.explicit_levels.push(l);
                                }
                            }
                            ps.explicit_levels.sort_unstable();
                            for &r in &ns.rep_levels {
                                if !ps.rep_levels.contains(&r) {
                                    ps.rep_levels.push(r);
                                }
                            }
                        }
                    }
                    // Map incoming cell coordinates into `pf`'s canonical factor order.
                    let remap: Vec<usize> = pf
                        .iter()
                        .map(|ps| nf.iter().position(|ns| ns.var == ps.var).unwrap_or(0))
                        .collect();
                    for (ncoords, nomit) in ncells {
                        let mapped: Vec<CellCoord> =
                            remap.iter().map(|&idx| ncoords[idx]).collect();
                        if let Some(ex) = pcells.iter_mut().find(|(c, _)| *c == mapped) {
                            if let Some(no) = nomit {
                                if combo_ord > *prev_ord {
                                    ex.1 = Some(no);
                                } else if combo_ord == *prev_ord {
                                    ex.1 = Some(ex.1.unwrap_or(false) || no);
                                } else if ex.1.is_none() {
                                    ex.1 = Some(no);
                                }
                            }
                        } else {
                            pcells.push((mapped, nomit));
                        }
                    }
                    if combo_ord > *prev_ord {
                        *prev_ord = combo_ord;
                    }
                }
            } else {
                staged.push((key, combo_ord, contrib));
            }
        }
    }

    // After within-token merging, any interaction contribution that is still `mixed_full` (at
    // least one `is_full` slot and at least one `!is_full` slot) records its representative
    // `(coords, None)` tuple(s) so cross-token merges with another single-level interaction emit
    // those representative cells (`1.g#2.h 0.h#ibn.g`, `3o.g#0o.k i.g#0o.k`) without `all_full`
    // contributions polluting `cells`.
    for (_, _, contrib) in &mut staged {
        if let TokenContrib::Interaction { factors, cells, .. } = contrib
            && factors.iter().any(|s| s.is_full)
            && factors.iter().any(|s| !s.is_full)
        {
            let mut coord_choices: Vec<Vec<CellCoord>> = vec![Vec::new()];
            for s in factors.iter() {
                let opts: Vec<CellCoord> = if !s.is_full {
                    s.explicit_levels
                        .iter()
                        .copied()
                        .map(CellCoord::Exact)
                        .collect()
                } else if let BaseSpec::Level(b) = s.policy {
                    vec![CellCoord::Exact(b)]
                } else {
                    vec![CellCoord::DefaultBase]
                };
                coord_choices = coord_choices
                    .iter()
                    .flat_map(|prefix| {
                        opts.iter().map(move |&opt| {
                            let mut next = prefix.clone();
                            next.push(opt);
                            next
                        })
                    })
                    .collect();
            }
            for coords in coord_choices {
                if !cells.iter().any(|(c, _)| *c == coords) {
                    cells.push((coords, None));
                }
            }
        }
    }

    if full_factorial.iter().any(|&f| f) {
        let mut seen_mains: HashSet<String> = HashSet::new();
        for (k, _, contrib) in &mut staged {
            if let WithinTokenKey::Main(v) = k {
                seen_mains.insert(v.clone());
                continue;
            }
            if let TokenContrib::Interaction {
                factors,
                dh_base_omit_vars,
                ..
            } = contrib
            {
                for s in factors.iter() {
                    if !s.is_full && s.explicit_levels.len() == 1 && seen_mains.contains(&s.var) {
                        dh_base_omit_vars.insert(s.var.clone());
                    }
                }
            }
        }
    }

    Ok(staged.into_iter().map(|(_, _, c)| c).collect())
}

// ---------------------------------------------------------------------------------------------
// Stateful `fvexpand` binding engine (Hypothesis X + exact Stata term/cell merging)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Default)]
struct FvBlockState {
    seen_vars: HashSet<(bool, String)>,
    factor_policy: HashMap<String, BaseSpec>,
    /// Set ONLY on the first occurrence of categorical variable `var` in this block:
    /// `Some(b)` if that first occurrence was a standalone (non-`#`/`##`) full-factor `ib<b>.<var>`,
    /// else `None`. Only then is an absent base level `b` injected into full-factor expansions in
    /// this block (matching black-box Stata `fvexpand`).
    first_standalone_ib: HashMap<String, Option<i64>>,
}

#[derive(Debug, Clone)]
struct MainLevelFlags {
    explicit_omitted: bool,
    explicit_base: bool,
}

#[derive(Debug, Clone)]
struct InterSlotState {
    var: String,
    block_id: usize,
    is_full: bool,
    has_single_level: bool,
    explicit_levels: BTreeSet<i64>,
    rep_levels: Vec<RepLevel>,
    /// Representative levels contributed by a cross-token `mixed_full` interaction (`2.k#i.g 2.g#ibn.k`).
    mixed_rep_levels: Vec<RepLevel>,
}

#[derive(Debug, Clone)]
enum FvTerm {
    Plain {
        var: String,
        omitted: bool,
        block_id: usize,
    },
    MainFactor {
        var: String,
        block_id: usize,
        is_full: bool,
        leading_explicit_base: Option<i64>,
        levels: BTreeMap<i64, MainLevelFlags>,
        /// True if created or updated by a standalone (non-`#`/`##`) main-effect token.
        from_plain_main: bool,
        /// True if originally created as a full factor (`is_full: true`, e.g. `co.h##k`) before
        /// a later single-level token narrowed `is_full` to `false`.
        originally_full: bool,
    },
    Interaction {
        origin_block: usize,
        factor_slots: Vec<InterSlotState>,
        conts: Vec<(String, usize)>,
        /// Ordered list of recorded cells `(coords_in_factor_slots_order, explicit_omit)`
        /// (first explicit `Some` decision wins).
        cells: Vec<(Vec<CellCoord>, Option<bool>)>,
        dh_base_omit_vars: HashSet<String>,
        cont_only_omitted: bool,
        full_had_omitted_cont: bool,
    },
}

struct FvParsedState {
    blocks: Vec<FvBlockState>,
    terms: Vec<FvTerm>,
    /// Next-paren main-level seed left when a `#`/`##` token emits a non-full main effect for a
    /// categorical variable that already appeared in its resolved block (black-box Stata `fvexpand`).
    next_paren_main_seed: HashMap<String, (BTreeSet<i64>, BaseSpec)>,
    /// Seeded main levels consumed by `(var, paren_block_id)` when that paren first touched `var`.
    seeded_block_main: HashMap<(String, usize), BTreeSet<i64>>,
}

impl FvParsedState {
    fn referenced_vars(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let mut push = |v: &str| {
            if seen.insert(v.to_string()) {
                out.push(v.to_string());
            }
        };
        for term in &self.terms {
            match term {
                FvTerm::Plain { var, .. } | FvTerm::MainFactor { var, .. } => push(var),
                FvTerm::Interaction {
                    factor_slots,
                    conts,
                    ..
                } => {
                    for s in factor_slots {
                        push(&s.var);
                    }
                    for (c, _) in conts {
                        push(c);
                    }
                }
            }
        }
        out
    }

    fn resolve_var_block(
        &self,
        in_paren: Option<usize>,
        max_paren: usize,
        is_factor: bool,
        var: &str,
    ) -> usize {
        if let Some(pid) = in_paren {
            return pid;
        }
        let key = (is_factor, var.to_string());
        if max_paren > 0 {
            for k in (0..max_paren).rev() {
                if self.blocks[k].seen_vars.contains(&key) {
                    return k;
                }
            }
            if self.blocks[max_paren].seen_vars.contains(&key) {
                return max_paren;
            }
        }
        0
    }

    fn set_block_policy(
        &mut self,
        block_id: usize,
        var: &str,
        policy: BaseSpec,
        raw: &str,
    ) -> Result<(), SessionError> {
        let entry = self.blocks[block_id]
            .factor_policy
            .entry(var.to_string())
            .or_insert(BaseSpec::Default);
        *entry = merge_base_policy(*entry, policy, raw, var)?;
        Ok(())
    }

    fn consume_paren_seed(&mut self, pid: usize, var: &str, raw: &str) -> Result<(), SessionError> {
        if !self.blocks[pid]
            .seen_vars
            .contains(&(true, var.to_string()))
            && let Some((seed_lvls, seed_pol)) = self.next_paren_main_seed.remove(var)
        {
            self.seeded_block_main
                .insert((var.to_string(), pid), seed_lvls);
            if seed_pol != BaseSpec::Default {
                self.set_block_policy(pid, var, seed_pol, raw)?;
            }
        }
        Ok(())
    }

    fn apply_contrib(
        &mut self,
        in_paren: Option<usize>,
        max_paren: usize,
        pre_token_seen: &[HashSet<(bool, String)>],
        contrib: TokenContrib,
        raw: &str,
    ) -> Result<(), SessionError> {
        match contrib {
            TokenContrib::Plain { var, omitted } => {
                let bid = self.resolve_var_block(in_paren, max_paren, false, &var);
                self.blocks[bid].seen_vars.insert((false, var.clone()));
                self.terms.push(FvTerm::Plain {
                    var,
                    omitted,
                    block_id: bid,
                });
            }
            TokenContrib::MainFactor {
                var,
                is_full,
                policy,
                levels,
                from_interaction,
            } => {
                let bid = self.resolve_var_block(in_paren, max_paren, true, &var);
                if let Some(pid) = in_paren {
                    self.consume_paren_seed(pid, &var, raw)?;
                }
                let already_in_block = pre_token_seen[bid].contains(&(true, var.clone()));
                if from_interaction && !is_full && already_in_block {
                    let seed_lvls: BTreeSet<i64> = levels.iter().map(|(l, _, _)| *l).collect();
                    let seed_pol = match policy {
                        BaseSpec::None | BaseSpec::Level(_) => policy,
                        _ => BaseSpec::Default,
                    };
                    self.next_paren_main_seed
                        .entry(var.clone())
                        .or_insert((seed_lvls, seed_pol));
                }
                self.blocks[bid].seen_vars.insert((true, var.clone()));
                self.blocks[bid]
                    .first_standalone_ib
                    .entry(var.clone())
                    .or_insert_with(|| {
                        if !from_interaction
                            && is_full
                            && let BaseSpec::Level(b) = policy
                        {
                            Some(b)
                        } else {
                            None
                        }
                    });
                let first_ib = self.blocks[bid]
                    .first_standalone_ib
                    .get(&var)
                    .copied()
                    .flatten();
                self.set_block_policy(bid, &var, policy, raw)?;

                if let Some(FvTerm::MainFactor {
                    is_full: ef,
                    leading_explicit_base: elb,
                    levels: elvls,
                    from_plain_main,
                    ..
                }) = self.terms.iter_mut().find(|t| {
                    matches!(t, FvTerm::MainFactor { var: v, block_id: b, .. } if *v == var && *b == bid)
                }) {
                    if !from_interaction {
                        *from_plain_main = true;
                    }
                    if is_full {
                        if *ef
                            && let Some(b) = first_ib
                        {
                            *elb = Some(b);
                        }
                        for (lvl, omit, base) in levels {
                            elvls
                                .entry(lvl)
                                .and_modify(|f| {
                                    f.explicit_omitted |= omit;
                                    f.explicit_base |= base;
                                })
                                .or_insert(MainLevelFlags {
                                    explicit_omitted: omit,
                                    explicit_base: base,
                                });
                        }
                    } else {
                        if *ef {
                            *ef = false;
                            if let Some(b) = *elb {
                                elvls.entry(b).or_insert(MainLevelFlags {
                                    explicit_omitted: false,
                                    explicit_base: true,
                                });
                            }
                        }
                        for (lvl, omit, base) in levels {
                            elvls
                                .entry(lvl)
                                .and_modify(|f| {
                                    f.explicit_omitted |= omit;
                                    f.explicit_base |= base;
                                })
                                .or_insert(MainLevelFlags {
                                    explicit_omitted: omit,
                                    explicit_base: base,
                                });
                        }
                    }
                } else {
                    let mut lvl_map = BTreeMap::new();
                    let seeded = self.seeded_block_main.get(&(var.clone(), bid)).cloned();
                    let effective_is_full = if let Some(seed_lvls) = seeded {
                        for lvl in seed_lvls {
                            lvl_map.insert(
                                lvl,
                                MainLevelFlags {
                                    explicit_omitted: false,
                                    explicit_base: false,
                                },
                            );
                        }
                        false
                    } else {
                        is_full
                    };
                    if !is_full || !levels.is_empty() {
                        for (lvl, omit, base) in levels {
                            lvl_map
                                .entry(lvl)
                                .and_modify(|f| {
                                    f.explicit_omitted |= omit;
                                    f.explicit_base |= base;
                                })
                                .or_insert(MainLevelFlags {
                                    explicit_omitted: omit,
                                    explicit_base: base,
                                });
                        }
                    }
                    let leading_explicit_base = if effective_is_full { first_ib } else { None };
                    self.terms.push(FvTerm::MainFactor {
                        var,
                        block_id: bid,
                        is_full: effective_is_full,
                        leading_explicit_base,
                        levels: lvl_map,
                        from_plain_main: !from_interaction,
                        originally_full: effective_is_full,
                    });
                }
            }
            TokenContrib::Interaction {
                factors,
                conts,
                cells,
                dh_base_omit_vars,
                cont_only_omitted,
                full_had_omitted_cont,
            } => {
                let fset: BTreeSet<&str> = factors.iter().map(|s| s.var.as_str()).collect();
                let mut ccounts: BTreeMap<&str, usize> = BTreeMap::new();
                for c in &conts {
                    *ccounts.entry(c.as_str()).or_insert(0) += 1;
                }

                // Filter `dh_base_omit_vars` against any standalone or full main effect already
                // present BEFORE the current token (`2.g 1.g##i.h` and `co.h##k i.g##1b.k` do not
                // omit; `2b.g##h`, `1.g##i.h 2.g`, `1o.g##3.g 0.g##i.h`, and `1.g#2.g 0.g##i.h` do).
                let has_plain_main = |terms: &[FvTerm], var: &str, bid: usize| -> bool {
                    pre_token_seen[bid].contains(&(true, var.to_string()))
                        && terms.iter().any(|t| {
                            matches!(
                                t,
                                FvTerm::MainFactor {
                                    var: v,
                                    block_id: b,
                                    originally_full,
                                    from_plain_main,
                                    ..
                                } if v == var && *b == bid && (*from_plain_main || *originally_full)
                            )
                        })
                };

                // Inside `(...)`, merge only within `origin_block == pid`; outside parens,
                // merge with the FIRST matching interaction term (black-box Stata `fvexpand`).
                let existing_idx = self.terms.iter().position(|t| match t {
                    FvTerm::Interaction {
                        origin_block,
                        factor_slots,
                        conts: econts,
                        ..
                    } => {
                        if let Some(pid) = in_paren
                            && *origin_block != pid
                        {
                            return false;
                        }
                        if factor_slots.len() != factors.len() || econts.len() != conts.len() {
                            return false;
                        }
                        let efset: BTreeSet<&str> =
                            factor_slots.iter().map(|s| s.var.as_str()).collect();
                        if efset != fset {
                            return false;
                        }
                        let mut ecc: BTreeMap<&str, usize> = BTreeMap::new();
                        for (c, _) in econts {
                            *ecc.entry(c.as_str()).or_insert(0) += 1;
                        }
                        ecc == ccounts
                    }
                    _ => false,
                });

                if let Some(idx) = existing_idx {
                    let filtered_dh: HashSet<String> =
                        if let FvTerm::Interaction { factor_slots, .. } = &self.terms[idx] {
                            dh_base_omit_vars
                                .into_iter()
                                .filter(|v| {
                                    factor_slots.iter().find(|s| s.var == *v).is_some_and(|s| {
                                        !has_plain_main(&self.terms, v, s.block_id)
                                    })
                                })
                                .collect()
                        } else {
                            HashSet::new()
                        };
                    // Collect `(block_id, var, policy)` updates first to satisfy borrow checker.
                    let mut policy_updates: Vec<(usize, String, BaseSpec)> = Vec::new();
                    if let FvTerm::Interaction {
                        factor_slots,
                        cells: ecells,
                        dh_base_omit_vars: edh,
                        ..
                    } = &mut self.terms[idx]
                    {
                        edh.extend(filtered_dh);
                        let incoming_mixed_full =
                            factors.iter().any(|s| s.is_full) && factors.iter().any(|s| !s.is_full);
                        // Positional `is_full` intersection across separate tokens.
                        for (es, ns) in factor_slots.iter_mut().zip(factors.iter()) {
                            es.is_full &= ns.is_full;
                        }
                        for ns in &factors {
                            if let Some(es) = factor_slots.iter_mut().find(|s| s.var == ns.var) {
                                if !ns.is_full {
                                    es.has_single_level = true;
                                }
                                es.explicit_levels
                                    .extend(ns.explicit_levels.iter().copied());
                                for &r in &ns.rep_levels {
                                    if !es.rep_levels.contains(&r) {
                                        es.rep_levels.push(r);
                                    }
                                    if incoming_mixed_full
                                        && ns.is_full
                                        && !es.mixed_rep_levels.contains(&r)
                                    {
                                        es.mixed_rep_levels.push(r);
                                    }
                                }
                                policy_updates.push((es.block_id, ns.var.clone(), ns.policy));
                            }
                        }
                        let remap: Vec<usize> = factor_slots
                            .iter()
                            .map(|es| factors.iter().position(|ns| ns.var == es.var).unwrap_or(0))
                            .collect();
                        for (ncoords, nomit) in cells {
                            let mapped: Vec<CellCoord> =
                                remap.iter().map(|&i| ncoords[i]).collect();
                            if let Some(ex) = ecells.iter_mut().find(|(c, _)| *c == mapped) {
                                if ex.1.is_none() {
                                    ex.1 = nomit;
                                }
                            } else {
                                ecells.push((mapped, nomit));
                            }
                        }
                    }
                    for (bid, var, pol) in policy_updates {
                        self.set_block_policy(bid, &var, pol, raw)?;
                    }
                } else {
                    let mut slot_states = Vec::with_capacity(factors.len());
                    let mut filtered_dh = HashSet::new();
                    for f in factors {
                        let bid = self.resolve_var_block(in_paren, max_paren, true, &f.var);
                        if let Some(pid) = in_paren {
                            self.consume_paren_seed(pid, &f.var, raw)?;
                        }
                        if dh_base_omit_vars.contains(&f.var)
                            && !has_plain_main(&self.terms, &f.var, bid)
                        {
                            filtered_dh.insert(f.var.clone());
                        }
                        self.blocks[bid].seen_vars.insert((true, f.var.clone()));
                        self.blocks[bid]
                            .first_standalone_ib
                            .entry(f.var.clone())
                            .or_insert(None);
                        self.set_block_policy(bid, &f.var, f.policy, raw)?;
                        slot_states.push(InterSlotState {
                            var: f.var,
                            block_id: bid,
                            is_full: f.is_full,
                            has_single_level: !f.is_full,
                            explicit_levels: f.explicit_levels.into_iter().collect(),
                            rep_levels: f.rep_levels,
                            mixed_rep_levels: Vec::new(),
                        });
                    }
                    let mut bound_conts = Vec::with_capacity(conts.len());
                    for c in conts {
                        let bid = self.resolve_var_block(in_paren, max_paren, false, &c);
                        self.blocks[bid].seen_vars.insert((false, c.clone()));
                        bound_conts.push((c, bid));
                    }
                    self.terms.push(FvTerm::Interaction {
                        origin_block: in_paren.unwrap_or(0),
                        factor_slots: slot_states,
                        conts: bound_conts,
                        cells,
                        dh_base_omit_vars: filtered_dh,
                        cont_only_omitted,
                        full_had_omitted_cont,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Parse a raw Stata varlist into [`FvParsedState`] (validating wildcards, paren limit <= 4,
/// nested parens, interaction marks, and per-block base-policy conflicts).
fn fv_parse_state(dataset: &StataDataset, raw: &str) -> Result<FvParsedState, SessionError> {
    let expanded = crate::estimation::factor::expand_plain_wildcards(dataset, raw)?;
    let top_tokens = split_varlist_tokens(&expanded)?;

    let mut paren_count = 0usize;
    let mut stream: Vec<(Option<usize>, usize, String)> = Vec::new();
    for tok in top_tokens {
        if is_bare_paren_group(&tok) {
            let inner = tok[1..tok.len() - 1].trim();
            if inner.is_empty() {
                continue;
            }
            let flat = flatten_bare_parens(inner)?;
            if flat.is_empty() {
                continue;
            }
            paren_count += 1;
            if paren_count > 4 {
                return Err(SessionError::runtime(
                    198,
                    format!("{raw}: too many parenthesized binding groups"),
                ));
            }
            for inner_tok in flat {
                stream.push((Some(paren_count), paren_count, inner_tok));
            }
        } else {
            stream.push((None, paren_count, tok));
        }
    }

    let mut state = FvParsedState {
        blocks: (0..=paren_count).map(|_| FvBlockState::default()).collect(),
        terms: Vec::new(),
        next_paren_main_seed: HashMap::new(),
        seeded_block_main: HashMap::new(),
    };

    for (in_paren, max_paren, tok) in stream {
        let tok = normalize_oc_operators(&tok);
        let contribs: Vec<TokenContrib> = if tok.contains('#') {
            expand_interaction_token(dataset, &tok)?
        } else {
            let tok = canonical_term(&tok);
            let atoms = parse_raw_atoms(dataset, &tok, false)?;
            atoms
                .into_iter()
                .map(|a| match a {
                    RawAtom::Continuous { var, omitted } => TokenContrib::Plain { var, omitted },
                    RawAtom::Factor {
                        var,
                        base,
                        omitted_levels,
                        ..
                    } => TokenContrib::MainFactor {
                        var,
                        is_full: true,
                        policy: base,
                        levels: omitted_levels
                            .into_iter()
                            .map(|l| (l, true, false))
                            .collect(),
                        from_interaction: false,
                    },
                    RawAtom::SingleLevel { var, level, mark } => {
                        let policy = match mark {
                            SingleMark::Base => BaseSpec::Level(level),
                            SingleMark::BaseNone => BaseSpec::None,
                            SingleMark::Plain | SingleMark::Omitted => BaseSpec::Default,
                        };
                        let explicit_omitted =
                            matches!(mark, SingleMark::Base | SingleMark::Omitted);
                        let explicit_base = mark == SingleMark::Base;
                        TokenContrib::MainFactor {
                            var,
                            is_full: false,
                            policy,
                            levels: vec![(level, explicit_omitted, explicit_base)],
                            from_interaction: false,
                        }
                    }
                })
                .collect()
        };
        let pre_token_seen: Vec<HashSet<(bool, String)>> =
            state.blocks.iter().map(|b| b.seen_vars.clone()).collect();
        for contrib in contribs {
            state.apply_contrib(in_paren, max_paren, &pre_token_seen, contrib, raw)?;
        }
    }

    Ok(state)
}

struct PreparsedIvList {
    referenced_vars: Vec<String>,
    all_plain_unomitted: bool,
}

/// True when `name` exists directly in `dataset` or is a valid TS-operated reference (`L.x2`,
/// etc.) to an existing real base variable under an active `tsset`/`xtset` time variable.
fn iv_var_exists_or_ts(dataset: &StataDataset, name: &str) -> bool {
    if dataset.variable_index(name).is_some() {
        return true;
    }
    dataset.ts_var().is_some()
        && crate::dataset::ts_ops::parse_ts_varname(name)
            .is_some_and(|r| dataset.variable_index(&r.var).is_some())
}

/// Resolve a single plain (no `.`, `#`, `*`, `?`, `~`, `-`) variable name or abbreviation
/// against real dataset variables only (excluding temporary materialized TS columns whose names
/// contain `.`, e.g. `L.x2`).
fn resolve_iv_real_var_index(dataset: &StataDataset, name: &str) -> Result<usize, SessionError> {
    if !name.contains('.')
        && let Some(idx) = dataset.variable_index(name)
    {
        return Ok(idx);
    }
    let mut found: Option<usize> = None;
    if !name.is_empty() && !name.contains('.') && crate::commands::varabbrev_enabled() {
        for (idx, var) in dataset.variables().iter().enumerate() {
            if var.name.contains('.') {
                continue;
            }
            if var.name.starts_with(name) {
                if found.is_some() {
                    return Err(SessionError::runtime(
                        111,
                        format!("{name} ambiguous abbreviation"),
                    ));
                }
                found = Some(idx);
            }
        }
    }
    found.ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
}

fn resolve_iv_glob_token(dataset: &StataDataset, tok: &str) -> Result<Vec<String>, SessionError> {
    let matches: Vec<String> = dataset
        .variables()
        .iter()
        .filter(|v| !v.name.contains('.'))
        .filter(|v| crate::commands::xi::byte_glob_matches(tok.as_bytes(), v.name.as_bytes(), true))
        .map(|v| v.name.clone())
        .collect();
    match matches.len() {
        0 => Err(SessionError::runtime(
            111,
            format!("variable {tok} not found"),
        )),
        1 => Ok(matches),
        _ if tok.contains(['*', '?']) => Ok(matches),
        _ => Err(SessionError::runtime(
            111,
            format!("{tok} ambiguous abbreviation"),
        )),
    }
}

fn resolve_iv_range_endpoint(dataset: &StataDataset, name: &str) -> Result<usize, SessionError> {
    if name.contains('~') {
        let matched = resolve_iv_glob_token(dataset, name)?;
        if matched.len() != 1 {
            return Err(SessionError::runtime(
                111,
                format!("{name} ambiguous abbreviation"),
            ));
        }
        return dataset
            .variable_index(&matched[0])
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")));
    }
    resolve_iv_real_var_index(dataset, name)
}

/// True when `tok` is wrapped in a single balanced outer `(...)` pair.
fn is_wrapped_in_outer_parens(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
        return false;
    }
    let mut depth = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && i + 1 < bytes.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

/// Find the last `.` at parenthesis depth 0 in `tok` (e.g., after `L(1/2)` in
/// `L(1/2)._Idist~2`).
fn last_top_level_dot(tok: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut last = None;
    for (i, &b) in tok.as_bytes().iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'.' if depth == 0 => last = Some(i),
            _ => {}
        }
    }
    last
}

/// Split `tok` on top-level `#` / `##` separators outside parentheses. Returns `None` if `tok`
/// contains no top-level `#`.
fn split_iv_top_level_hash(tok: &str) -> Option<(Vec<&str>, Vec<&str>)> {
    let bytes = tok.as_bytes();
    let mut parts = Vec::new();
    let mut seps = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'#' if depth == 0 => {
                parts.push(&tok[start..i]);
                if bytes[i..].starts_with(b"##") {
                    seps.push("##");
                    i += 2;
                } else {
                    seps.push("#");
                    i += 1;
                }
                start = i;
            }
            _ => i += 1,
        }
    }
    if seps.is_empty() {
        return None;
    }
    parts.push(&tok[start..]);
    Some((parts, seps))
}

/// Expand a plain (no `.`, `#`, `(`, `)`) variable token in IV option varlists against real
/// dataset variables (excluding temporary materialized TS columns), supporting strict ascending
/// `v1-v2` ranges (`s_idx > e_idx` -> `r(111)`), `~`/`*`/`?` wildcards, and abbreviations.
fn expand_iv_plain_var_token(
    dataset: &StataDataset,
    tok: &str,
) -> Result<Vec<String>, SessionError> {
    if let Some((lhs, rhs)) = tok.split_once('-') {
        let s_idx = resolve_iv_range_endpoint(dataset, lhs)?;
        let e_idx = resolve_iv_range_endpoint(dataset, rhs)?;
        if s_idx > e_idx {
            return Err(SessionError::runtime(
                111,
                format!("variables out of order: {tok}"),
            ));
        }
        let vars = dataset.variables();
        return Ok(vars[s_idx..=e_idx]
            .iter()
            .filter(|v| !v.name.contains('.'))
            .map(|v| v.name.clone())
            .collect());
    }
    if tok.contains(['~', '*', '?']) {
        return resolve_iv_glob_token(dataset, tok);
    }
    let idx = resolve_iv_real_var_index(dataset, tok)?;
    Ok(vec![dataset.variables()[idx].name.clone()])
}

/// Recursively expand a single IV option varlist token (handling `#`/`##` interactions,
/// parenthesized groups, `ops.(inner)` and `ops.tail` with `~`/wildcards/strict ascending
/// ranges) without delegating to `factor::expand_plain_wildcards` (which lacks `~` support and
/// silently reverses descending `v2-v1` ranges).
fn expand_iv_fv_token(
    dataset: &StataDataset,
    tok: &str,
    allow_cons: bool,
    all_exog_raw: Option<&str>,
) -> Result<Vec<String>, SessionError> {
    if let Some((parts, seps)) = split_iv_top_level_hash(tok) {
        let mut combos = expand_iv_fv_token(dataset, parts[0], false, None)?;
        for (sep, part) in seps.into_iter().zip(&parts[1..]) {
            let rhs = expand_iv_fv_token(dataset, part, false, None)?;
            let mut next = Vec::with_capacity(combos.len().saturating_mul(rhs.len()));
            for left in &combos {
                for right in &rhs {
                    next.push(format!("{left}{sep}{right}"));
                }
            }
            combos = next;
        }
        return Ok(combos);
    }
    if is_wrapped_in_outer_parens(tok) {
        let inner = tok[1..tok.len() - 1].trim();
        if inner.is_empty() {
            return Ok(Vec::new());
        }
        return expand_iv_opt_varlist(dataset, &[inner.to_string()], allow_cons, all_exog_raw);
    }
    if let Some(dot) = last_top_level_dot(tok) {
        let (ops, tail) = (&tok[..dot], &tok[dot + 1..]);
        if is_wrapped_in_outer_parens(tail) {
            let inner = tail[1..tail.len() - 1].trim();
            if inner.is_empty() {
                return Ok(vec![tok.to_string()]);
            }
            let expanded = expand_iv_opt_varlist(dataset, &[inner.to_string()], false, None)?;
            return Ok(expanded.into_iter().map(|v| format!("{ops}.{v}")).collect());
        }
        if !tail.contains(['(', ')']) {
            let vars = expand_iv_plain_var_token(dataset, tail)?;
            return Ok(vars.into_iter().map(|v| format!("{ops}.{v}")).collect());
        }
    }
    expand_iv_plain_var_token(dataset, tok)
}

/// Expand Stata varlists (`*`, `?`, `~`, `v1-v2`, `_all`, parenthesized groups, and factor/TS
/// terms) inside `ivreg2` / `ivreghdfe` / `ranktest` option lists (`partial()`, `fwl()`,
/// `endog()`, `orthog()`).
fn expand_iv_opt_varlist(
    dataset: &StataDataset,
    raw_entries: &[String],
    allow_cons: bool,
    all_exog_raw: Option<&str>,
) -> Result<Vec<String>, SessionError> {
    if raw_entries.is_empty() {
        return Ok(Vec::new());
    }
    let joined = raw_entries.join(" ");
    let normalized = crate::commands::join_range_spacing(&joined);
    let tokens = split_varlist_tokens(&normalized)?;
    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        if allow_cons && tok == "_cons" {
            out.push(tok);
            continue;
        }
        if tok == "_all" {
            if allow_cons {
                if let Some(exog_s) = all_exog_raw
                    && !exog_s.trim().is_empty()
                {
                    out.extend(expand_iv_opt_varlist(
                        dataset,
                        &[exog_s.to_string()],
                        false,
                        None,
                    )?);
                }
            } else {
                // `endog(_all)`, `orthog(_all)`, and `ranktest ..., partial(_all)` expand `_all`
                // as a standard Stata varlist (all real dataset variables, identical to `*`).
                let all_real: Vec<String> = dataset
                    .variables()
                    .iter()
                    .filter(|v| !v.name.contains('.'))
                    .map(|v| v.name.clone())
                    .collect();
                if all_real.is_empty() {
                    return Err(SessionError::runtime(111, "variable _all not found"));
                }
                out.extend(all_real);
            }
            continue;
        }
        out.extend(expand_iv_fv_token(dataset, &tok, allow_cons, all_exog_raw)?);
    }
    Ok(out)
}

fn fv_preparse_list(dataset: &StataDataset, raw: &str) -> Result<PreparsedIvList, SessionError> {
    let state = fv_parse_state(dataset, raw)?;
    let all_plain_unomitted = !state.terms.is_empty()
        && state
            .terms
            .iter()
            .all(|t| matches!(t, FvTerm::Plain { omitted: false, .. }));
    Ok(PreparsedIvList {
        referenced_vars: state.referenced_vars(),
        all_plain_unomitted,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedBlockBase {
    Base(i64),
    NoBase,
    None,
}

/// Faithful Stata `fvexpand` over `sample_rows` (exact post-singleton estimation sample).
fn fv_expand_list(
    dataset: &StataDataset,
    sample_rows: &[usize],
    raw: &str,
) -> Result<Vec<FvExpandedCol>, SessionError> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let state = fv_parse_state(dataset, raw)?;

    // 1. Collect observed integer values and unweighted frequency counts for every categorical
    //    variable on `sample_rows` (validating non-negative integers -> r(452)).
    let mut factor_int_rows: HashMap<String, Vec<i64>> = HashMap::new();
    let mut factor_counts: HashMap<String, BTreeMap<i64, usize>> = HashMap::new();
    let mut factor_levels: HashMap<String, Vec<i64>> = HashMap::new();
    let mut ensure_factor = |var: &str| -> Result<(), SessionError> {
        if factor_levels.contains_key(var) {
            return Ok(());
        }
        let Some(v) = dataset.variable(var) else {
            return Err(SessionError::runtime(
                111,
                format!("variable {var} not found"),
            ));
        };
        if !v.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {var} is string; numeric variable required"
            )));
        }
        let col = v.data();
        let mut ints = Vec::with_capacity(sample_rows.len());
        let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
        for &row in sample_rows {
            let raw_v = match col.get_num(row) {
                Some(StataNum::Finite(x)) if x.is_finite() => x,
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        format!("missing value encountered in factor variable {var}"),
                    ));
                }
            };
            if raw_v < 0.0 || raw_v > (i64::MAX as f64) || raw_v.fract() != 0.0 {
                return Err(SessionError::runtime(
                    452,
                    format!("factor variable {var} may not contain negative or noninteger values"),
                ));
            }
            let iv = raw_v as i64;
            ints.push(iv);
            *counts.entry(iv).or_insert(0) += 1;
        }
        let lvls: Vec<i64> = counts.keys().copied().collect();
        factor_levels.insert(var.to_string(), lvls);
        factor_counts.insert(var.to_string(), counts);
        factor_int_rows.insert(var.to_string(), ints);
        Ok(())
    };
    for term in &state.terms {
        match term {
            FvTerm::MainFactor { var, .. } => ensure_factor(var)?,
            FvTerm::Interaction { factor_slots, .. } => {
                for s in factor_slots {
                    ensure_factor(&s.var)?;
                }
            }
            FvTerm::Plain { .. } => {}
        }
    }

    let pick_by_policy =
        |policy: BaseSpec, candidates: &[i64], counts: &BTreeMap<i64, usize>| -> Option<i64> {
            if candidates.len() < 2 {
                return None;
            }
            match policy {
                BaseSpec::Default | BaseSpec::First => candidates.first().copied(),
                BaseSpec::Last => candidates.last().copied(),
                BaseSpec::Freq => candidates
                    .iter()
                    .copied()
                    .map(|l| (l, counts.get(&l).copied().unwrap_or(0)))
                    .max_by(|(l1, c1), (l2, c2)| c1.cmp(c2).then_with(|| l2.cmp(l1)))
                    .map(|(l, _)| l),
                BaseSpec::Level(b) => Some(b),
                BaseSpec::None => None,
            }
        };

    // 2. Resolve each `(var, block_id)` base and collect non-full main-level sets (including
    //    seeded next-paren main levels).
    let mut main_single_info: HashMap<(String, usize), Vec<i64>> = state
        .seeded_block_main
        .iter()
        .map(|((var, bid), lvls)| ((var.clone(), *bid), lvls.iter().copied().collect()))
        .collect();
    // Explicit absent `o.` levels from a `MainFactor` in a block that also has an explicit
    // numeric base `BaseSpec::Level(b)` (e.g. `2b.g 0o.g g#h if g>=1`) are carried into
    // subsequent full `g#...` interactions in that block (`A262`).
    let mut explicit_absent_omitted: HashMap<(String, usize), Vec<i64>> = HashMap::new();
    for term in &state.terms {
        if let FvTerm::MainFactor {
            var,
            block_id,
            is_full: true,
            levels,
            ..
        } = term
            && !levels.is_empty()
        {
            let mut merged = factor_levels[var].clone();
            for &lvl in levels.keys() {
                if merged.binary_search(&lvl).is_err() {
                    merged.push(lvl);
                    merged.sort_unstable();
                }
            }
            main_single_info
                .entry((var.clone(), *block_id))
                .or_insert(merged);
        }
        if let FvTerm::MainFactor {
            var,
            block_id,
            is_full: false,
            levels,
            ..
        } = term
        {
            main_single_info.insert((var.clone(), *block_id), levels.keys().copied().collect());
            if matches!(
                state.blocks[*block_id].factor_policy.get(var),
                Some(BaseSpec::Level(_))
            ) {
                let obs = &factor_levels[var];
                let abs_o: Vec<i64> = levels
                    .iter()
                    .filter(|(lvl, f)| !f.explicit_base && obs.binary_search(lvl).is_err())
                    .map(|(&lvl, _)| lvl)
                    .collect();
                if !abs_o.is_empty() {
                    explicit_absent_omitted
                        .entry((var.clone(), *block_id))
                        .or_default()
                        .extend(abs_o);
                }
            }
        }
    }
    let mut resolved_bases: HashMap<(String, usize), ResolvedBlockBase> = HashMap::new();
    for (bid, blk) in state.blocks.iter().enumerate() {
        for (is_f, var) in &blk.seen_vars {
            if !*is_f {
                continue;
            }
            let policy = blk
                .factor_policy
                .get(var)
                .copied()
                .unwrap_or(BaseSpec::Default);
            let counts = &factor_counts[var];
            let obs = &factor_levels[var];
            let key = (var.clone(), bid);
            let rb = match policy {
                BaseSpec::None => ResolvedBlockBase::NoBase,
                BaseSpec::Level(b) => ResolvedBlockBase::Base(b),
                BaseSpec::Default | BaseSpec::First | BaseSpec::Last | BaseSpec::Freq => {
                    if let Some(main_lvls) = main_single_info.get(&key) {
                        pick_by_policy(policy, main_lvls, counts)
                            .map_or(ResolvedBlockBase::None, ResolvedBlockBase::Base)
                    } else {
                        pick_by_policy(policy, obs, counts)
                            .map_or(ResolvedBlockBase::None, ResolvedBlockBase::Base)
                    }
                }
            };
            resolved_bases.insert(key, rb);
        }
    }

    // 3. Collect all lower-order bound term signatures across `state.terms` for structural
    //    omission within the same variable-binding scopes.
    type BoundTermSig = (BTreeSet<(String, usize)>, BTreeMap<(String, usize), usize>);
    let mut lower_order_sigs: HashSet<BoundTermSig> = HashSet::new();
    for term in &state.terms {
        match term {
            FvTerm::Plain { var, block_id, .. } => {
                let mut cs = BTreeMap::new();
                cs.insert((var.clone(), *block_id), 1usize);
                lower_order_sigs.insert((BTreeSet::new(), cs));
            }
            FvTerm::MainFactor { var, block_id, .. } => {
                let mut fs = BTreeSet::new();
                fs.insert((var.clone(), *block_id));
                lower_order_sigs.insert((fs, BTreeMap::new()));
            }
            FvTerm::Interaction {
                factor_slots,
                conts,
                ..
            } => {
                let fs: BTreeSet<(String, usize)> = factor_slots
                    .iter()
                    .map(|s| (s.var.clone(), s.block_id))
                    .collect();
                let mut cs: BTreeMap<(String, usize), usize> = BTreeMap::new();
                for c in conts {
                    *cs.entry(c.clone()).or_insert(0) += 1;
                }
                lower_order_sigs.insert((fs, cs));
            }
        }
    }

    // 4. Expand every term in source order into concrete `FvExpandedCol`s.
    let mut out: Vec<FvExpandedCol> = Vec::new();
    for term in &state.terms {
        match term {
            FvTerm::Plain { var, omitted, .. } => {
                out.push(FvExpandedCol::new(
                    true,
                    vec![FvExpandedAtom::Continuous {
                        var: var.clone(),
                        omitted: *omitted,
                    }],
                    false,
                    false,
                    *omitted,
                ));
            }
            FvTerm::MainFactor {
                var,
                block_id,
                is_full,
                levels,
                ..
            } => {
                let obs = &factor_levels[var];
                let rb = resolved_bases
                    .get(&(var.clone(), *block_id))
                    .copied()
                    .unwrap_or(ResolvedBlockBase::None);
                let mut emit_lvls: Vec<i64> = if *is_full {
                    let mut v = obs.clone();
                    if let Some(Some(b)) = state.blocks[*block_id].first_standalone_ib.get(var)
                        && v.binary_search(b).is_err()
                    {
                        v.push(*b);
                        v.sort_unstable();
                    }
                    for &lvl in levels.keys() {
                        if v.binary_search(&lvl).is_err() {
                            v.push(lvl);
                            v.sort_unstable();
                        }
                    }
                    v
                } else {
                    levels.keys().copied().collect()
                };
                emit_lvls.sort_unstable();
                emit_lvls.dedup();
                let smallest = emit_lvls.first().copied();
                for lvl in emit_lvls {
                    let is_obs = obs.binary_search(&lvl).is_ok();
                    let is_base_lvl = rb == ResolvedBlockBase::Base(lvl);
                    let is_bn_lvl = rb == ResolvedBlockBase::NoBase && smallest == Some(lvl);
                    let explicit_omit = levels.get(&lvl).is_some_and(|f| f.explicit_omitted);
                    let (tag, is_base, is_empty, is_omitted) = if is_base_lvl {
                        (FvLevelTag::Base, true, false, true)
                    } else if is_bn_lvl {
                        if !is_obs || explicit_omit {
                            (FvLevelTag::BaseNoneOmitted, false, !is_obs, true)
                        } else {
                            (FvLevelTag::BaseNone, false, false, false)
                        }
                    } else if !is_obs || explicit_omit {
                        (FvLevelTag::Omitted, false, !is_obs, true)
                    } else {
                        (FvLevelTag::Normal, false, false, false)
                    };
                    out.push(FvExpandedCol::new(
                        false,
                        vec![FvExpandedAtom::FactorLevel {
                            var: var.clone(),
                            level: lvl,
                            tag,
                        }],
                        is_base,
                        is_empty,
                        is_omitted,
                    ));
                }
            }
            FvTerm::Interaction {
                factor_slots,
                conts,
                cells,
                dh_base_omit_vars,
                cont_only_omitted,
                full_had_omitted_cont,
                ..
            } => {
                if factor_slots.is_empty() {
                    let atoms: Vec<FvExpandedAtom> = conts
                        .iter()
                        .map(|(c, _)| FvExpandedAtom::Continuous {
                            var: c.clone(),
                            omitted: *cont_only_omitted,
                        })
                        .collect();
                    out.push(FvExpandedCol::new(
                        false,
                        atoms,
                        false,
                        false,
                        *cont_only_omitted,
                    ));
                    continue;
                }

                // Resolve `CellCoord::DefaultBase` inside recorded cells (first explicit `Some`
                // omission decision wins). In Stata `fvexpand`, a default-base placeholder inside
                // a narrowed cell resolves to sentinel level `0` (not `min_obs`, matching `A166`,
                // `A210`, and `g5##1bn.k 6.g5#2.k` -> `0o.g5#1bno.k`).
                let mut resolved_cells: BTreeMap<Vec<i64>, Option<bool>> = BTreeMap::new();
                for (coords, omit) in cells {
                    let mut concrete = Vec::with_capacity(coords.len());
                    for &c in coords.iter() {
                        match c {
                            CellCoord::Exact(l) => concrete.push(l),
                            CellCoord::DefaultBase => concrete.push(0),
                        }
                    }
                    resolved_cells
                        .entry(concrete)
                        .and_modify(|cur| {
                            if cur.is_none() {
                                *cur = *omit;
                            }
                        })
                        .or_insert(*omit);
                }

                // Build sorted level tuples to emit.
                let all_not_full = factor_slots.iter().all(|s| !s.is_full);
                let tuples: Vec<Vec<i64>> = if all_not_full && !resolved_cells.is_empty() {
                    resolved_cells.keys().cloned().collect()
                } else {
                    let mut prod: Vec<Vec<i64>> = vec![Vec::new()];
                    for s in factor_slots {
                        let obs = &factor_levels[&s.var];
                        let lvls: Vec<i64> = if s.is_full {
                            let mut v = obs.clone();
                            if let Some(Some(b)) =
                                state.blocks[s.block_id].first_standalone_ib.get(&s.var)
                                && v.binary_search(b).is_err()
                            {
                                v.push(*b);
                            }
                            if let Some(abs_lvls) =
                                explicit_absent_omitted.get(&(s.var.clone(), s.block_id))
                            {
                                for &al in abs_lvls {
                                    if v.binary_search(&al).is_err() {
                                        v.push(al);
                                    }
                                }
                            }
                            v.sort_unstable();
                            v.dedup();
                            v
                        } else if s.has_single_level {
                            let mut set = s.explicit_levels.clone();
                            for &r in &s.mixed_rep_levels {
                                match r {
                                    RepLevel::Exact(l) => {
                                        set.insert(l);
                                    }
                                    RepLevel::DefaultBase => {
                                        if let Some(&min_obs) = obs.first() {
                                            set.insert(min_obs);
                                        }
                                    }
                                }
                            }
                            set.into_iter().collect()
                        } else {
                            let mut set = s.explicit_levels.clone();
                            for &r in &s.rep_levels {
                                match r {
                                    RepLevel::Exact(l) => {
                                        set.insert(l);
                                    }
                                    RepLevel::DefaultBase => {
                                        if let Some(&min_obs) = obs.first() {
                                            set.insert(min_obs);
                                        }
                                    }
                                }
                            }
                            if set.is_empty()
                                && let Some(&min_obs) = obs.first()
                            {
                                set.insert(min_obs);
                            }
                            set.into_iter().collect()
                        };
                        prod = prod
                            .iter()
                            .flat_map(|prefix| {
                                lvls.iter().map(move |&l| {
                                    let mut next = prefix.clone();
                                    next.push(l);
                                    next
                                })
                            })
                            .collect();
                    }
                    prod
                };

                // Count distinct emitted levels per factor slot across this interaction.
                let mut slot_distinct: Vec<BTreeSet<i64>> =
                    vec![BTreeSet::new(); factor_slots.len()];
                for tup in &tuples {
                    for (i, &lvl) in tup.iter().enumerate() {
                        slot_distinct[i].insert(lvl);
                    }
                }
                let slot_multi: Vec<bool> = slot_distinct.iter().map(|s| s.len() >= 2).collect();

                let all_fvars: BTreeSet<(String, usize)> = factor_slots
                    .iter()
                    .map(|s| (s.var.clone(), s.block_id))
                    .collect();
                let mut cont_sig: BTreeMap<(String, usize), usize> = BTreeMap::new();
                for c in conts {
                    *cont_sig.entry(c.clone()).or_insert(0) += 1;
                }

                for tup in tuples {
                    // Check cell non-empty count on `sample_rows`.
                    let matched = (0..sample_rows.len()).any(|r_idx| {
                        factor_slots
                            .iter()
                            .zip(tup.iter())
                            .all(|(s, &lvl)| factor_int_rows[&s.var][r_idx] == lvl)
                    });
                    let is_empty = !matched;
                    let explicitly_omitted =
                        resolved_cells.get(&tup).and_then(|o| *o).unwrap_or(false)
                            || (all_not_full && *full_had_omitted_cont);
                    let is_dh_single_base_omitted =
                        factor_slots.iter().enumerate().any(|(i, s)| {
                            dh_base_omit_vars.contains(&s.var)
                                && !slot_multi[i]
                                && resolved_bases.get(&(s.var.clone(), s.block_id))
                                    == Some(&ResolvedBlockBase::Base(tup[i]))
                                && slot_multi.iter().enumerate().any(|(j, &m)| j != i && m)
                        });

                    let mut tags = Vec::with_capacity(factor_slots.len());
                    for (i, (s, &lvl)) in factor_slots.iter().zip(tup.iter()).enumerate() {
                        let key = (s.var.clone(), s.block_id);
                        let rb = resolved_bases
                            .get(&key)
                            .copied()
                            .unwrap_or(ResolvedBlockBase::None);
                        let obs = &factor_levels[&s.var];
                        let is_obs = obs.binary_search(&lvl).is_ok();
                        let tag = match rb {
                            ResolvedBlockBase::NoBase => {
                                let is_bn = if let Some(main_lvls) = main_single_info.get(&key) {
                                    let min_main = main_lvls.first().copied();
                                    min_main == Some(lvl) || main_lvls.binary_search(&lvl).is_err()
                                } else {
                                    obs.first() == Some(&lvl) || !is_obs
                                };
                                if is_bn {
                                    FvLevelTag::BaseNone
                                } else {
                                    FvLevelTag::Normal
                                }
                            }
                            ResolvedBlockBase::Base(b) if b == lvl && slot_multi[i] => {
                                FvLevelTag::Base
                            }
                            _ => FvLevelTag::Normal,
                        };
                        tags.push(tag);
                    }

                    let is_pure_base =
                        conts.is_empty() && tags.iter().all(|t| *t == FvLevelTag::Base);
                    let any_base = tags.contains(&FvLevelTag::Base);
                    let is_structurally_omitted = if any_base && !is_pure_base {
                        let nonbase_fvars: BTreeSet<(String, usize)> = factor_slots
                            .iter()
                            .zip(tags.iter())
                            .filter(|&(_, t)| *t != FvLevelTag::Base)
                            .map(|(s, _)| (s.var.clone(), s.block_id))
                            .collect();
                        lower_order_sigs.iter().any(|(other_f, other_c)| {
                            *other_c == cont_sig
                                && other_f.len() < all_fvars.len()
                                && other_f.is_subset(&all_fvars)
                                && nonbase_fvars.is_subset(other_f)
                        })
                    } else {
                        false
                    };

                    let is_omitted = is_empty
                        || is_pure_base
                        || is_structurally_omitted
                        || is_dh_single_base_omitted
                        || explicitly_omitted;
                    let mut atoms = Vec::with_capacity(factor_slots.len() + conts.len());
                    for ((s, &lvl), mut tag) in
                        factor_slots.iter().zip(tup.iter()).zip(tags.into_iter())
                    {
                        if is_omitted {
                            match tag {
                                FvLevelTag::Normal => tag = FvLevelTag::Omitted,
                                FvLevelTag::BaseNone => tag = FvLevelTag::BaseNoneOmitted,
                                FvLevelTag::Base
                                | FvLevelTag::BaseNoneOmitted
                                | FvLevelTag::Omitted => {}
                            }
                        }
                        atoms.push(FvExpandedAtom::FactorLevel {
                            var: s.var.clone(),
                            level: lvl,
                            tag,
                        });
                    }
                    for (c, _) in conts {
                        atoms.push(FvExpandedAtom::Continuous {
                            var: c.clone(),
                            omitted: is_omitted,
                        });
                    }
                    out.push(FvExpandedCol::new(
                        false,
                        atoms,
                        is_pure_base,
                        is_empty,
                        is_omitted,
                    ));
                }
            }
        }
    }

    Ok(out)
}

/// Canonicalize one list's `fvexpand` output for `ivreg2`:
/// - validate emitted base consistency across all expanded columns (e.g. `f003`, `f040` -> r(198)),
/// - group non-plain columns by term signature `(factor vars, cont counts)` at their first
///   occurrence position, deduplicating identical cells first-occurrence-wins and sorting distinct
///   cells by factor-level tuple (`1.g (b 2.g)` -> `1.g 2.g b`; `1.g (a 1.h 1.g)` -> `1.g a 1.h`),
/// - preserve repeated plain continuous variables in place for `e(dups)`.
fn canonicalize_iv_list(
    flat: Vec<FvExpandedCol>,
    raw: &str,
) -> Result<Vec<FvExpandedCol>, SessionError> {
    check_emitted_bases(&flat, raw)?;

    enum Slot {
        Plain(FvExpandedCol),
        Group {
            order: Vec<String>,
            seen: HashSet<IvCellKey>,
            cols: Vec<FvExpandedCol>,
        },
    }

    let mut slots: Vec<Slot> = Vec::new();
    let mut group_index: HashMap<IvTermGroupSig, usize> = HashMap::new();

    for col in flat {
        if col.plain {
            slots.push(Slot::Plain(col));
            continue;
        }
        let gsig = col.term_group_sig();
        let ckey = col.cell_key();
        if let Some(&idx) = group_index.get(&gsig) {
            if let Slot::Group { order, seen, cols } = &mut slots[idx]
                && seen.insert(ckey)
            {
                let col = if !order.is_empty() && col.factor_var_order() != *order {
                    col.reordered_fresh(order)
                } else {
                    col
                };
                cols.push(col);
            }
        } else {
            let idx = slots.len();
            let order = col.factor_var_order();
            let mut seen = HashSet::new();
            seen.insert(ckey);
            slots.push(Slot::Group {
                order,
                seen,
                cols: vec![col],
            });
            group_index.insert(gsig, idx);
        }
    }

    let mut out = Vec::new();
    for slot in slots {
        match slot {
            Slot::Plain(c) => out.push(c),
            Slot::Group {
                order, mut cols, ..
            } => {
                if !order.is_empty() && cols.len() > 1 {
                    cols.sort_by_key(|c| c.level_tuple_in_order(&order));
                }
                out.extend(cols);
            }
        }
    }
    Ok(out)
}

struct ResolvedIvLists {
    endog_exp: ExpandedDesignMatrix,
    exog_exp: ExpandedDesignMatrix,
    inst_exp: ExpandedDesignMatrix,
    instd_typed: Vec<String>,
    inexog_typed: Vec<String>,
    exexog_typed: Vec<String>,
    dups: Vec<String>,
}

/// Run faithful two-step `fvexpand` + `ivreg2` cross-list reconciliation and materialize design
/// matrices directly from the expanded cells.
#[allow(clippy::too_many_arguments)]
fn resolve_iv_expanded_lists(
    dataset: &StataDataset,
    sample: &crate::estimation::sample::SampleIndexMap,
    post_singleton_rows: &[usize],
    exog_raw: &str,
    endog_raw: &str,
    inst_raw: &str,
    report_constant: bool,
) -> Result<ResolvedIvLists, SessionError> {
    // 1. Expand each list independently via `fvexpand` over post-singleton rows.
    let mut exog_flat = fv_expand_list(dataset, post_singleton_rows, exog_raw)?;
    let mut endog_flat = fv_expand_list(dataset, post_singleton_rows, endog_raw)?;
    let inst_flat = fv_expand_list(dataset, post_singleton_rows, inst_raw)?;

    // Track categorical variables that carried an explicit base specification (`ib#.var`,
    // `ib(first/last/freq).var`, or `#b.var`) in `endog_raw` (as opposed to implicit `i.var`).
    let endog_explicit_base_vars: HashSet<String> = if !endog_raw.trim().is_empty() {
        fv_parse_state(dataset, endog_raw)?
            .blocks
            .into_iter()
            .flat_map(|b| b.factor_policy.into_iter())
            .filter_map(|(var, pol)| {
                matches!(
                    pol,
                    BaseSpec::Level(_) | BaseSpec::First | BaseSpec::Last | BaseSpec::Freq
                )
                .then_some(var)
            })
            .collect()
    } else {
        HashSet::new()
    };

    // 2. Combined raw policy checks (`exog + inst`, `endog + inst`, and `exog + inst + endog`)
    //    and combined `endog + exog` `fvexpand` reconciliation (matching black-box Stata `ivreg2`
    //    where `endog` and `exog` share base levels and structural omissions across lists, while
    //    cells narrowed out of `fvexpand(endog exog)` adopt matching `inst` cell tags when present
    //    or otherwise shed stale base/omission marks — unifying P1 #3 & P1 #4 cleanly).
    if !exog_raw.trim().is_empty() && !inst_raw.trim().is_empty() {
        let _ = fv_parse_state(dataset, &format!("{exog_raw} {inst_raw}"))?;
    }
    if !endog_raw.trim().is_empty() && !inst_raw.trim().is_empty() {
        let _ = fv_parse_state(dataset, &format!("{endog_raw} {inst_raw}"))?;
        let combined_eie = if exog_raw.trim().is_empty() {
            format!("{inst_raw} {endog_raw}")
        } else {
            format!("{exog_raw} {inst_raw} {endog_raw}")
        };
        let _ = fv_parse_state(dataset, &combined_eie)?;
    }
    if !exog_raw.trim().is_empty() && !endog_raw.trim().is_empty() {
        let combined_en_ex = fv_expand_list(
            dataset,
            post_singleton_rows,
            &format!("{endog_raw} {exog_raw}"),
        )?;
        let mut combined_by_key: HashMap<IvOrderedCellKey, FvExpandedCol> = HashMap::new();
        let mut combined_base_vars: HashSet<String> = HashSet::new();
        for col in combined_en_ex {
            if !col.plain {
                for a in &col.atoms {
                    if let FvExpandedAtom::FactorLevel {
                        var,
                        tag: FvLevelTag::Base,
                        ..
                    } = a
                    {
                        combined_base_vars.insert(var.clone());
                    }
                }
                combined_by_key.entry(col.ordered_cell_key()).or_insert(col);
            }
        }
        let mut inst_by_key: HashMap<IvOrderedCellKey, &FvExpandedCol> = HashMap::new();
        for ic in &inst_flat {
            if !ic.plain {
                inst_by_key.entry(ic.ordered_cell_key()).or_insert(ic);
            }
        }
        for col in &mut exog_flat {
            if col.plain {
                continue;
            }
            let key = col.ordered_cell_key();
            if let Some(matched) = combined_by_key.get(&key) {
                *col = matched.clone();
            } else if let Some(inst_matched) = inst_by_key.get(&key) {
                *col = (*inst_matched).clone();
            } else {
                *col = col.stripped_for_cross_list();
            }
        }
        for col in &mut endog_flat {
            if col.plain {
                continue;
            }
            let key = col.ordered_cell_key();
            if let Some(matched) = combined_by_key.get(&key) {
                *col = matched.clone();
            } else {
                let keep_explicit_endog_base = col.atoms.iter().any(|a| {
                    matches!(
                        a,
                        FvExpandedAtom::FactorLevel {
                            var,
                            tag: FvLevelTag::Base,
                            ..
                        } if endog_explicit_base_vars.contains(var)
                            && !combined_base_vars.contains(var)
                    )
                });
                if keep_explicit_endog_base {
                    // Retain explicit `endog` base (`ib0.g` / `0b.g`) when narrowed out by
                    // baseless `exog` (`1.g 2.g`) and `combined_en_ex` carries no base for `var`.
                } else if let Some(inst_matched) = inst_by_key.get(&key) {
                    *col = (*inst_matched).clone();
                } else {
                    *col = col.stripped_for_cross_list();
                }
            }
        }
    }

    // 3. Canonicalize each list (within-list emitted-base check + term-signature grouping).
    let mut exog_canon = canonicalize_iv_list(exog_flat, exog_raw)?;
    let mut endog_canon = canonicalize_iv_list(endog_flat, endog_raw)?;
    let mut inst_canon = canonicalize_iv_list(inst_flat, inst_raw)?;

    // 4. Plain continuous `o.` mark inheritance across lists (`endog` -> `exog` -> `inst`).
    let mut plain_omitted_map: HashMap<String, bool> = HashMap::new();
    for col in endog_canon
        .iter()
        .chain(exog_canon.iter())
        .chain(inst_canon.iter())
    {
        if col.plain
            && let [FvExpandedAtom::Continuous { var, omitted }] = col.atoms.as_slice()
        {
            plain_omitted_map.entry(var.clone()).or_insert(*omitted);
        }
    }
    for col in endog_canon
        .iter_mut()
        .chain(exog_canon.iter_mut())
        .chain(inst_canon.iter_mut())
    {
        if col.plain
            && let [FvExpandedAtom::Continuous { var, .. }] = col.atoms.as_slice()
            && let Some(&omit) = plain_omitted_map.get(var)
        {
            col.set_plain_omitted(omit);
        }
    }

    // 5. Check `exog + endog` emitted base consistency before deduplication (`cl15`:
    //    `ivreg2 y ib1.g (d (2b.g) = r h)` -> r(198); `y (ib0.g) (d (ib2.g) = r q d2)` -> r(198)).
    //    `endog + inst` and `exog + inst` raw policy checks already ran in step 2.
    let exog_plus_endog: Vec<FvExpandedCol> = exog_canon
        .iter()
        .chain(endog_canon.iter())
        .cloned()
        .collect();
    check_emitted_bases(&exog_plus_endog, exog_raw)?;

    // Cross-list emitted base conflict when `exog` contains a categorical variable `var` without
    // its own `#b.` base, `inst \ exog` introduces a base `b_inst` for `var`, and `endog` has a
    // different base `b_endog != b_inst` for `var` (`B229`, `B295`, `v19` -> r(198); `B045`, `v4`,
    // `v20` -> OK because `inst \ exog` has no base).
    if !exog_canon.is_empty() && !endog_canon.is_empty() && !inst_canon.is_empty() {
        let exog_c_keys: HashSet<IvOrderedCellKey> = exog_canon
            .iter()
            .map(FvExpandedCol::ordered_cell_key)
            .collect();
        let mut exog_fvars: HashSet<String> = HashSet::new();
        let mut exog_base_vars: HashSet<String> = HashSet::new();
        for col in &exog_canon {
            if let [FvExpandedAtom::FactorLevel { var, tag, .. }] = col.atoms.as_slice() {
                exog_fvars.insert(var.clone());
                if *tag == FvLevelTag::Base {
                    exog_base_vars.insert(var.clone());
                }
            }
        }
        let mut endog_base_map: HashMap<String, i64> = HashMap::new();
        for col in &endog_canon {
            for a in &col.atoms {
                if let FvExpandedAtom::FactorLevel {
                    var,
                    level,
                    tag: FvLevelTag::Base,
                } = a
                {
                    endog_base_map.entry(var.clone()).or_insert(*level);
                }
            }
        }
        for col in &inst_canon {
            if exog_c_keys.contains(&col.ordered_cell_key()) {
                continue;
            }
            for a in &col.atoms {
                if let FvExpandedAtom::FactorLevel {
                    var,
                    level,
                    tag: FvLevelTag::Base,
                } = a
                    && exog_fvars.contains(var)
                    && !exog_base_vars.contains(var)
                    && let Some(&eb) = endog_base_map.get(var)
                    && eb != *level
                {
                    return Err(SessionError::runtime(
                        198,
                        format!("{inst_raw}: conflicting base levels for {var}"),
                    ));
                }
            }
        }
    }

    // Propagate explicit non-base `o.` marks on matching factor/interaction cells from `endog`
    // to `exog` (`ivreg2 y 1.g (d 1o.g = r h)` -> `in=[1o.g] dup=[1o.g]`).
    let endog_explicit_omitted: HashSet<IvOrderedCellKey> = endog_canon
        .iter()
        .filter(|c| !c.plain && c.is_omitted && !c.is_base && !c.is_empty)
        .map(FvExpandedCol::ordered_cell_key)
        .collect();
    for col in &mut exog_canon {
        if !col.plain && !col.is_omitted && endog_explicit_omitted.contains(&col.ordered_cell_key())
        {
            col.mark_omitted();
        }
    }

    // 6. Deduplicate across lists (`exog` > `endog` > `inst`), preserving exact Stata `e(dups)`
    //    ordering (within-list `endog`, `inst`, `exog`; then `endog ∩ exog`, `inst ∩ exog`,
    //    `inst ∩ endog`) and inheriting the winning occurrence's stripe/tags.
    let mut dups_keys: Vec<IvOrderedCellKey> = Vec::new();
    let mut push_dup = |k: IvOrderedCellKey| {
        if !dups_keys.contains(&k) {
            dups_keys.push(k);
        }
    };
    let uniq_list = |cols: &[FvExpandedCol]| -> Vec<FvExpandedCol> {
        let mut seen: HashSet<IvOrderedCellKey> = HashSet::new();
        let mut out = Vec::new();
        for c in cols {
            if seen.insert(c.ordered_cell_key()) {
                out.push(c.clone());
            }
        }
        out
    };
    for list in [&endog_canon, &inst_canon, &exog_canon] {
        let mut seen: HashSet<IvOrderedCellKey> = HashSet::new();
        for c in list {
            let k = c.ordered_cell_key();
            if !seen.insert(k.clone()) {
                push_dup(k);
            }
        }
    }
    let exog_u = uniq_list(&exog_canon);
    let endog_u = uniq_list(&endog_canon);
    let inst_u = uniq_list(&inst_canon);

    let exog_keys: HashSet<IvOrderedCellKey> =
        exog_u.iter().map(FvExpandedCol::ordered_cell_key).collect();
    let endog_keys: HashSet<IvOrderedCellKey> = endog_u
        .iter()
        .map(FvExpandedCol::ordered_cell_key)
        .collect();
    for c in &endog_u {
        let k = c.ordered_cell_key();
        if exog_keys.contains(&k) {
            push_dup(k);
        }
    }
    for c in &inst_u {
        let k = c.ordered_cell_key();
        if exog_keys.contains(&k) {
            push_dup(k);
        }
    }
    for c in &inst_u {
        let k = c.ordered_cell_key();
        if !exog_keys.contains(&k) && endog_keys.contains(&k) {
            push_dup(k);
        }
    }

    let exog_model: Vec<FvExpandedCol> = exog_u;
    let endog_model: Vec<FvExpandedCol> = endog_u
        .into_iter()
        .filter(|c| !exog_keys.contains(&c.ordered_cell_key()))
        .collect();
    let inst_model: Vec<FvExpandedCol> = inst_u
        .into_iter()
        .filter(|c| {
            let k = c.ordered_cell_key();
            !exog_keys.contains(&k) && !endog_keys.contains(&k)
        })
        .collect();

    // Build winner-stripe map (`exog_model` > `endog_model` > `inst_model`).
    let mut winner_stripe: HashMap<IvOrderedCellKey, String> = HashMap::new();
    for c in exog_model
        .iter()
        .chain(endog_model.iter())
        .chain(inst_model.iter())
    {
        winner_stripe
            .entry(c.ordered_cell_key())
            .or_insert_with(|| c.stripe.clone());
    }
    let typed_names = |canon: &[FvExpandedCol]| -> Vec<String> {
        canon
            .iter()
            .map(|c| {
                winner_stripe
                    .get(&c.ordered_cell_key())
                    .cloned()
                    .unwrap_or_else(|| c.stripe.clone())
            })
            .collect()
    };
    let inexog_typed = typed_names(&exog_canon);
    let instd_typed = typed_names(&endog_canon);
    let exexog_typed = typed_names(&inst_canon);
    let dups: Vec<String> = dups_keys
        .into_iter()
        .filter_map(|k| winner_stripe.get(&k).cloned())
        .collect();

    // 7. Validate emitted bases across all remaining model columns (`exog + endog + inst`).
    let all_model: Vec<FvExpandedCol> = exog_model
        .iter()
        .chain(endog_model.iter())
        .chain(inst_model.iter())
        .cloned()
        .collect();
    check_emitted_bases(&all_model, inst_raw)?;

    // 8. Materialize design matrices directly over `sample.kept_rows()`.
    let endog_exp = materialize_expanded_cols(dataset, sample, &endog_model, false)?;
    let exog_exp = materialize_expanded_cols(dataset, sample, &exog_model, report_constant)?;
    let inst_exp = materialize_expanded_cols(dataset, sample, &inst_model, false)?;

    Ok(ResolvedIvLists {
        endog_exp,
        exog_exp,
        inst_exp,
        instd_typed,
        inexog_typed,
        exexog_typed,
        dups,
    })
}

/// The numbers that occur in `levels`, ascending. None is negative.
fn distinct_levels(levels: &[i64]) -> Vec<i64> {
    let largest = levels.iter().max().map_or(0, |&level| level as usize);
    if largest > 4 * levels.len() + 1000 {
        let mut distinct = levels.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        return distinct;
    }
    let mut occurs = vec![false; largest + 1];
    for &level in levels {
        occurs[level as usize] = true;
    }
    let distinct = (0..).zip(occurs).filter(|(_, occurs)| *occurs);
    distinct.map(|(level, _)| level).collect()
}

/// Materialize an [`ExpandedDesignMatrix`] directly from [`FvExpandedCol`] columns on `sample`.
fn materialize_expanded_cols(
    dataset: &StataDataset,
    sample: &crate::estimation::sample::SampleIndexMap,
    cols: &[FvExpandedCol],
    include_constant: bool,
) -> Result<ExpandedDesignMatrix, SessionError> {
    let n_rows = sample.n_kept();
    let kept_rows = sample.kept_rows();

    let mut cont_cache: HashMap<String, Cow<'_, [f64]>> = HashMap::new();
    let mut factor_int_cache: HashMap<String, Vec<i64>> = HashMap::new();
    let mut factor_levels: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let values_of = |var: &str, kind: &str| {
        extract_numeric_cow(dataset, var, kept_rows).map_err(|err| match err.rc() {
            198 => SessionError::runtime(198, format!("missing value encountered in {kind} {var}")),
            _ => err,
        })
    };

    for col in cols {
        for atom in &col.atoms {
            match atom {
                FvExpandedAtom::Continuous { var, .. } => {
                    if !cont_cache.contains_key(var) {
                        cont_cache.insert(var.clone(), values_of(var, "variable")?);
                    }
                }
                FvExpandedAtom::FactorLevel { var, .. } => {
                    if factor_int_cache.contains_key(var) {
                        continue;
                    }
                    let mut ints = Vec::with_capacity(n_rows);
                    for &raw in values_of(var, "factor variable")?.iter() {
                        if raw < 0.0 || raw > (i64::MAX as f64) || raw.fract() != 0.0 {
                            return Err(SessionError::runtime(
                                452,
                                format!(
                                    "factor variable {var} may not contain negative or noninteger values"
                                ),
                            ));
                        }
                        ints.push(raw as i64);
                    }
                    factor_levels.insert(var.clone(), distinct_levels(&ints));
                    factor_int_cache.insert(var.clone(), ints);
                }
            }
        }
    }

    let mut columns = Vec::with_capacity(cols.len() + usize::from(include_constant));
    let mut full_columns = Vec::with_capacity(cols.len() + usize::from(include_constant));

    for col in cols {
        let values = if col.is_omitted {
            vec![0.0f64; n_rows]
        } else if col.atoms.len() == 1
            && let FvExpandedAtom::Continuous { var, .. } = &col.atoms[0]
        {
            // Never `-0.0`.
            cont_cache[var].iter().map(|v| v + 0.0).collect()
        } else {
            // The product of the continuous variables in the rows of the cell.
            let mut vals = vec![1.0f64; n_rows];
            for atom in &col.atoms {
                if let FvExpandedAtom::Continuous { var, .. } = atom {
                    let factor = cont_cache[var].iter();
                    vals.iter_mut().zip(factor).for_each(|(v, x)| *v *= x + 0.0);
                }
            }
            for atom in &col.atoms {
                if let FvExpandedAtom::FactorLevel { var, level, .. } = atom {
                    let levels = factor_int_cache[var].iter();
                    vals.iter_mut().zip(levels).for_each(|(v, here)| {
                        *v = if here == level { *v } else { 0.0 };
                    });
                }
            }
            vals
        };
        let components: Vec<FittedComponent> = col
            .atoms
            .iter()
            .map(|a| match a {
                FvExpandedAtom::Continuous { var, omitted } => FittedComponent::Continuous {
                    var: var.clone(),
                    omitted_tag: *omitted || col.is_omitted,
                },
                FvExpandedAtom::FactorLevel { var, level, tag } => FittedComponent::FactorLevel {
                    var: var.clone(),
                    level: *level,
                    tag: match tag {
                        FvLevelTag::Normal => LevelTag::Normal,
                        FvLevelTag::Base => LevelTag::Base,
                        FvLevelTag::BaseNone => LevelTag::BaseNone,
                        FvLevelTag::BaseNoneOmitted | FvLevelTag::Omitted => LevelTag::Omitted,
                    },
                },
            })
            .collect();
        columns.push(FittedColumnSpec {
            stripe: (String::new(), col.stripe.clone()),
            components,
            is_base: col.is_base,
            is_empty: col.is_empty,
            is_duplicate: false,
            is_omitted: col.is_omitted,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        });
        full_columns.push(values);
    }

    if include_constant {
        columns.push(FittedColumnSpec {
            stripe: (String::new(), "_cons".to_string()),
            components: vec![FittedComponent::Constant],
            is_base: false,
            is_empty: false,
            is_duplicate: false,
            is_omitted: false,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        });
        full_columns.push(vec![1.0; n_rows]);
    }

    Ok(ExpandedDesignMatrix {
        spec: FittedDesignSpec {
            equation: String::new(),
            columns,
            factor_levels,
            include_constant,
            aliases: None,
            alias_snapshot: None,
        },
        n_rows,
        full_columns,
    })
}

/// The operands of an interaction token at parenthesis depth 0, and for each operator between
/// two of them whether it is `##` (else `#`), validating balanced parentheses and rejecting
/// leading/trailing/empty operands and `###` with `r(198)`.
fn split_interaction_operands_checked(token: &str) -> Result<(Vec<&str>, Vec<bool>), SessionError> {
    let bytes = token.as_bytes();
    let mut operands = Vec::new();
    let mut full_factorial = Vec::new();
    let (mut depth, mut start, mut i) = (0usize, 0usize, 0usize);
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => {
                if depth == 0 {
                    return Err(SessionError::runtime(
                        198,
                        format!("{token}: unmatched ')' in interaction"),
                    ));
                }
                depth -= 1;
            }
            b'#' if depth == 0 => {
                let op = token[start..i].trim();
                if op.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        format!("{token}: invalid interaction"),
                    ));
                }
                operands.push(op);
                let full = bytes.get(i + 1) == Some(&b'#');
                if full && bytes.get(i + 2) == Some(&b'#') {
                    return Err(SessionError::runtime(
                        198,
                        format!("{token}: invalid interaction"),
                    ));
                }
                full_factorial.push(full);
                i += if full { 2 } else { 1 };
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if depth != 0 {
        return Err(SessionError::runtime(
            198,
            format!("{token}: unmatched '(' in interaction"),
        ));
    }
    let tail = token[start..].trim();
    if tail.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("{token}: invalid interaction"),
        ));
    }
    operands.push(tail);
    Ok((operands, full_factorial))
}

fn split_first_var_token(raw: &str) -> Result<(String, &str), SessionError> {
    crate::estimation::factor::split_first_var_token(raw)
}

fn write_solver_double_var(
    session: &mut StataSession,
    name: &str,
    label: &str,
    solver_map: &crate::estimation::sample::SolverSampleMap,
    solver_values: &[f64],
    n_obs: usize,
) -> Result<(), SessionError> {
    let projected = solver_map.project_vector_to_original(solver_values)?;
    let mut col = ColumnData::empty_of_type(StataStorageType::Double, n_obs);
    for (row, opt_v) in projected.into_iter().enumerate() {
        if let Some(v) = opt_v
            && v.is_finite()
        {
            col.set_value(row, StataValue::Numeric(StataNum::from_f64(v)))?;
        }
    }
    if session.dataset().variable_index(name).is_some() {
        session.dataset_mut().replace_variable_data(name, col)?;
        session
            .dataset_mut()
            .set_variable_label(name, Some(label.to_string()))?;
        Ok(())
    } else {
        let mut var = StataVariable::new(name, col);
        var.label = Some(label.to_string());
        session.dataset_mut().add_variable(var)
    }
}

fn weighted_norm(col: &[f64], sqrt_w: &[f64]) -> f64 {
    col.iter()
        .zip(sqrt_w.iter())
        .map(|(&v, &sw)| {
            let x = v * sw;
            x * x
        })
        .sum::<f64>()
        .sqrt()
}

fn gs_residual_vec(basis: &[Vec<f64>], col: &[f64], sqrt_w: &[f64]) -> Vec<f64> {
    let mut r: Vec<f64> = col
        .iter()
        .zip(sqrt_w.iter())
        .map(|(&v, &sw)| v * sw)
        .collect();
    // Two-pass modified Gram-Schmidt for full IEEE-754 orthogonality.
    for _ in 0..2 {
        for q in basis {
            let dot: f64 = r.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
            for (ri, &qi) in r.iter_mut().zip(q.iter()) {
                *ri -= dot * qi;
            }
        }
    }
    r
}

fn gs_residual_norm(basis: &[Vec<f64>], col: &[f64], sqrt_w: &[f64]) -> f64 {
    let r = gs_residual_vec(basis, col, sqrt_w);
    r.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

fn gs_try_append(basis: &mut Vec<Vec<f64>>, col: &[f64], sqrt_w: &[f64]) -> Option<Vec<f64>> {
    let norm0 = weighted_norm(col, sqrt_w);
    if norm0 <= 1e-12 {
        return None;
    }
    let r = gs_residual_vec(basis, col, sqrt_w);
    gs_append_residual(basis, r, norm0)
}

/// Appends the residual `r` of a column with the norm `norm0`, unless almost nothing is left of it.
fn gs_append_residual(basis: &mut Vec<Vec<f64>>, mut r: Vec<f64>, norm0: f64) -> Option<Vec<f64>> {
    let r_norm = r.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if r_norm <= 1e-11 * norm0 {
        return None;
    }
    for ri in &mut r {
        *ri /= r_norm;
    }
    basis.push(r.clone());
    Some(r)
}

/// `ivreg2` treats a column as collinear when the columns before it leave less than this share of
/// its sum of squares unexplained, or less than [`IVREG2_MIN_UNEXPLAINED_SS`] of it (black-box
/// Stata 19.5, `(t + C)^j` for `C` in 0..1e5 and columns scaled to a set sum of squares). The sum
/// of squares is about the mean when the model has a constant, and about zero with `noconstant`.
const IVREG2_MIN_UNEXPLAINED_SHARE: f64 = 1e-9;
const IVREG2_MIN_UNEXPLAINED_SS: f64 = 1e-19;

/// Columns accepted so far as linearly independent, taken in order. Every list `ivreg2` checks
/// (endogenous, included, excluded) goes through one of these, so all use the same tolerance.
#[derive(Clone)]
struct CollinScreen<'w> {
    basis: Vec<Vec<f64>>,
    /// Leading basis columns that hold the constant (0 or 1).
    n_cons: usize,
    sqrt_w: &'w [f64],
    /// `ivreg2`'s absolute floor in units of the weights; `None` (`absorb()`) only counts
    /// collinearity up to rounding.
    min_ss: Option<f64>,
}

impl<'w> CollinScreen<'w> {
    fn new(ones: Option<&[f64]>, sqrt_w: &'w [f64], min_ss: Option<f64>) -> Self {
        let mut basis = Vec::new();
        if let Some(ones) = ones {
            gs_try_append(&mut basis, ones, sqrt_w);
        }
        Self {
            n_cons: basis.len(),
            basis,
            sqrt_w,
            min_ss,
        }
    }

    /// Direction of what the kept columns leave of `col`; `None` if it is zero or collinear.
    fn unexplained(&self, col: &[f64]) -> Option<Vec<f64>> {
        let mut rest = gs_residual_vec(&self.basis, col, self.sqrt_w);
        let left = rest.iter().map(|v| v * v).sum::<f64>().sqrt();
        let collinear = match self.min_ss {
            Some(min_ss) => {
                let total = gs_residual_norm(&self.basis[..self.n_cons], col, self.sqrt_w);
                left * left < min_ss.max(IVREG2_MIN_UNEXPLAINED_SHARE * total * total)
            }
            None => {
                let norm = weighted_norm(col, self.sqrt_w);
                norm <= 1e-12 || left <= 1e-11 * norm
            }
        };
        if collinear {
            return None;
        }
        rest.iter_mut().for_each(|v| *v /= left);
        Some(rest)
    }

    fn explains(&self, col: &[f64]) -> bool {
        self.unexplained(col).is_none()
    }

    /// Keep `col` unless the kept columns explain it; returns whether it was kept.
    fn keep(&mut self, col: &[f64]) -> bool {
        let rest = self.unexplained(col);
        let kept = rest.is_some();
        self.basis.extend(rest);
        kept
    }
}

/// `col` less its first value, if it stays within a millionth of that value. The difference is
/// exact, while the little a column like `1e6 + 1e-5*z` varies would drown in rounding as it is.
/// Beside a constant the two are interchangeable.
fn without_level(col: &[f64]) -> Option<Vec<f64>> {
    let level = *col.first()?;
    let flat = level != 0.0 && col.iter().all(|v| (v - level).abs() <= 1e-6 * level.abs());
    flat.then(|| col.iter().map(|v| v - level).collect())
}

fn embed_iv_b_v(
    k_total: usize,
    k_fr: usize,
    fr_to_combined: &[usize],
    fr_omitted: &[bool],
    b_data: &[f64],
    v_data: &[f64],
    v_scale: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut b_full = vec![0.0f64; k_total];
    let mut v_full = vec![0.0f64; k_total * k_total];
    for a in 0..k_fr {
        if fr_omitted[a] {
            continue;
        }
        let full_a = fr_to_combined[a];
        let ba = b_data[a];
        b_full[full_a] = if ba.is_finite() { ba } else { 0.0 };
        for b in 0..k_fr {
            if fr_omitted[b] {
                continue;
            }
            let full_b = fr_to_combined[b];
            let vab = v_data[a * k_fr + b] * v_scale;
            v_full[full_a * k_total + full_b] = if vab.is_finite() { vab } else { 0.0 };
        }
    }
    for i in 0..k_total {
        for j in (i + 1)..k_total {
            let avg = 0.5 * (v_full[i * k_total + j] + v_full[j * k_total + i]);
            v_full[i * k_total + j] = avg;
            v_full[j * k_total + i] = avg;
        }
    }
    (b_full, v_full)
}

fn format_bw(bw: f64) -> String {
    if (bw - bw.round()).abs() < 1e-12 {
        format!("{}", bw.round() as i64)
    } else {
        format!("{bw}")
    }
}

// =============================================================================================
// `ivreg2` first-stage / C-statistic / `partial()` helpers
// =============================================================================================

/// Row names of `ivreg2`'s `e(first)` (one column per endogenous regressor).
const FIRST_ROWS: [&str; 21] = [
    "rmse", "sheapr2", "pr2", "F", "df", "df_r", "pvalue", "SWF", "SWFdf1", "SWFdf2", "SWFp",
    "SWchi2", "SWchi2p", "SWr2", "APF", "APFdf1", "APFdf2", "APFp", "APchi2", "APchi2p", "APr2",
];

/// Options Stata 19.5 `ivreg2` accepts (black-box `r(0)`) that Rustata does not implement:
/// the name for a named `r(199)`.
fn ivreg2_unimplemented_option(lower: &str) -> Option<&'static str> {
    const NAMES: &[&str] = &[
        "rf",
        "saverf",
        "saverfprefix",
        "savesfirst",
        "savesfprefix",
        "redundant",
        "center",
        "noid",
        "nocollin",
        "eform",
        "depname",
        "plus",
        "nooutput",
        "noomitted",
        "vsquish",
        "noemptycells",
        "baselevels",
        "allbaselevels",
        "dofminus",
        "sdofminus",
        "nopartialsmall",
        "kiefer",
        "wmatrix",
        "smatrix",
    ];
    NAMES.iter().find(|n| **n == lower).copied()
}

/// The VCE the C statistics' `S` matrix follows.
enum CivVce {
    Iid,
    Robust,
    /// Cluster id per solver row and the number of clusters.
    Cluster(Vec<usize>, usize),
}

/// Dense IV data over the solver rows: `w` are the (normalized) analytic or frequency weights,
/// `rw` the per-row multiplier of `z z' e^2` in the robust `S` (`w^2` for aweights, `w` for
/// fweights).
struct CivCtx<'a> {
    y: &'a [f64],
    w: &'a [f64],
    rw: &'a [f64],
    vce: &'a CivVce,
}

fn civ_factor_key(values: &OwnedFactorValues, row: usize) -> Vec<u8> {
    match values {
        OwnedFactorValues::Num(v) => {
            let mut key = vec![0u8];
            key.extend(stata_f64_sort_key(v[row]).to_be_bytes());
            key
        }
        OwnedFactorValues::Str { bytes, offsets } => {
            let mut key = vec![1u8];
            key.extend(&bytes[offsets[row] as usize..offsets[row + 1] as usize]);
            key
        }
    }
}

fn f64_cell(v: f64) -> MatrixCell {
    if v.is_finite() {
        MatrixCell::Finite(v)
    } else {
        MatrixCell::Missing(StataMissing::Dot)
    }
}

/// `A' W B` (row-major `a.len() x b.len()`).
fn civ_gram(a: &[&[f64]], b: &[&[f64]], w: &[f64]) -> Vec<f64> {
    column_products(a, w, b)
}

/// `A' W v`.
fn civ_xty(a: &[&[f64]], v: &[f64], w: &[f64]) -> Vec<f64> {
    column_products(a, w, &[v])
}

/// Scale-invariant symmetric inverse of a row-major `n x n` matrix `m` (`None` if rank < `n`).
fn civ_inv_scaled(m: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 || m.len() != n * n {
        return None;
    }
    let (inv, rank) = stata_invsym_scaled(m, n);
    if rank == n && inv.iter().all(|v| v.is_finite()) {
        Some(inv)
    } else {
        None
    }
}

/// Condition number `max(eig) / min(eig)` of symmetric PSD weighted Gram matrix `cols' W cols`.
/// Returns `None` (`.`) when the matrix is singular or numerically rank-deficient (`min_ev <= 0`
/// or `min_ev <= 1e-15 * max_ev`), preventing negative/roundoff noise eigenvalues from producing
/// spurious `1e18`–`1e31` condition numbers.
fn civ_cond_gram(cols: &[&[f64]], w: &[f64]) -> Option<f64> {
    let p = cols.len();
    if p == 0 {
        return None;
    }
    let g = civ_gram(cols, cols, w);
    let (evals, _) = sym_eigen_desc(&g, p);
    let max_ev = evals.first().copied()?;
    let min_ev = evals.last().copied()?;
    if !max_ev.is_finite()
        || !min_ev.is_finite()
        || max_ev <= 0.0
        || min_ev <= 0.0
        || min_ev <= 1e-15 * max_ev
    {
        return None;
    }
    let cond = max_ev / min_ev;
    cond.is_finite().then_some(cond)
}

/// `v' M v`.
fn civ_quad(m: &[f64], v: &[f64]) -> f64 {
    let n = v.len();
    (0..n)
        .map(|i| (0..n).map(|j| v[i] * m[i * n + j] * v[j]).sum::<f64>())
        .sum()
}

/// Residuals of the GMM estimator of `y` on `x` with instruments `z` and weight matrix
/// `winv` (`(Z'WZ)^-1` gives 2SLS).
fn civ_gmm_resid(ctx: &CivCtx<'_>, x: &[&[f64]], z: &[&[f64]], winv: &[f64]) -> Option<Vec<f64>> {
    let (k, l) = (x.len(), z.len());
    let zx = civ_gram(z, x, ctx.w);
    let zy = civ_xty(z, ctx.y, ctx.w);
    // B = ZX' Winv (k x l).
    let mut bmat = vec![0.0; k * l];
    for i in 0..k {
        for j in 0..l {
            bmat[i * l + j] = (0..l).map(|m| zx[m * k + i] * winv[m * l + j]).sum();
        }
    }
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            a[i * k + j] = (0..l).map(|m| bmat[i * l + m] * zx[m * k + j]).sum();
        }
    }
    let rhs: Vec<f64> = (0..k)
        .map(|i| (0..l).map(|m| bmat[i * l + m] * zy[m]).sum())
        .collect();
    let ainv = civ_inv_scaled(&a, k)?;
    let beta: Vec<f64> = (0..k)
        .map(|i| (0..k).map(|j| ainv[i * k + j] * rhs[j]).sum())
        .collect();
    let mut resid = fitted_columns(ctx.y.len(), x, &beta);
    for (fit, y) in resid.iter_mut().zip(ctx.y) {
        *fit = y - *fit;
    }
    Some(resid)
}

/// The `S` matrix (`l x l`) of the moment conditions at residuals `e`.
fn civ_s(ctx: &CivCtx<'_>, z: &[&[f64]], e: &[f64]) -> Vec<f64> {
    let l = z.len();
    match ctx.vce {
        CivVce::Iid => {
            let sw: f64 = ctx.w.iter().sum();
            let s2 = e.iter().zip(ctx.w).map(|(e, w)| w * e * e).sum::<f64>() / sw;
            civ_gram(z, z, ctx.w).into_iter().map(|v| v * s2).collect()
        }
        CivVce::Robust => {
            let rw: Vec<f64> = e.iter().zip(ctx.rw).map(|(e, w)| w * e * e).collect();
            civ_gram(z, z, &rw)
        }
        CivVce::Cluster(ids, g) => {
            let mut scores = vec![0.0; g * l];
            for (r, &id) in ids.iter().enumerate() {
                let we = ctx.w[r] * e[r];
                for (sum, z) in scores[id * l..][..l].iter_mut().zip(z) {
                    *sum += z[r] * we;
                }
            }
            let scores = Table::rows(&scores, l);
            let mut s = products(scores, &vec![1.0; *g], scores, Cells::Upper, 1);
            mirror_upper(&mut s, l);
            s
        }
    }
}

/// Hansen's `J` of the efficient GMM estimator with moment covariance `s`.
fn civ_j(ctx: &CivCtx<'_>, x: &[&[f64]], z: &[&[f64]], s: &[f64]) -> Option<f64> {
    let sinv = civ_inv_scaled(s, z.len())?;
    let e = civ_gmm_resid(ctx, x, z, &sinv)?;
    let g = civ_xty(z, &e, ctx.w);
    Some(civ_quad(&sinv, &g))
}

/// Weighted L2 norm `sqrt(sum_i w_i * col_i^2)`.
fn civ_col_norm(col: &[f64], w: &[f64]) -> f64 {
    col.iter()
        .zip(w)
        .map(|(&v, &wi)| wi * v * v)
        .sum::<f64>()
        .sqrt()
}

/// The C (difference-in-Sargan/Hansen) statistic of the instruments of `z_full` outside `sub`:
/// `J(z_full) - J(z_full[sub])`, both on the `S` of the efficient 2SLS fit with all of
/// `z_full`. Columns are L2-normalized before Gram/S inversion so rescaling any single regressor
/// or instrument (e.g. `1e-8 * h` or `1e8 * h`) leaves the C-statistic invariant. `None` when the
/// restricted model is underidentified or `S` is singular.
fn civ_c_statistic(
    ctx: &CivCtx<'_>,
    x: &[&[f64]],
    z_full: &[&[f64]],
    sub: &[usize],
    estimator: Option<&KClass>,
) -> Option<(f64, usize)> {
    let l = z_full.len();
    if sub.len() < x.len() || sub.len() >= l {
        return None;
    }
    let y_norm = civ_col_norm(ctx.y, ctx.w);
    let y_scale = if y_norm > 0.0 && y_norm.is_finite() {
        y_norm
    } else {
        1.0
    };
    let y_n: Vec<f64> = ctx.y.iter().map(|&v| v / y_scale).collect();
    let mut x_n: Vec<Vec<f64>> = Vec::with_capacity(x.len());
    for col in x {
        let nrm = civ_col_norm(col, ctx.w);
        if !(nrm > 0.0 && nrm.is_finite()) {
            return None;
        }
        x_n.push(col.iter().map(|&v| v / nrm).collect());
    }
    let mut z_n: Vec<Vec<f64>> = Vec::with_capacity(l);
    for col in z_full {
        let nrm = civ_col_norm(col, ctx.w);
        if !(nrm > 0.0 && nrm.is_finite()) {
            return None;
        }
        z_n.push(col.iter().map(|&v| v / nrm).collect());
    }
    let ctx_n = CivCtx {
        y: &y_n,
        w: ctx.w,
        rw: ctx.rw,
        vce: ctx.vce,
    };
    let x_nr: Vec<&[f64]> = x_n.iter().map(Vec::as_slice).collect();
    let z_nr: Vec<&[f64]> = z_n.iter().map(Vec::as_slice).collect();

    let e = match estimator {
        Some(estimator) => estimator.residuals(&ctx_n, &x_nr, &z_nr)?,
        None => {
            let zz_inv = civ_inv_scaled(&civ_gram(&z_nr, &z_nr, ctx_n.w), l)?;
            civ_gmm_resid(&ctx_n, &x_nr, &z_nr, &zz_inv)?
        }
    };
    let s = civ_s(&ctx_n, &z_nr, &e);
    // Check positive definiteness on the diagonal-normalized correlation matrix of `S` so tiny
    // or huge regressor/instrument scales never trigger spurious singularity.
    let mut d_inv = vec![0.0f64; l];
    for i in 0..l {
        let diag = s[i * l + i];
        if !(diag > 0.0 && diag.is_finite()) {
            return None;
        }
        d_inv[i] = 1.0 / diag.sqrt();
    }
    let mut s_corr = vec![0.0f64; l * l];
    for i in 0..l {
        for j in 0..l {
            s_corr[i * l + j] = s[i * l + j] * d_inv[i] * d_inv[j];
        }
    }
    let (eig, _) = rustata_mata::jacobi::jacobi_symmetric(&s_corr, l);
    let min_eig = eig.iter().fold(f64::INFINITY, |m, v| m.min(*v));
    if !(min_eig.is_finite() && min_eig > 1e-11) {
        return None;
    }
    let j_full = match (estimator, ctx_n.vce) {
        // Sargan's statistic is at the estimate itself.
        (Some(_), CivVce::Iid) => civ_quad(&civ_inv_scaled(&s, l)?, &civ_xty(&z_nr, &e, ctx_n.w)),
        _ => civ_j(&ctx_n, &x_nr, &z_nr, &s)?,
    };
    let z_sub: Vec<&[f64]> = sub.iter().map(|&i| z_nr[i]).collect();
    let s_ref = &s;
    let s_sub: Vec<f64> = sub
        .iter()
        .flat_map(|&i| sub.iter().map(move |&j| s_ref[i * l + j]))
        .collect();
    let j_sub = civ_j(&ctx_n, &x_nr, &z_sub, &s_sub)?;
    let diff = j_full - j_sub;
    diff.is_finite().then_some((diff, l - sub.len()))
}

/// r(198) unless every variable that `tokens` name in option `what` is one of `allowed_vars`
/// (`partial()` also takes `_cons`).
fn check_named_role(
    dataset: &StataDataset,
    tokens: &[String],
    allowed_vars: &[&String],
    what: &str,
) -> Result<(), SessionError> {
    for tok in tokens {
        if what == "partial" && tok == "_cons" {
            continue;
        }
        if tok.contains('.') || tok.contains('#') {
            let pre = fv_preparse_list(dataset, tok)?;
            for v in &pre.referenced_vars {
                if !allowed_vars.iter().any(|a| a.as_str() == v.as_str()) {
                    return Err(SessionError::syntax(format!(
                        "{tok} listed in {what}() is not in the required regressor list"
                    )));
                }
            }
        } else {
            let resolved = resolve_var_abbrev(dataset, tok);
            if !allowed_vars.iter().any(|a| a.as_str() == resolved.as_str()) {
                return Err(SessionError::syntax(format!(
                    "{tok} listed in {what}() is not {}",
                    match what {
                        "endog" => "an endogenous regressor",
                        "orthog" => "an instrument",
                        _ => "an included exogenous regressor",
                    }
                )));
            }
        }
    }
    Ok(())
}

/// The expanded `partial()` terms other than `_cons`: name and key of the model column each means.
fn partial_term_keys(
    dataset: &StataDataset,
    rows: &[usize],
    partial_raw: &[String],
) -> Result<Vec<(String, IvOrderedCellKey)>, SessionError> {
    let terms: Vec<&str> = partial_raw
        .iter()
        .map(String::as_str)
        .filter(|tok| *tok != "_cons")
        .collect();
    if terms.is_empty() {
        return Ok(Vec::new());
    }
    Ok(fv_expand_list(dataset, rows, &terms.join(" "))?
        .into_iter()
        .map(|col| {
            let key = normalized_ordered_cell_key(col.ordered_cell_key());
            (col.stripe, key)
        })
        .collect())
}

/// Orthonormal basis (in the `w` inner product) of the span of the `partial()` columns.
///
/// Modified Gram-Schmidt, every direction removed twice, works on the columns themselves:
/// `partial(year year2)` beside a constant is nearly collinear, and its cross-product matrix is
/// numerically singular although the columns are not. A column that adds nothing to the span
/// of the earlier ones is skipped.
fn civ_partial_basis(cols: &[&[f64]], w: &[f64]) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for col in cols {
        let norm = civ_col_norm(col, w);
        if !(norm > 0.0 && norm.is_finite()) {
            continue;
        }
        let mut q: Vec<f64> = col.iter().map(|&v| v / norm).collect();
        civ_project_out(&mut q, &basis, w);
        let left = civ_col_norm(&q, w);
        if left > 1e-13 {
            q.iter_mut().for_each(|v| *v /= left);
            basis.push(q);
        }
    }
    basis
}

/// Subtract from `v` its projection on the orthonormal `basis`, in two passes.
fn civ_project_out(v: &mut [f64], basis: &[Vec<f64>], w: &[f64]) {
    for _ in 0..2 {
        for q in basis {
            let along: f64 = q
                .iter()
                .zip(v.iter())
                .zip(w)
                .map(|((q, v), w)| w * q * v)
                .sum();
            for (v, q) in v.iter_mut().zip(q) {
                *v -= along * q;
            }
        }
    }
}

/// `y` residualized on the span of a [`civ_partial_basis`].
fn civ_residualize(y: &[f64], basis: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    let mut resid = y.to_vec();
    civ_project_out(&mut resid, basis, w);
    resid
}

fn normalized_ordered_cell_key(key: IvOrderedCellKey) -> IvOrderedCellKey {
    match key {
        IvOrderedCellKey::Cell {
            ref factors,
            ref conts,
        } if factors.is_empty() && conts.len() == 1 => IvOrderedCellKey::Plain(conts[0].clone()),
        other => other,
    }
}

fn fitted_col_ordered_cell_key(col: &FittedColumnSpec) -> Option<IvOrderedCellKey> {
    let mut factors = Vec::new();
    let mut conts = Vec::new();
    for comp in &col.components {
        match comp {
            FittedComponent::Constant => return None,
            FittedComponent::FactorLevel { var, level, .. } => {
                factors.push((var.clone(), *level));
            }
            FittedComponent::Continuous { var, .. } => {
                conts.push(var.clone());
            }
        }
    }
    Some(normalized_ordered_cell_key(IvOrderedCellKey::Cell {
        factors,
        conts,
    }))
}

/// Compute first-stage moment covariance `e(S)` (and PSD-repaired `e(V)` when 2-way cluster +
/// `psd0`/`psda`) for `savefirst`, supporting IID, `robust`, 1-way/multi-way `cluster`, weights,
/// absorbed FEs, and `partial()`. Under 2-way cluster + `psd0`/`psda`, repairs the joint
/// `(1 + K1)*L_act` stacked reduced-form + first-stage moment covariance matrix `[u_rf*Z, v_1*Z,
/// ...]` and extracts the `target_eq`-th diagonal block, matching live Stata `ivreg2` / `ivreghdfe`.
#[allow(clippy::too_many_arguments)]
fn compute_first_stage_s_and_v(
    fr_session: &FrSession,
    opt_robust: bool,
    opt_psd: Psd,
    df_r_first: f64,
    joint_resids: &[&[f64]],
    target_eq: usize,
    z_cols: &[&[f64]],
    threads: usize,
) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
    let n = fr_session.n();
    let l = z_cols.len();
    let v_hat = *joint_resids.get(target_eq)?;
    if n < 2 || l == 0 || v_hat.len() != n {
        return None;
    }
    let row_order = fr_session.absorber().row_order();
    let (wv, rw, big_n): (Vec<f64>, Vec<f64>, f64) =
        match (fr_session.weight_kind(), fr_session.weights()) {
            (fixreg_core::api::WeightKind::Fweight, Some(raw)) => {
                let wv: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = wv.iter().sum();
                (wv.clone(), wv, s)
            }
            (
                fixreg_core::api::WeightKind::Aweight | fixreg_core::api::WeightKind::Pweight,
                Some(raw),
            ) => {
                let raw_ord: Vec<f64> = (0..n).map(|i| raw[row_order[i] as usize]).collect();
                let s: f64 = raw_ord.iter().sum();
                if s <= 0.0 {
                    return None;
                }
                let scale = (n as f64) / s;
                let wv: Vec<f64> = raw_ord.into_iter().map(|v| v * scale).collect();
                let rw: Vec<f64> = wv.iter().map(|v| v * v).collect();
                (wv, rw, n as f64)
            }
            _ => (vec![1.0; n], vec![1.0; n], n as f64),
        };
    if big_n <= 1.0 {
        return None;
    }
    let mut z_ord = vec![0.0f64; n * l];
    let mut v_ord = vec![0.0f64; n];
    for i in 0..n {
        let src = row_order[i] as usize;
        v_ord[i] = v_hat[src];
        for (a, col) in z_cols.iter().enumerate() {
            z_ord[i * l + a] = col[src];
        }
    }
    let dims = fr_session.clusters();
    let d_cnt = dims.len();
    if d_cnt > 4 {
        return None;
    }

    if d_cnt >= 2 && opt_psd != Psd::None {
        let active_idx: Vec<usize> = (0..l)
            .filter(|&a| {
                let ss: f64 = (0..n)
                    .map(|i| wv[i] * z_ord[i * l + a] * z_ord[i * l + a])
                    .sum();
                ss > 1e-24
            })
            .collect();
        let la = active_idx.len();
        if la == 0 {
            return Some((vec![0.0f64; l * l], None));
        }
        let m_eq = joint_resids.len();
        let dim = m_eq * la;
        let mut errors: Vec<Vec<f64>> = Vec::with_capacity(m_eq);
        for res in joint_resids {
            if res.len() != n {
                return None;
            }
            let res = row_order.iter().map(|&row| res[row as usize]);
            errors.push(res.zip(&wv).map(|(e, w)| w * e).collect());
        }
        // The instruments that vary, side by side.
        let active: Vec<f64> = (0..n)
            .flat_map(|i| active_idx.iter().map(move |&a| (i, a)))
            .map(|(i, a)| z_ord[i * l + a])
            .collect();
        let active = Table::rows(&active, la);
        let mut s_joint =
            ClusterSets::new(dims, row_order).outer_products(&errors, active, threads);
        s_joint.iter_mut().for_each(|v| *v /= big_n);
        let (evals, evecs) = sym_eigen_desc(&s_joint, dim);
        let base_t = target_eq * la;
        let mut om_psd = vec![0.0f64; la * la];
        for i in 0..la {
            for j in 0..la {
                let mut acc = 0.0;
                for m in 0..dim {
                    let lam = match opt_psd {
                        Psd::Abs => evals[m].abs(),
                        Psd::Zero => evals[m].max(0.0),
                        Psd::None => evals[m],
                    };
                    acc += evecs[(base_t + i) * dim + m] * lam * evecs[(base_t + j) * dim + m];
                }
                om_psd[i * la + j] = acc;
            }
        }
        for r in 0..la {
            for c in 0..r {
                let avg = 0.5 * (om_psd[r * la + c] + om_psd[c * la + r]);
                om_psd[r * la + c] = avg;
                om_psd[c * la + r] = avg;
            }
        }
        let mut omega = vec![0.0f64; l * l];
        for (r, &ra) in active_idx.iter().enumerate() {
            for (c, &ca) in active_idx.iter().enumerate() {
                omega[ra * l + ca] = om_psd[r * la + c];
            }
        }
        let mut zz_sub = products(active, &wv, active, Cells::Upper, threads);
        mirror_upper(&mut zz_sub, la);
        let (zz_inv, _) = stata_invsym_scaled(&zz_sub, la);
        let s_psd_sub: Vec<f64> = om_psd.iter().map(|&v| v * big_n).collect();
        let mut v_sub = dense_mul(
            &dense_mul(&zz_inv, la, la, &s_psd_sub, la),
            la,
            la,
            &zz_inv,
            la,
        );
        // Black-box Stata `ivreg2` / `ivreghdfe`: stored first-stage `e(V)` under multi-way
        // clustering ALWAYS applies the finite-sample multiplier `(N - 1) / df_r_first * G / (G - 1)`
        // regardless of whether `small` was specified on the outer IV command.
        let g_min = dims.iter().map(|c| c.g).min().unwrap_or(0) as f64;
        if g_min > 1.0 && df_r_first > 0.0 {
            let adj = (big_n - 1.0) / df_r_first * g_min / (g_min - 1.0);
            for val in &mut v_sub {
                *val *= adj;
            }
        }
        let mut v_out = vec![0.0f64; l * l];
        for (r, &ra) in active_idx.iter().enumerate() {
            for (c, &ca) in active_idx.iter().enumerate() {
                let avg = 0.5 * (v_sub[r * la + c] + v_sub[c * la + r]);
                v_out[ra * l + ca] = avg;
                v_out[ca * l + ra] = avg;
            }
        }
        return Some((omega, Some(v_out)));
    }

    let z = Table::rows(&z_ord, l);
    let omega = if d_cnt > 0 {
        let errors = [weighted(&wv, &v_ord)];
        let mut s = ClusterSets::new(dims, row_order).outer_products(&errors, z, threads);
        s.iter_mut().for_each(|v| *v /= big_n);
        s
    } else {
        let factors: Vec<f64> = if opt_robust {
            let factors = rw.iter().zip(&v_ord);
            factors.map(|(w, v)| w * v * v / big_n).collect()
        } else {
            let squares = wv.iter().zip(&v_ord).map(|(w, v)| w * v * v);
            let scale = squares.fold(0.0, |sum, v| sum + v) / (big_n * big_n);
            wv.iter().map(|w| w * scale).collect()
        };
        let mut s = products(z, &factors, z, Cells::Upper, threads);
        mirror_upper(&mut s, l);
        s
    };
    Some((omega, None))
}

fn civ_ftail(df1: f64, df2: f64, f: f64) -> f64 {
    if !(f.is_finite() && df1 > 0.0 && df2 > 0.0) {
        return f64::NAN;
    }
    FisherSnedecor::new(df1, df2).map_or(f64::NAN, |d| d.sf(f))
}

/// Post a C statistic as `e(<stat>)`, `e(<stat>p)`, `e(<stat>df)` and the tested list.
/// When the C-statistic cannot be computed: posts `.` if the main model's moment covariance `S`
/// is already singular (`main_s_singular`), otherwise posts `0`.
fn post_c_statistic(
    scalars: &mut BTreeMap<String, StataScalar>,
    macros: &mut BTreeMap<String, String>,
    (stat, p, df, list): (&str, &str, &str, &str),
    result: Option<(f64, usize)>,
    main_s_singular: bool,
    names: &[String],
) {
    match result {
        Some((c, d)) => {
            let pval = ChiSquared::new(d as f64).map_or(f64::NAN, |dist| dist.sf(c.max(0.0)));
            scalars.insert(stat.to_string(), StataScalar::from_f64(c));
            scalars.insert(p.to_string(), StataScalar::from_f64(pval));
            scalars.insert(df.to_string(), StataScalar::from_f64(d as f64));
            macros.insert(list.to_string(), names.join(" "));
        }
        None => {
            if main_s_singular {
                scalars.insert(stat.to_string(), StataScalar::Missing(StataMissing::Dot));
            } else {
                scalars.insert(stat.to_string(), StataScalar::from_f64(0.0));
            }
        }
    }
}

// =============================================================================================
// Standalone `ranktest` — Kleibergen-Paap / Anderson / Cragg-Donald Rank Test
// =============================================================================================

const RANKTEST_VERSION: &str = "02.0.04";

/// Execute standalone `ranktest (varlist1) (varlist2) [if] [in] [weight] [, partial() noconstant
/// robust cluster() bw() kernel() wald full null allrank rr() small center psd0 psda version]`.
///
/// Honors Stata's community-command dispatch order: an explicit in-memory `program define ranktest`
/// always shadows the native implementation, and project-local `ranktest.ado` overrides are
/// respected under `Auto` / `PreferAdo` policies before running the native ranktest engine.
pub fn exec_ranktest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    if let Some((prog, ado_file)) = resolve_shadowing_ranktest_program(session)? {
        return run_shadowing_user_program(session, &prog, ado_file, rest);
    }
    with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| exec_ranktest_inner(session, rest))
    })
}

fn resolve_shadowing_ranktest_program(
    session: &mut StataSession,
) -> Result<Option<(crate::session::UserProgram, Option<String>)>, SessionError> {
    use crate::runtime::ado_loader::{AdoSearchScope, find_non_stub_ado_path, try_autoload_scoped};
    use crate::session::CommunityDispatchPolicy;

    const CMD: &str = "ranktest";

    // Explicit in-memory `program define ranktest` always shadows community commands.
    if session.program(CMD).is_some() && session.ado_provenance(CMD).is_none() {
        return Ok(session.program(CMD).cloned().map(|p| (p, None)));
    }

    let with_prov = |session: &StataSession| {
        let ado_file = session.ado_provenance(CMD).map(|p| p.file_key());
        session.program(CMD).cloned().map(|p| (p, ado_file))
    };

    match session.community_dispatch_policy() {
        CommunityDispatchPolicy::PreferNative => {
            if let Some(local_path) =
                find_non_stub_ado_path(session, CMD, AdoSearchScope::ProjectLocal)
                && session.record_shadowed_local_ado_warning(CMD, local_path.clone())
            {
                session.write_output_line(&format!(
                    "note: native Rustata {CMD} forced (--prefer-native), shadowing local ado {}",
                    local_path.display()
                ));
            }
            Ok(None)
        }
        CommunityDispatchPolicy::PreferAdo => {
            if let Some(found) = with_prov(session) {
                return Ok(Some(found));
            }
            if try_autoload_scoped(session, CMD, AdoSearchScope::All, true)? {
                return Ok(with_prov(session));
            }
            Ok(None)
        }
        CommunityDispatchPolicy::Auto => {
            if let Some(prov) = session.ado_provenance(CMD) {
                if prov.project_local {
                    return Ok(with_prov(session));
                }
                let _ = session.drop_program(CMD);
            }
            if try_autoload_scoped(session, CMD, AdoSearchScope::ProjectLocal, true)? {
                return Ok(with_prov(session));
            }
            Ok(None)
        }
    }
}

fn tokenize_shadow_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = args.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"`\"") {
            i += 2;
            let start = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i..].starts_with(b"`\"") {
                    depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"\"'") {
                    depth -= 1;
                    if depth == 0 {
                        out.push(args[start..i].to_string());
                        i += 2;
                        break;
                    }
                    i += 2;
                } else {
                    let ch = args[i..].chars().next().expect("valid char boundary");
                    i += ch.len_utf8();
                }
            }
        } else if bytes[i] == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            out.push(args[start..i].to_string());
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(args[start..i].to_string());
        }
    }
    out
}

fn run_shadowing_user_program(
    session: &mut StataSession,
    program: &crate::session::UserProgram,
    ado_file: Option<String>,
    args_text: &str,
) -> Result<(), SessionError> {
    const MAX_SHADOW_DEPTH: usize = 64;
    let depth = session.local_frame_depth();
    if depth > MAX_SHADOW_DEPTH {
        return Err(SessionError::runtime(
            198,
            format!("maximum program nesting depth ({MAX_SHADOW_DEPTH}) exceeded"),
        ));
    }

    let is_sortpreserve = program
        .lines
        .iter()
        .map(|l| l.raw_source.trim())
        .take_while(|l| l.starts_with("*! rustata: "))
        .any(|l| l == "*! rustata: sortpreserve");

    session.push_local_frame();
    let sortpreserve = if is_sortpreserve {
        match crate::runtime::begin_sortpreserve(session) {
            Ok(saved) => {
                session.set_local_macro("_sortindex", saved.position_var.clone());
                Some(saved)
            }
            Err(err) => {
                session.pop_local_frame();
                return Err(err);
            }
        }
    } else {
        None
    };

    session.push_program_class(program.class);
    crate::runtime::ado_spine::enter_program(session);
    session.push_ado_context(ado_file);
    let caller_version = session.version().to_string();
    let caller_user_version = session.user_version().to_string();
    let caller_rng = session.rng_setting();
    let trimmed_args = args_text.trim();
    if !trimmed_args.is_empty() {
        session.set_local_macro("0", trimmed_args);
        for (idx, token) in tokenize_shadow_args(trimmed_args).into_iter().enumerate() {
            session.set_local_macro((idx + 1).to_string(), token);
        }
        crate::runtime::macros::refresh_positional_star(session);
    }

    let body = program
        .lines
        .iter()
        .map(|line| line.raw_source.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    let run_result = crate::runtime::control_flow::keep_else_state(session, |session| {
        crate::runtime::execute_source_at_depth(
            session,
            &program.name,
            &body,
            None,
            depth,
            program.delimit_semicolon,
        )
    });
    session.pop_ado_context();
    crate::runtime::ado_spine::exit_program(session);
    session.set_version(caller_version);
    session.set_user_version(caller_user_version);
    session.select_rng(caller_rng);
    if let Some(saved) = sortpreserve {
        session.restore_at_program_end();
        crate::runtime::end_sortpreserve(session, saved);
    }
    session.pop_program_class();
    session.pop_local_frame();
    run_result.map(|_| ())
}

/// Parse `ranktest` main varlists:
/// - `(varlist1) (varlist2)`
/// - `var1 (varlist2)`
/// - `var1 var2`
fn split_ranktest_varlists(raw: &str) -> Result<(String, String), SessionError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let bytes = s.as_bytes();
    let mut pos = 0usize;

    let parse_group = |start: usize| -> Result<(String, usize, bool), SessionError> {
        let mut i = start;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(SessionError::runtime(198, "invalid ranktest syntax"));
        }
        if bytes[i] == b'(' {
            let mut depth = 0usize;
            let content_start = i + 1;
            let mut j = i;
            while j < bytes.len() {
                if bytes[j] == b'(' {
                    depth += 1;
                } else if bytes[j] == b')' {
                    depth -= 1;
                    if depth == 0 {
                        let inner = s[content_start..j].trim().to_string();
                        if inner.is_empty() {
                            return Err(SessionError::runtime(198, "empty varlist in parentheses"));
                        }
                        return Ok((inner, j + 1, true));
                    }
                }
                j += 1;
            }
            Err(SessionError::runtime(198, "unbalanced parentheses"))
        } else {
            let tok_start = i;
            let mut depth = 0usize;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'(' {
                    depth += 1;
                } else if b == b')' {
                    if depth == 0 {
                        return Err(SessionError::runtime(198, "unmatched closing parenthesis"));
                    }
                    depth -= 1;
                } else if b.is_ascii_whitespace() && depth == 0 {
                    break;
                }
                i += 1;
            }
            Ok((s[tok_start..i].to_string(), i, false))
        }
    };

    let (v1, next_pos, p1) = parse_group(pos)?;
    pos = next_pos;
    let (v2, end_pos, p2) = parse_group(pos)?;
    if !s[end_pos..].trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            "unexpected tokens after ranktest varlists",
        ));
    }
    // Black-box Stata `ranktest 02.0.04`: `(v1) v2` (parenthesized first list followed by
    // unparenthesized second list) is rejected with `r(198)`.
    if p1 && !p2 {
        return Err(SessionError::runtime(
            198,
            "second varlist must be parenthesized when first varlist is parenthesized",
        ));
    }
    Ok((v1, v2))
}

fn parse_ranktest_kernel(raw: &str) -> Result<Kernel, SessionError> {
    let lower = raw.trim().to_ascii_lowercase();
    let collapsed: String = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    match collapsed.as_str() {
        "bar" | "bartlett" => Ok(Kernel::Bartlett),
        "par" | "parzen" => Ok(Kernel::Parzen),
        "tru" | "truncated" => Ok(Kernel::Truncated),
        "thann" | "tukey-hanning" | "tukey hanning" => Ok(Kernel::TukeyHanning),
        "thamm" | "tukey-hamming" | "tukey hamming" => Ok(Kernel::TukeyHamming),
        "qs" | "qua" | "quadratic-spectral" | "quadratic spectral" => Ok(Kernel::QuadraticSpectral),
        "dan" | "daniell" | "danielle" => Ok(Kernel::Daniell),
        "ten" | "tent" => Ok(Kernel::Tent),
        _ => Err(SessionError::runtime(
            198,
            format!("invalid kernel `{raw}`"),
        )),
    }
}

fn ranktest_kernel_label(k: Kernel) -> &'static str {
    match k {
        Kernel::Bartlett => "Bartlett",
        Kernel::Parzen => "Parzen",
        Kernel::Truncated => "Truncated",
        Kernel::TukeyHanning => "Tukey-Hanning",
        Kernel::TukeyHamming => "Tukey-Hamming",
        Kernel::QuadraticSpectral => "Quadratic Spectral",
        Kernel::Daniell => "Danielle",
        Kernel::Tent => "Tent",
    }
}

/// Screen linearly independent columns of `mat` (`n x m`, row-major) using weighted QR/invsym,
/// returning indices of kept columns.
fn ranktest_screen_cols(mat: &[f64], n: usize, m: usize, wv: &[f64]) -> Vec<usize> {
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let weights: Vec<f64> = wv.iter().map(|&w| w.max(0.0)).collect();
    let sqrt_w: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
    let column = |j: usize| -> Vec<f64> { mat[j..].iter().step_by(m).copied().collect() };
    let norms: Vec<f64> = (0..m).map(|j| weighted_norm(&column(j), &sqrt_w)).collect();
    let mut kept: Vec<usize> = (0..m).filter(|&j| norms[j] > 1e-12).collect();
    // A norm can be too large for an `f64` where the sum of squares in the other function is not.
    let finite = norms.iter().all(|norm| norm.is_finite());
    if finite && are_far_from_collinear(mat, m, &kept, &weights) {
        return kept;
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    kept.retain(|&j| {
        let resid = gs_residual_vec(&basis, &column(j), &sqrt_w);
        weighted_norm(&resid, &sqrt_w) > 1e-10 * norms[j]
            && gs_append_residual(&mut basis, resid, norms[j]).is_some()
    });
    kept
}

/// Whether the columns `cols` of `mat` (`m` columns, row-major) are so far from collinear that the
/// residuals in [`ranktest_screen_cols`] need not be computed. The diagonal of the inverse of the
/// correlations is one over the share of its sum of squares that each column keeps given all others.
/// No share is below one over the sum of them: that must be more than the correlations can be off by,
/// and far more than the limit there. A pivot that is not small does not show this.
fn are_far_from_collinear(mat: &[f64], m: usize, cols: &[usize], weights: &[f64]) -> bool {
    // The limit is for residuals that are weighted twice.
    if weights.iter().any(|&w| w > 0.0 && w < 1e-7) {
        return false;
    }
    let k = cols.len();
    let (rows, columns) = (weights.len() as f64, k as f64);
    let rounding = 4.0 * columns * (rows + 2.0 * columns + 8.0) * f64::EPSILON;
    let sums = PairSums::new(k, weights, WeightOrder::First, 0.0, |j| {
        mat[cols[j]..].iter().step_by(m).copied()
    });
    // Cholesky factor of the correlations.
    let scale: Vec<f64> = (0..k).map(|j| sums.get(j, j).sqrt()).collect();
    let mut factor: Vec<Vec<f64>> = Vec::with_capacity(k);
    for a in 0..k {
        let mut row = Vec::with_capacity(a + 1);
        for b in 0..=a {
            let done: f64 = (row.iter().zip(factor.get(b).unwrap_or(&row)))
                .map(|(x, y)| x * y)
                .sum();
            let rest = sums.get(a, b) / scale[a] / scale[b] - done;
            if a > b {
                row.push(rest / factor[b][b]);
            } else if rest > 0.0 {
                row.push(rest.sqrt());
            } else {
                return false;
            }
        }
        factor.push(row);
    }
    // The sum of the squares in the inverse of the factor, column by column.
    let mut sum = 0.0;
    let mut inverse = vec![0.0; k];
    for c in 0..k {
        for a in c..k {
            let done: f64 = (c..a).map(|b| factor[a][b] * inverse[b]).sum();
            let one = f64::from(u8::from(a == c));
            inverse[a] = (one - done) / factor[a][a];
            sum += inverse[a] * inverse[a];
        }
    }
    sum * rounding.max(1e-9) < 1.0
}

/// Apply `psd0` or `psda` eigenvalue repair to a symmetric `dim x dim` matrix in place.
fn repair_psd_matrix(mat: &mut [f64], dim: usize, psd: Psd) {
    if psd == Psd::None || dim == 0 {
        return;
    }
    let (evals, evecs) = sym_eigen_desc(mat, dim);
    let mut fixed = vec![0.0f64; dim * dim];
    for k in 0..dim {
        let lam = match psd {
            Psd::None => evals[k],
            Psd::Zero => evals[k].max(0.0),
            Psd::Abs => evals[k].abs(),
        };
        if lam == 0.0 {
            continue;
        }
        for i in 0..dim {
            let li = lam * evecs[i * dim + k];
            for j in i..dim {
                fixed[i * dim + j] += li * evecs[j * dim + k];
            }
        }
    }
    for i in 0..dim {
        for j in 0..i {
            fixed[i * dim + j] = fixed[j * dim + i];
        }
    }
    mat.copy_from_slice(&fixed);
}

/// The declared series for `bw()` and `dkraay()`: a panel variable that is a text is r(109), and
/// a time that occurs twice in a panel, in any row of the data, r(451).
fn kernel_series(data: &StataDataset) -> Result<DeclaredSeries, SessionError> {
    let declared = DeclaredSeries::read(data)?;
    if declared.text {
        return Err(SessionError::type_mismatch("the panel variable is a text"));
    }
    if declared.repeats {
        let text = "repeated time values within panel";
        return Err(SessionError::runtime(451, text));
    }
    Ok(declared)
}

/// The times and the panels of `rows`, without missing values: a missing panel is one of its own,
/// and a row without a time is alone in one.
fn kernel_factors(
    data: &StataDataset,
    declared: &DeclaredSeries,
    time: &str,
    rows: &[usize],
) -> (Vec<f64>, Vec<f64>) {
    let column = data.variable(time).map(StataVariable::data);
    let number = |row: usize| match column.and_then(|c| c.get_num(row)) {
        Some(StataNum::Finite(value)) => Some(value),
        _ => None,
    };
    let untimed = |row: &usize| declared.keys[*row].is_none();
    let first = (rows.iter().filter_map(|&row| number(row))).reduce(f64::min);
    let times = rows.iter().map(|&row| number(row).or(first).unwrap_or(0.0));
    let panel = |row: usize| match untimed(&row) {
        true => -1.0 - row as f64,
        false => declared.panels[row] as f64,
    };
    (
        times.collect(),
        rows.iter().map(|&row| panel(row)).collect(),
    )
}

/// [`DeclaredSeries::check_missing_times`], where every row of the data can be a neighbour.
fn check_neighbours(
    data: &StataDataset,
    declared: &DeclaredSeries,
    rows: &[usize],
) -> Result<(), SessionError> {
    declared.check_missing_times(data, rows.iter().copied(), 0..data.n_obs())
}

/// The pairs `(i, j)` of rows of which `j` is `lag` before `i` in the same panel, by their
/// keys of [`DeclaredSeries`].
fn ranktest_lag_pairs(keys: &[Option<SeriesKey>], lag: SeriesKey) -> Vec<(usize, usize)> {
    let rows = || {
        (0..)
            .zip(keys)
            .filter_map(|(row, key)| key.map(|key| (row, key)))
    };
    let at: HashMap<SeriesKey, usize> = rows().map(|(row, key)| (key, row)).collect();
    rows()
        .filter_map(|(row, key)| at.get(&(key - lag)).map(|&before| (row, before)))
        .collect()
}

#[allow(clippy::too_many_lines)]
fn exec_ranktest_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // Stata's r-class `ranktest` clears `r()` before executing so failed calls do not leave stale `r()`.
    session.r_returns_mut().clear();

    let (main_raw, opts_raw) = split_options(rest);
    let _ = parse_options(opts_raw)?;
    let opts = crate::runtime::ado_loader::split_option_tokens(opts_raw);

    let mut partial_raw: Vec<String> = Vec::new();
    let mut partial_seen = false;
    let mut opt_noconstant = false;
    let mut opt_robust = false;
    let mut opt_norobust = false;
    let mut cluster_raw: Vec<String> = Vec::new();
    let mut opt_bw: Option<f64> = None;
    let mut opt_kernel: Option<Kernel> = None;
    let mut opt_tvar: Option<String> = None;
    let mut opt_ivar: Option<String> = None;
    let mut opt_dofminus: usize = 0;
    let mut opt_wald = false;
    let mut opt_full = false;
    let mut opt_null = false;
    let mut opt_allrank = false;
    let mut opt_rr: Option<i64> = None;
    let mut opt_small = false;
    let mut opt_center = false;
    let mut opt_psd = Psd::None;
    let mut opt_version = false;

    for opt in opts {
        let name = opt.name.as_str();
        if name == "version" && opt.arg.is_none() {
            opt_version = true;
        } else if name == "partial" {
            if partial_seen {
                return Err(SessionError::runtime(
                    198,
                    "multiple partial() options not allowed",
                ));
            }
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "partial() requires parentheses"))?
                .trim();
            partial_seen = true;
            if !arg.is_empty() {
                partial_raw.push(arg.to_string());
            }
        } else if "noconstant".starts_with(name) && name.len() >= 3 && opt.arg.is_none() {
            opt_noconstant = true;
        } else if "robust".starts_with(name) && name.len() >= 3 && opt.arg.is_none() {
            opt_robust = true;
        } else if "norobust".starts_with(name) && name.len() >= 5 && opt.arg.is_none() {
            opt_norobust = true;
        } else if name == "cluster" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "cluster() requires a varlist"))?;
            let toks: Vec<String> = arg.split_whitespace().map(str::to_string).collect();
            if !cluster_raw.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "multiple cluster() options not allowed",
                ));
            }
            if toks.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "cluster() requires at least 1 variable",
                ));
            }
            cluster_raw = toks;
        } else if name == "bw" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "bw() requires a positive number"))?;
            let v: f64 = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid bw({arg})")))?;
            if !v.is_finite() || v <= 0.0 {
                return Err(SessionError::runtime(
                    198,
                    format!("invalid bw({arg}); bandwidth must be positive"),
                ));
            }
            opt_bw = Some(v);
        } else if name == "kernel" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "kernel() requires a kernel name"))?;
            opt_kernel = Some(parse_ranktest_kernel(arg)?);
        } else if name == "tvar" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "tvar() requires a variable name"))?;
            if arg.split_whitespace().count() != 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            opt_tvar = Some(arg.to_string());
        } else if name == "ivar" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "ivar() requires a variable name"))?;
            if arg.split_whitespace().count() != 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            opt_ivar = Some(arg.to_string());
        } else if name == "dofminus" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    SessionError::runtime(198, "dofminus() requires a non-negative integer")
                })?;
            let v: i64 = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid dofminus({arg})")))?;
            if v < 0 {
                return Err(SessionError::runtime(
                    198,
                    "dofminus() must be a non-negative integer",
                ));
            }
            opt_dofminus = v as usize;
        } else if name == "wald" && opt.arg.is_none() {
            opt_wald = true;
        } else if "fullrank".starts_with(name) && name.len() >= 4 && opt.arg.is_none() {
            opt_full = true;
        } else if "nullrank".starts_with(name) && name.len() >= 4 && opt.arg.is_none() {
            opt_null = true;
        } else if "allrank".starts_with(name) && name.len() >= 3 && opt.arg.is_none() {
            opt_allrank = true;
        } else if name == "rr" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .ok_or_else(|| SessionError::runtime(198, "rr() requires an integer"))?;
            let v: i64 = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid rr({arg})")))?;
            opt_rr = Some(v);
        } else if name == "small" && opt.arg.is_none() {
            opt_small = true;
        } else if name == "center" && opt.arg.is_none() {
            opt_center = true;
        } else if name == "psd0" && opt.arg.is_none() {
            if opt_psd != Psd::None && opt_psd != Psd::Zero {
                return Err(SessionError::runtime(
                    198,
                    "options psd0 and psda may not be combined",
                ));
            }
            opt_psd = Psd::Zero;
        } else if name == "psda" && opt.arg.is_none() {
            if opt_psd != Psd::None && opt_psd != Psd::Abs {
                return Err(SessionError::runtime(
                    198,
                    "options psd0 and psda may not be combined",
                ));
            }
            opt_psd = Psd::Abs;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    if opt_robust && opt_norobust {
        return Err(SessionError::runtime(
            198,
            "options robust and norobust may not be combined",
        ));
    }

    // `ranktest, version` (with or without varlists)
    if opt_version {
        session
            .r_returns_mut()
            .set_macro("version", RANKTEST_VERSION);
        session.write_output_line(RANKTEST_VERSION);
        return Ok(());
    }

    // Mutually exclusive rank-selection options
    let rank_mode_count = usize::from(opt_full) + usize::from(opt_null) + usize::from(opt_allrank);
    if rank_mode_count > 1 {
        return Err(SessionError::runtime(
            198,
            "options full, null, and allrank may not be combined",
        ));
    }
    if opt_kernel.is_some() && opt_bw.is_none() {
        return Err(SessionError::runtime(102, "kernel() requires bw()"));
    }

    // Parse `[weight]` and `[if] [in]` in either order
    let (without_weight_1, weight_1) = extract_weight_clause(main_raw)?;
    let (before_if_in, if_expr, in_range) = extract_if_in(&without_weight_1)?;
    let (varlist_part, weight_2) = extract_weight_clause(&before_if_in)?;
    let weight_spec = match (weight_1, weight_2) {
        (Some(_), Some(_)) => {
            return Err(SessionError::runtime(
                198,
                "multiple weight specifications not allowed",
            ));
        }
        (Some(w), None) | (None, Some(w)) => Some(w),
        (None, None) => None,
    };

    if let Some(ref ws) = weight_spec {
        if ws.kind == WeightKind::Probability {
            opt_robust = true;
        } else if ws.kind == WeightKind::Importance
            && (opt_robust || !cluster_raw.is_empty() || opt_bw.is_some())
        {
            return Err(SessionError::runtime(
                101,
                "iweights not allowed with robust, cluster(), or bw()",
            ));
        }
    }

    let (v1_raw, v2_raw) = split_ranktest_varlists(&varlist_part)?;

    // Resolve cluster variable abbreviations & validate existence; Stata `ranktest`
    // accepts 3+ cluster variables syntactically and clusters on the first two.
    let mut all_cluster_vars: Vec<String> = Vec::with_capacity(cluster_raw.len());
    for tok in &cluster_raw {
        let resolved = resolve_var_abbrev(session.dataset(), tok);
        if session.dataset().variable_index(&resolved).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {tok} not found"),
            ));
        }
        all_cluster_vars.push(resolved);
    }
    let cluster_vars: Vec<String> = all_cluster_vars.iter().take(2).cloned().collect();

    // Validate optional `tvar()` / `ivar()` variable names
    let resolved_tvar_opt = if let Some(ref tok) = opt_tvar {
        let resolved = resolve_var_abbrev(session.dataset(), tok);
        if session.dataset().variable_index(&resolved).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {tok} not found"),
            ));
        }
        Some(resolved)
    } else {
        None
    };
    let resolved_ivar_opt = if let Some(ref tok) = opt_ivar {
        let resolved = resolve_var_abbrev(session.dataset(), tok);
        if session.dataset().variable_index(&resolved).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {tok} not found"),
            ));
        }
        Some(resolved)
    } else {
        None
    };

    // Validate time-series declaration for `bw()` and cluster+bw compatibility
    let mut declared = None;
    let ts_info: Option<(String, Option<String>, f64)> = if opt_bw.is_some() {
        let tvar = session
            .dataset()
            .ts_var()
            .map(str::to_string)
            .ok_or_else(|| {
                SessionError::runtime(5, "must tsset data and specify timevar for bw()")
            })?;
        let pvar = session.dataset().ts_panel().map(str::to_string);
        if let Some(ref req_t) = resolved_tvar_opt
            && *req_t != tvar
        {
            return Err(SessionError::runtime(
                5,
                "tvar() does not match tsset time variable",
            ));
        }
        // Black-box: whatever is wrong with the declaration is r(5) here.
        let wrong = |e: SessionError| SessionError::runtime(5, e.to_string());
        let series = kernel_series(session.dataset()).and_then(|series| match series.near {
            true => Err(SessionError::runtime(451, "times nearer than a period")),
            false => Ok(series),
        });
        declared = Some(series.map_err(wrong)?);
        if let Some(ref req_i) = resolved_ivar_opt
            && pvar.as_deref() != Some(req_i.as_str())
        {
            return Err(SessionError::runtime(
                5,
                "ivar() does not match xtset panel variable",
            ));
        }
        let delta = ts_delta(session.dataset());
        if cluster_vars.len() == 1 {
            if cluster_vars[0] != tvar {
                return Err(SessionError::runtime(
                    198,
                    "1-way cluster() with bw() requires clustering on the time variable",
                ));
            }
        } else if cluster_vars.len() == 2 {
            let Some(ref pv) = pvar else {
                return Err(SessionError::runtime(
                    198,
                    "2-way cluster() with bw() requires panel xtset data",
                ));
            };
            let matches_pt = (cluster_vars[0] == *pv && cluster_vars[1] == tvar)
                || (cluster_vars[0] == tvar && cluster_vars[1] == *pv);
            if !matches_pt {
                return Err(SessionError::runtime(
                    198,
                    "2-way cluster() with bw() requires clustering on panel and time variables",
                ));
            }
        }
        Some((tvar, pvar, delta))
    } else {
        None
    };

    // Pre-parse factor/TS lists and materialize TS columns
    let partial_expanded = expand_iv_opt_varlist(session.dataset(), &partial_raw, false, None)?;
    let partial_joined = partial_expanded.join(" ");
    let pre1 = fv_preparse_list(session.dataset(), &v1_raw)?;
    let pre2 = fv_preparse_list(session.dataset(), &v2_raw)?;
    let pre_p = fv_preparse_list(session.dataset(), &partial_joined)?;

    let mut ts_terms = Vec::new();
    ts_terms.extend(pre1.referenced_vars.iter().cloned());
    ts_terms.extend(pre2.referenced_vars.iter().cloned());
    ts_terms.extend(pre_p.referenced_vars.iter().cloned());
    materialize_ts_columns(session, &ts_terms)?;

    let mut required_numeric_vars = Vec::new();
    required_numeric_vars.extend(pre1.referenced_vars.iter().cloned());
    required_numeric_vars.extend(pre2.referenced_vars.iter().cloned());
    required_numeric_vars.extend(pre_p.referenced_vars.iter().cloned());
    let required_any_type_vars = all_cluster_vars.clone();

    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars,
            required_any_type_vars,
            weight: weight_spec.clone(),
        },
    )?;

    let n = sample.n_kept();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    // The keys and the times for the lags of `bw()`.
    let (mut keys, mut times, mut period) = (Vec::new(), Vec::new(), 0);
    if let (Some(declared), Some((tvar, ..))) = (&declared, &ts_info) {
        let rows = sample.kept_rows();
        keys = rows.iter().map(|&row| declared.keys[row]).collect();
        period = declared.period;
        times = kernel_factors(session.dataset(), declared, tvar, rows).0;
        if keys.iter().all(Option::is_none) {
            return Err(SessionError::not_implemented("bw() without any time"));
        }
        check_neighbours(session.dataset(), declared, rows)?;
    }

    // Expand factor variables on the estimation sample
    let exp1_cols = fv_expand_list(session.dataset(), sample.kept_rows(), &v1_raw)?;
    let exp2_cols = fv_expand_list(session.dataset(), sample.kept_rows(), &v2_raw)?;
    let expp_cols = fv_expand_list(session.dataset(), sample.kept_rows(), &partial_joined)?;

    let mat1 = materialize_expanded_cols(session.dataset(), &sample, &exp1_cols, false)?;
    let mat2 = materialize_expanded_cols(session.dataset(), &sample, &exp2_cols, false)?;
    let matp = materialize_expanded_cols(session.dataset(), &sample, &expp_cols, !opt_noconstant)?;

    // Build weights (`wv` for moments/projections, `rw` for HC outer products, `big_n` for N).
    let (wv, rw, big_n): (Vec<f64>, Vec<f64>, f64) = match &weight_spec {
        Some(ws) => {
            let raw = sample.weights().unwrap_or(&[]);
            match ws.kind {
                WeightKind::Frequency | WeightKind::Importance => {
                    let s: f64 = raw.iter().sum();
                    if s <= 0.0 {
                        return Err(SessionError::runtime(2000, "no observations"));
                    }
                    (raw.to_vec(), raw.to_vec(), s)
                }
                WeightKind::Analytic | WeightKind::Probability => {
                    let s: f64 = raw.iter().sum();
                    if s <= 0.0 {
                        return Err(SessionError::runtime(2000, "no observations"));
                    }
                    let scale = (n as f64) / s;
                    let wv: Vec<f64> = raw.iter().map(|&v| v * scale).collect();
                    let rw: Vec<f64> = wv.iter().map(|&v| v * v).collect();
                    (wv, rw, n as f64)
                }
            }
        }
        None => (vec![1.0; n], vec![1.0; n], n as f64),
    };

    // Extract active (non-omitted) raw columns & names from each expanded matrix
    let extract_active = |edm: &ExpandedDesignMatrix| -> (Vec<String>, Vec<f64>) {
        let mut names = Vec::new();
        let mut cols_idx = Vec::new();
        for (j, col) in edm.spec.columns.iter().enumerate() {
            if !col.is_omitted {
                names.push(col.stripe.1.clone());
                cols_idx.push(j);
            }
        }
        let m = cols_idx.len();
        let mut data = vec![0.0; n * m];
        for (cj, &src_j) in cols_idx.iter().enumerate() {
            let col_slice = &edm.full_columns[src_j];
            for i in 0..n {
                data[i * m + cj] = col_slice[i];
            }
        }
        (names, data)
    };

    let (names1_raw, data1_raw) = extract_active(&mat1);
    let (names2_raw, data2_raw) = extract_active(&mat2);
    let (namesp_raw, datap_raw) = extract_active(&matp);

    let m1_raw = names1_raw.len();
    let m2_raw = names2_raw.len();
    let mp_raw = namesp_raw.len();

    // Screen collinear columns in partial (+ constant)
    let kept_p = ranktest_screen_cols(&datap_raw, n, mp_raw, &wv);
    let k3 = kept_p.len();
    let mut xp = vec![0.0; n * k3];
    for i in 0..n {
        for (c, &src) in kept_p.iter().enumerate() {
            xp[i * k3 + c] = datap_raw[i * mp_raw + src];
        }
    }

    // Screen collinear columns inside varlist1 and varlist2 (BEFORE partialling to keep Stata order),
    // then partial out `xp` and drop any zeroed/collinear residualized columns.
    let kept1_pre = ranktest_screen_cols(&data1_raw, n, m1_raw, &wv);
    let kept2_pre = ranktest_screen_cols(&data2_raw, n, m2_raw, &wv);

    let build_and_partial = |raw_data: &[f64],
                             raw_m: usize,
                             raw_names: &[String],
                             pre_idx: &[usize]|
     -> (Vec<String>, Vec<f64>, Vec<String>) {
        let m = pre_idx.len();
        let mut out = vec![0.0; n * m];
        for i in 0..n {
            for (c, &src) in pre_idx.iter().enumerate() {
                out[i * m + c] = raw_data[i * raw_m + src];
            }
        }
        if k3 > 0 && m > 0 {
            // The columns of `xp` stand last and in reverse, for the products `(w * x_a) * x_b` with
            // `a <= b` and `(w * x_a) * y_c`.
            let place = |a: usize| m + k3 - 1 - a;
            let sums = PairSums::new(m + k3, &wv, WeightOrder::First, 0.0, |j| {
                match j < m {
                    true => out[j..].iter().step_by(m),
                    false => xp[m + k3 - 1 - j..].iter().step_by(k3),
                }
                .copied()
            });
            let xpxp: Vec<f64> = (0..k3 * k3)
                .map(|at| (at / k3, at % k3))
                .map(|(a, b)| sums.get(place(a.min(b)), place(a.max(b))))
                .collect();
            let xpy: Vec<f64> = (0..k3 * m)
                .map(|at| sums.get(place(at / m), at % m))
                .collect();
            let (xp_inv, _) = stata_invsym_scaled(&xpxp, k3);
            let coef = dense_mul(&xp_inv, k3, k3, &xpy, m);
            // Every fitted value adds its terms in the order of `xp`; a block of rows does so together.
            const ROWS: usize = 256;
            let mut x_cols = vec![0.0; k3 * ROWS];
            for (xs, outs) in xp.chunks(k3 * ROWS).zip(out.chunks_mut(m * ROWS)) {
                for (row, x) in xs.chunks_exact(k3).enumerate() {
                    for (a, &x) in x.iter().enumerate() {
                        x_cols[a * ROWS + row] = x;
                    }
                }
                for c in 0..m {
                    let mut fitted = [0.0; ROWS];
                    for (a, x) in x_cols.chunks_exact(ROWS).enumerate() {
                        let coef = coef[a * m + c];
                        fitted
                            .iter_mut()
                            .zip(x)
                            .for_each(|(sum, x)| *sum += x * coef);
                    }
                    let cells = outs[c..].iter_mut().step_by(m);
                    cells
                        .zip(&fitted)
                        .for_each(|(cell, fitted)| *cell -= fitted);
                }
            }
        }
        let kept_post = ranktest_screen_cols(&out, n, m, &wv);
        let km = kept_post.len();
        let mut kept_raw_mask = vec![false; raw_m];
        let mut final_names = Vec::with_capacity(km);
        let mut final_data = vec![0.0; n * km];
        for (c, &idx) in kept_post.iter().enumerate() {
            let raw_idx = pre_idx[idx];
            kept_raw_mask[raw_idx] = true;
            final_names.push(raw_names[raw_idx].clone());
            for i in 0..n {
                final_data[i * km + c] = out[i * m + idx];
            }
        }
        let dropped_names: Vec<String> = raw_names
            .iter()
            .enumerate()
            .filter(|&(i, _)| !kept_raw_mask[i])
            .map(|(_, nm)| nm.clone())
            .collect();
        (final_names, final_data, dropped_names)
    };

    let (names1, data1, dropped1) = build_and_partial(&data1_raw, m1_raw, &names1_raw, &kept1_pre);
    let (names2, data2, dropped2) = build_and_partial(&data2_raw, m2_raw, &names2_raw, &kept2_pre);

    let k1_orig = names1.len();
    let k2_orig = names2.len();
    if k1_orig == 0 || k2_orig == 0 {
        return Err(SessionError::runtime(
            498,
            "ranktest: insufficient non-collinear variables",
        ));
    }

    let mut collin_dropped = dropped1;
    collin_dropped.extend(dropped2);

    // Swap internally when `K1 > K2` so `l >= k` (`Y` has `k = min(K1,K2)`, `Z` has `l = max(K1,K2)`).
    let (y_names, py, z_names, pz, k, l) = if k1_orig <= k2_orig {
        (
            names1.clone(),
            data1,
            names2.clone(),
            data2,
            k1_orig,
            k2_orig,
        )
    } else {
        (
            names2.clone(),
            data2,
            names1.clone(),
            data1,
            k2_orig,
            k1_orig,
        )
    };
    let mdim = k * l;

    if let Some(rr) = opt_rr
        && rr > k as i64
    {
        return Err(SessionError::runtime(
            198,
            format!("invalid rr({rr}); must be <= min(K1, K2) = {k}"),
        ));
    }
    if n <= l + k3 {
        return Err(SessionError::runtime(
            3000,
            "ranktest: insufficient observations for number of variables",
        ));
    }

    // Moment matrices `Qyy` (`k x k`), `Qzz` (`l x l`), `Qzy` (`l x k`)
    let mut qyy = vec![0.0; k * k];
    let mut qzz = vec![0.0; l * l];
    let mut qzy = vec![0.0; l * k];
    for i in 0..n {
        let wi = wv[i];
        let yr = &py[i * k..(i + 1) * k];
        let zr = &pz[i * l..(i + 1) * l];
        for a in 0..k {
            let wa = wi * yr[a];
            for b in a..k {
                qyy[a * k + b] += wa * yr[b];
            }
        }
        for a in 0..l {
            let wa = wi * zr[a];
            for b in a..l {
                qzz[a * l + b] += wa * zr[b];
            }
            for c in 0..k {
                qzy[a * k + c] += wa * yr[c];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            qyy[a * k + b] = qyy[b * k + a];
        }
    }
    for a in 0..l {
        for b in 0..a {
            qzz[a * l + b] = qzz[b * l + a];
        }
    }
    for v in &mut qyy {
        *v /= big_n;
    }
    for v in &mut qzz {
        *v /= big_n;
    }
    for v in &mut qzy {
        *v /= big_n;
    }

    let (qzz_inv, qzz_rank) = stata_invsym_scaled(&qzz, l);
    if qzz_rank < l {
        return Err(SessionError::runtime(
            498,
            "ranktest: instrument covariance matrix is singular",
        ));
    }
    let pihat = dense_mul(&qzz_inv, l, l, &qzy, k);

    let Some(ly) = dense_chol(&qyy, k) else {
        return Err(SessionError::runtime(
            498,
            "ranktest: Qyy is not positive definite",
        ));
    };
    let Some(lz) = dense_chol(&qzz, l) else {
        return Err(SessionError::runtime(
            498,
            "ranktest: Qzz is not positive definite",
        ));
    };
    let lyi = dense_tri_lower_inv(&ly, k);
    let lzi = dense_tri_lower_inv(&lz, l);
    let lz_t = dense_transpose(&lz, l, l);
    let lyi_t = dense_transpose(&lyi, k, k);
    let that = dense_mul(&dense_mul(&lz_t, l, l, &pihat, k), l, k, &lyi_t, k);

    // SVD of `that` (`l x k`)
    let fa = faer::Mat::<f64>::from_fn(l, k, |i, j| that[i * k + j]);
    let svd = rustata_mata::dense::svd(fa.as_ref())
        .map_err(|_| SessionError::runtime(498, "ranktest: SVD failed"))?;
    let (fu, fs, fv) = (svd.U(), svd.S().column_vector(), svd.V());
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| fs[b].total_cmp(&fs[a]));

    let mut ccorr = Vec::with_capacity(k);
    let mut eval = Vec::with_capacity(k);
    for &idx in &order {
        let s = fs[idx].clamp(0.0, 1.0);
        ccorr.push(s);
        eval.push((s * s).clamp(0.0, 1.0));
    }

    let mut u_mat = vec![0.0f64; l * l];
    for i in 0..l {
        for j in 0..l {
            let src = if j < k { order[j] } else { j };
            u_mat[i * l + j] = fu[(i, src)];
        }
    }
    let mut v_mat_svd = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            v_mat_svd[i * k + j] = fv[(i, order[j])];
        }
    }

    // Residuals `Vhat = Y - Z * Pihat` (for Wald) vs `Y` (for LM)
    let err_mat: Vec<f64> = if opt_wald {
        let mut vh = py.clone();
        for i in 0..n {
            let zr = &pz[i * l..(i + 1) * l];
            for c in 0..k {
                let mut pred = 0.0;
                for j in 0..l {
                    pred += zr[j] * pihat[j * k + c];
                }
                vh[i * k + c] -= pred;
            }
        }
        vh
    } else {
        py.clone()
    };

    // Build raw score matrix `g_raw` (`n x mdim`, `g_raw[i, c*l + j] = err[i, c] * pz[i, j]`)
    // and Stata-matching centering vector `g_bar` for `center`.
    let is_iid = !opt_robust && cluster_vars.is_empty() && opt_bw.is_none();
    let is_ac_only = !opt_robust && cluster_vars.is_empty() && opt_bw.is_some();
    let is_aw_or_pw = matches!(
        weight_spec.as_ref().map(|w| w.kind),
        Some(WeightKind::Analytic | WeightKind::Probability)
    );

    let build_raw_scores_and_bar = || -> (Vec<f64>, Vec<f64>) {
        let mut g_raw = vec![0.0; n * mdim];
        for i in 0..n {
            let er = &err_mat[i * k..(i + 1) * k];
            let zr = &pz[i * l..(i + 1) * l];
            for c in 0..k {
                for j in 0..l {
                    g_raw[i * mdim + c * l + j] = er[c] * zr[j];
                }
            }
        }
        let mut g_bar = vec![0.0; mdim];
        if opt_center {
            for i in 0..n {
                let w_bar = if is_aw_or_pw { wv[i] * wv[i] } else { wv[i] };
                let gr = &g_raw[i * mdim..(i + 1) * mdim];
                for a in 0..mdim {
                    g_bar[a] += w_bar * gr[a];
                }
            }
            for m in &mut g_bar {
                *m /= big_n;
            }
        }
        (g_raw, g_bar)
    };

    // Compute `r(S)` (`mdim x mdim`) and cluster counts
    let mut n_clust_out: Option<usize> = None;
    let mut n_clust1_out: Option<usize> = None;
    let mut n_clust2_out: Option<usize> = None;

    let mut s_mat = if is_iid {
        let mut qee = vec![0.0; k * k];
        for i in 0..n {
            let wi = wv[i];
            let er = &err_mat[i * k..(i + 1) * k];
            for a in 0..k {
                let wa = wi * er[a];
                for b in a..k {
                    qee[a * k + b] += wa * er[b];
                }
            }
        }
        for a in 0..k {
            for b in 0..a {
                qee[a * k + b] = qee[b * k + a];
            }
        }
        for v in &mut qee {
            *v /= big_n;
        }
        dense_kron(&qee, k, k, &qzz, l, l)
    } else if is_ac_only {
        let &(_, _, delta) = ts_info.as_ref().expect("ts_info checked");
        let bw = opt_bw.expect("bw checked");
        let kern = opt_kernel.unwrap_or(Kernel::Bartlett);
        let t_vals = &times;
        let span = if kern.is_spectral() {
            let tmin = t_vals.iter().fold(f64::INFINITY, |m, &v| m.min(v));
            let tmax = t_vals.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
            fixreg_core::hac::ivreg2_spectral_span(tmin, tmax, delta)
        } else {
            0
        };
        let weights = fixreg_core::hac::ivreg2_lag_weights(kern, bw, span);

        // Lag 0: Qee (x) Qzz
        let mut qee = vec![0.0; k * k];
        for i in 0..n {
            let wi = wv[i];
            let er = &err_mat[i * k..(i + 1) * k];
            for a in 0..k {
                let wa = wi * er[a];
                for b in a..k {
                    qee[a * k + b] += wa * er[b];
                }
            }
        }
        for a in 0..k {
            for b in 0..a {
                qee[a * k + b] = qee[b * k + a];
            }
        }
        for v in &mut qee {
            *v /= big_n;
        }
        let mut s = dense_kron(&qee, k, k, &qzz, l, l);

        for (lag0, &kw) in weights.iter().enumerate() {
            if kw == 0.0 {
                continue;
            }
            let pairs = ranktest_lag_pairs(&keys, period * (lag0 + 1) as SeriesKey);
            let mut ge = vec![0.0; k * k];
            let mut gz = vec![0.0; l * l];
            for &(i, j) in &pairs {
                let wij = wv[i] * wv[j];
                let ei = &err_mat[i * k..(i + 1) * k];
                let ej = &err_mat[j * k..(j + 1) * k];
                for a in 0..k {
                    for b in 0..k {
                        ge[a * k + b] += wij * ei[a] * ej[b];
                    }
                }
                let zi = &pz[i * l..(i + 1) * l];
                let zj = &pz[j * l..(j + 1) * l];
                for a in 0..l {
                    for b in 0..l {
                        gz[a * l + b] += wij * zi[a] * zj[b];
                    }
                }
            }
            for v in &mut ge {
                *v /= big_n;
            }
            for v in &mut gz {
                *v /= big_n;
            }
            for c1 in 0..k {
                for c2 in 0..k {
                    for l1 in 0..l {
                        for l2 in 0..l {
                            s[(c1 * l + l1) * mdim + (c2 * l + l2)] += kw
                                * (ge[c1 * k + c2] * gz[l1 * l + l2]
                                    + ge[c2 * k + c1] * gz[l2 * l + l1]);
                        }
                    }
                }
            }
        }
        s
    } else if cluster_vars.is_empty() {
        // Robust HC or HAC (`robust`, optionally with `bw()`)
        let (mut g, g_bar) = build_raw_scores_and_bar();
        if opt_center {
            for i in 0..n {
                let gr = &mut g[i * mdim..(i + 1) * mdim];
                for a in 0..mdim {
                    gr[a] -= g_bar[a];
                }
            }
        }
        let mut s = vec![0.0; mdim * mdim];
        for i in 0..n {
            let rwi = rw[i];
            let gr = &g[i * mdim..(i + 1) * mdim];
            for a in 0..mdim {
                let ra = rwi * gr[a];
                for b in a..mdim {
                    s[a * mdim + b] += ra * gr[b];
                }
            }
        }
        for a in 0..mdim {
            for b in 0..a {
                s[a * mdim + b] = s[b * mdim + a];
            }
        }
        if let Some(bw) = opt_bw {
            let &(_, _, delta) = ts_info.as_ref().expect("ts_info checked");
            let kern = opt_kernel.unwrap_or(Kernel::Bartlett);
            let t_vals = &times;
            let span = if kern.is_spectral() {
                let tmin = t_vals.iter().fold(f64::INFINITY, |m, &v| m.min(v));
                let tmax = t_vals.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
                fixreg_core::hac::ivreg2_spectral_span(tmin, tmax, delta)
            } else {
                0
            };
            let weights = fixreg_core::hac::ivreg2_lag_weights(kern, bw, span);
            for (lag0, &kw) in weights.iter().enumerate() {
                if kw == 0.0 {
                    continue;
                }
                let pairs = ranktest_lag_pairs(&keys, period * (lag0 + 1) as SeriesKey);
                for &(i, j) in &pairs {
                    let wi = wv[i] * wv[j];
                    let gi = &g[i * mdim..(i + 1) * mdim];
                    let gj = &g[j * mdim..(j + 1) * mdim];
                    for a in 0..mdim {
                        for b in 0..mdim {
                            let term = kw * wi * gi[a] * gj[b];
                            s[a * mdim + b] += term;
                            s[b * mdim + a] += term;
                        }
                    }
                }
            }
        }
        for v in &mut s {
            *v /= big_n;
        }
        s
    } else if let Some(bw) = opt_bw {
        // Cluster + bw(): Driscoll-Kraay (`cluster(tvar) bw()`) or Thompson (`cluster(pvar tvar) bw()`)
        let (g_raw, g_bar) = build_raw_scores_and_bar();
        let (ref tvar, ref pvar, delta) = ts_info.as_ref().expect("ts_info checked").clone();
        let kern = opt_kernel.unwrap_or(Kernel::Bartlett);
        let t_vals = extract_numeric_vec(session.dataset(), tvar, sample.kept_rows())?;

        // Build time-aggregated scores `G_t = (sum_{i at t} w_i g_i) - g_bar` (when `center`).
        let mut by_tick: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        for i in 0..n {
            let tick = (t_vals[i] / delta).round() as i64;
            let entry = by_tick.entry(tick).or_insert_with(|| vec![0.0; mdim]);
            let wi = wv[i];
            let gr = &g_raw[i * mdim..(i + 1) * mdim];
            for a in 0..mdim {
                entry[a] += wi * gr[a];
            }
        }
        if opt_center {
            for gt in by_tick.values_mut() {
                for a in 0..mdim {
                    gt[a] -= g_bar[a];
                }
            }
        }
        let n_t_clust = by_tick.len();

        let span = if kern.is_spectral() {
            let tmin = t_vals.iter().fold(f64::INFINITY, |m, &v| m.min(v));
            let tmax = t_vals.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
            fixreg_core::hac::ivreg2_spectral_span(tmin, tmax, delta)
        } else {
            0
        };
        let weights = fixreg_core::hac::ivreg2_lag_weights(kern, bw, span);

        let mut s_dk = vec![0.0; mdim * mdim];
        for gt in by_tick.values() {
            for a in 0..mdim {
                let ga = gt[a];
                for b in a..mdim {
                    s_dk[a * mdim + b] += ga * gt[b];
                }
            }
        }
        for a in 0..mdim {
            for b in 0..a {
                s_dk[a * mdim + b] = s_dk[b * mdim + a];
            }
        }
        for (lag0, &kw) in weights.iter().enumerate() {
            if kw == 0.0 {
                continue;
            }
            let lag = (lag0 + 1) as i64;
            for (&tick, gt) in &by_tick {
                if let Some(gp) = by_tick.get(&(tick - lag)) {
                    for a in 0..mdim {
                        for b in 0..mdim {
                            let term = kw * gt[a] * gp[b];
                            s_dk[a * mdim + b] += term;
                            s_dk[b * mdim + a] += term;
                        }
                    }
                }
            }
        }

        if cluster_vars.len() == 1 {
            n_clust_out = Some(n_t_clust);
            for v in &mut s_dk {
                *v /= big_n;
            }
            s_dk
        } else {
            // 2-way Thompson: `S_cl(pvar) + S_DK(tvar, bw) - S_HAC(pvar, tvar, bw)`
            let pv = pvar.as_ref().expect("panel var checked");
            let pf = extract_factor_values(session.dataset(), pv, sample.kept_rows())?;
            let p_keys: Vec<Vec<u8>> = (0..n).map(|i| civ_factor_key(&pf, i)).collect();
            let mut by_p: HashMap<&[u8], Vec<f64>> = HashMap::new();
            for i in 0..n {
                let entry = by_p
                    .entry(p_keys[i].as_slice())
                    .or_insert_with(|| vec![0.0; mdim]);
                let wi = wv[i];
                let gr = &g_raw[i * mdim..(i + 1) * mdim];
                for a in 0..mdim {
                    entry[a] += wi * gr[a] - g_bar[a];
                }
            }
            let n_p_clust = by_p.len();
            // Stata `ranktest` always reports panel cluster count as `N_clust1` and time as `N_clust2`.
            n_clust1_out = Some(n_p_clust);
            n_clust2_out = Some(n_t_clust);
            n_clust_out = Some(n_p_clust.min(n_t_clust));

            let mut s_tot = s_dk;
            // + S_cl(pvar)
            for gp in in_key_order(by_p) {
                for a in 0..mdim {
                    let ga = gp[a];
                    for b in 0..mdim {
                        s_tot[a * mdim + b] += ga * gp[b];
                    }
                }
            }
            // - S_HAC(pvar, tvar, bw) using centered obs score `g_rob = g_raw - g_bar`
            let mut g_rob = g_raw;
            if opt_center {
                for i in 0..n {
                    let gr = &mut g_rob[i * mdim..(i + 1) * mdim];
                    for a in 0..mdim {
                        gr[a] -= g_bar[a];
                    }
                }
            }
            for i in 0..n {
                let rwi = rw[i];
                let gr = &g_rob[i * mdim..(i + 1) * mdim];
                for a in 0..mdim {
                    let ra = rwi * gr[a];
                    for b in 0..mdim {
                        s_tot[a * mdim + b] -= ra * gr[b];
                    }
                }
            }
            for (lag0, &kw) in weights.iter().enumerate() {
                if kw == 0.0 {
                    continue;
                }
                let pairs = ranktest_lag_pairs(&keys, period * (lag0 + 1) as SeriesKey);
                for &(i, j) in &pairs {
                    let wi = wv[i] * wv[j];
                    let gi = &g_rob[i * mdim..(i + 1) * mdim];
                    let gj = &g_rob[j * mdim..(j + 1) * mdim];
                    for a in 0..mdim {
                        for b in 0..mdim {
                            let term = kw * wi * gi[a] * gj[b];
                            s_tot[a * mdim + b] -= term;
                            s_tot[b * mdim + a] -= term;
                        }
                    }
                }
            }
            for v in &mut s_tot {
                *v /= big_n;
            }
            s_tot
        }
    } else {
        // 1-way or 2-way clustering (without `bw()`)
        let (g_raw, g_bar) = build_raw_scores_and_bar();
        let d_cnt = cluster_vars.len();
        let mut dim_keys: Vec<Vec<Vec<u8>>> = Vec::with_capacity(d_cnt);
        let mut dim_counts: Vec<usize> = Vec::with_capacity(d_cnt);
        for cvar in &cluster_vars {
            let fv = extract_factor_values(session.dataset(), cvar, sample.kept_rows())?;
            let keys: Vec<Vec<u8>> = (0..n).map(|i| civ_factor_key(&fv, i)).collect();
            let uniq: HashSet<&[u8]> = keys.iter().map(Vec::as_slice).collect();
            dim_counts.push(uniq.len());
            dim_keys.push(keys);
        }
        if d_cnt == 1 {
            n_clust_out = Some(dim_counts[0]);
        } else {
            n_clust1_out = Some(dim_counts[0]);
            n_clust2_out = Some(dim_counts[1]);
            n_clust_out = Some(dim_counts[0].min(dim_counts[1]));
        }

        let mut s = vec![0.0; mdim * mdim];
        for mask in 1usize..(1usize << d_cnt) {
            let sign = if mask.count_ones() % 2 == 1 {
                1.0
            } else {
                -1.0
            };
            let mut sums: HashMap<Vec<&[u8]>, Vec<f64>> = HashMap::new();
            for i in 0..n {
                let dims = dim_keys.iter().enumerate();
                let key = dims
                    .filter(|(b, _)| (mask & (1 << b)) != 0)
                    .map(|(_, keys)| keys[i].as_slice())
                    .collect();
                let entry = sums.entry(key).or_insert_with(|| vec![0.0; mdim]);
                let wi = wv[i];
                let gr = &g_raw[i * mdim..(i + 1) * mdim];
                if mask == 1 {
                    for a in 0..mdim {
                        entry[a] += wi * gr[a] - g_bar[a];
                    }
                } else {
                    for a in 0..mdim {
                        entry[a] += wi * gr[a];
                    }
                }
            }
            if opt_center && mask != 1 {
                for sc in sums.values_mut() {
                    for a in 0..mdim {
                        sc[a] -= g_bar[a];
                    }
                }
            }
            for sc in in_key_order(sums) {
                for a in 0..mdim {
                    let sa = sign * sc[a];
                    for b in a..mdim {
                        s[a * mdim + b] += sa * sc[b];
                    }
                }
            }
        }
        for a in 0..mdim {
            for b in 0..a {
                s[a * mdim + b] = s[b * mdim + a];
            }
        }
        for v in &mut s {
            *v /= big_n;
        }
        s
    };

    for a in 0..mdim {
        for b in 0..a {
            let avg = 0.5 * (s_mat[a * mdim + b] + s_mat[b * mdim + a]);
            s_mat[a * mdim + b] = avg;
            s_mat[b * mdim + a] = avg;
        }
    }

    // Unit-SD column scaling (`D = diag(dy) (x) diag(dz)`), matching Stata `ranktest`'s internal
    // normalization for `psd0`/`psda` eigen-repair and `q == 0` `invsym` pivoting.
    let col_inv_sd = |mat: &[f64], cols: usize, j: usize| -> f64 {
        let mean = (0..n).map(|i| mat[i * cols + j]).sum::<f64>() / (n as f64);
        let var = (0..n)
            .map(|i| {
                let diff = mat[i * cols + j] - mean;
                diff * diff
            })
            .sum::<f64>()
            / (n as f64);
        if var > 0.0 && var.is_finite() {
            1.0 / var.sqrt()
        } else {
            let ms = (0..n)
                .map(|i| mat[i * cols + j] * mat[i * cols + j])
                .sum::<f64>()
                / (n as f64);
            if ms > 0.0 && ms.is_finite() {
                1.0 / ms.sqrt()
            } else {
                1.0
            }
        }
    };
    let dy: Vec<f64> = (0..k).map(|c| col_inv_sd(&py, k, c)).collect();
    let dz: Vec<f64> = (0..l).map(|j| col_inv_sd(&pz, l, j)).collect();
    let mut d_vec = Vec::with_capacity(mdim);
    for &dyc in &dy {
        for &dzj in &dz {
            d_vec.push(dyc * dzj);
        }
    }
    let mut s_norm = vec![0.0; mdim * mdim];
    for a in 0..mdim {
        for b in 0..mdim {
            s_norm[a * mdim + b] = s_mat[a * mdim + b] * d_vec[a] * d_vec[b];
        }
    }
    if opt_psd != Psd::None {
        repair_psd_matrix(&mut s_norm, mdim, opt_psd);
        for a in 0..mdim {
            for b in 0..mdim {
                s_mat[a * mdim + b] = s_norm[a * mdim + b] / (d_vec[a] * d_vec[b]);
            }
        }
    }

    // `r(V) = (L_Y^{-1} (x) L_Z^{-1}) * S * (L_Y^{-1} (x) L_Z^{-1})'`
    let kron = dense_kron(&lyi, k, k, &lzi, l, l);
    let kron_t = dense_transpose(&kron, mdim, mdim);
    let mut v_kp = dense_mul(
        &dense_mul(&kron, mdim, mdim, &s_mat, mdim),
        mdim,
        mdim,
        &kron_t,
        mdim,
    );
    for a in 0..mdim {
        for b in 0..a {
            let avg = 0.5 * (v_kp[a * mdim + b] + v_kp[b * mdim + a]);
            v_kp[a * mdim + b] = avg;
            v_kp[b * mdim + a] = avg;
        }
    }

    // Determine which ranks `q in 0..k` to test (`rr()` wins over `null`/`full`/`allrank`).
    // Skip exact-1 canonical correlations (`eval[q] >= 1 - 1e-12`); error `r(3000)` if none remain.
    let mut ranks_to_test: Vec<usize> = if let Some(rr) = opt_rr {
        if rr <= 0 {
            (0..k).collect()
        } else {
            let r_u = rr as usize;
            let q = k.saturating_sub(r_u);
            vec![q]
        }
    } else if opt_null {
        vec![0]
    } else if opt_full {
        vec![k - 1]
    } else {
        let _ = opt_allrank;
        (0..k).collect()
    };
    ranks_to_test.retain(|&q| eval[q] < 1.0 - 1e-12);
    if ranks_to_test.is_empty() {
        return Err(SessionError::runtime(
            3000,
            "ranktest: all canonical correlations are unity",
        ));
    }

    let dof_sub = (opt_dofminus as f64)
        + if opt_small {
            if opt_wald { (l + k3) as f64 } else { k3 as f64 }
        } else {
            0.0
        };
    let small_mult = ((big_n - dof_sub) / big_n).max(0.0);

    let mut that_vec = Vec::with_capacity(mdim);
    for c in 0..k {
        for r_idx in 0..l {
            that_vec.push(that[r_idx * k + c]);
        }
    }

    // Evaluate `(rk, df, p, q, eval[q], ccorr[q])` for each rank `q`
    let mut rk_rows: Vec<[f64; 6]> = Vec::with_capacity(ranks_to_test.len());
    for &q in &ranks_to_test {
        let (stat, df_u) = if is_iid {
            let df_u = (k - q) * (l - q);
            let raw = if opt_wald {
                let mut sum = 0.0;
                for &ev in &eval[q..k] {
                    if ev >= 1.0 - 1e-15 {
                        sum = f64::INFINITY;
                        break;
                    }
                    sum += ev / (1.0 - ev);
                }
                big_n * sum
            } else {
                big_n * eval[q..k].iter().sum::<f64>()
            };
            (raw * small_mult, df_u)
        } else if q == 0 {
            let mut qzy_norm_vec = Vec::with_capacity(mdim);
            for c in 0..k {
                for r_idx in 0..l {
                    qzy_norm_vec.push(qzy[r_idx * k + c] * dy[c] * dz[r_idx]);
                }
            }
            let (sinv, df_rank) = stata_invsym(&s_norm, mdim);
            let mut quad = 0.0;
            for a in 0..mdim {
                for b in 0..mdim {
                    quad += qzy_norm_vec[a] * sinv[a * mdim + b] * qzy_norm_vec[b];
                }
            }
            (big_n * quad * small_mult, df_rank)
        } else {
            let rk = k - q;
            let rl = l - q;
            let vdim = rk * rl;
            let mut u22 = vec![0.0f64; rl * rl];
            for i in 0..rl {
                for j in 0..rl {
                    u22[i * rl + j] = u_mat[(q + i) * l + (q + j)];
                }
            }
            let mut v22 = vec![0.0f64; rk * rk];
            for i in 0..rk {
                for j in 0..rk {
                    v22[i * rk + j] = v_mat_svd[(q + i) * k + (q + j)];
                }
            }
            let mut ucol = vec![0.0f64; l * rl];
            for i in 0..l {
                for j in 0..rl {
                    ucol[i * rl + j] = u_mat[i * l + (q + j)];
                }
            }
            let mut vcol = vec![0.0f64; k * rk];
            for i in 0..k {
                for j in 0..rk {
                    vcol[i * rk + j] = v_mat_svd[i * k + (q + j)];
                }
            }
            let u22_t = dense_transpose(&u22, rl, rl);
            let v22_t = dense_transpose(&v22, rk, rk);
            let u22h = dense_sqrtm_psd(&dense_mul(&u22, rl, rl, &u22_t, rl), rl);
            let v22h = dense_sqrtm_psd(&dense_mul(&v22, rk, rk, &v22_t, rk), rk);
            let aq = if let Some(u22_inv) = dense_inv_general(&u22, rl) {
                dense_mul(&dense_mul(&ucol, l, rl, &u22_inv, rl), l, rl, &u22h, rl)
            } else {
                ucol
            };
            let vcol_t = dense_transpose(&vcol, k, rk);
            let bq = if let Some(v22t_inv) = dense_inv_general(&v22_t, rk) {
                dense_mul(&dense_mul(&v22h, rk, rk, &v22t_inv, rk), rk, rk, &vcol_t, k)
            } else {
                vcol_t
            };
            let aq_t = dense_transpose(&aq, l, rl);
            let t_mat = dense_kron(&bq, rk, k, &aq_t, rl, l);
            let t_mat_t = dense_transpose(&t_mat, vdim, mdim);
            let lab = dense_mul(&t_mat, vdim, mdim, &that_vec, 1);
            let mut vlab = dense_mul(
                &dense_mul(&t_mat, vdim, mdim, &v_kp, mdim),
                vdim,
                mdim,
                &t_mat_t,
                vdim,
            );
            for a in 0..vdim {
                for b in 0..a {
                    let avg = 0.5 * (vlab[a * vdim + b] + vlab[b * vdim + a]);
                    vlab[a * vdim + b] = avg;
                    vlab[b * vdim + a] = avg;
                }
            }
            let (vinv, df_rank) = stata_invsym(&vlab, vdim);
            let mut quad = 0.0;
            for a in 0..vdim {
                for b in 0..vdim {
                    quad += lab[a] * vinv[a * vdim + b] * lab[b];
                }
            }
            (big_n * quad * small_mult, df_rank)
        };

        let pval = if df_u > 0 && stat.is_finite() {
            ChiSquared::new(df_u as f64).map_or(f64::NAN, |d| d.sf(stat.max(0.0)))
        } else if df_u > 0 && stat.is_infinite() {
            0.0
        } else {
            f64::NAN
        };
        rk_rows.push([stat, df_u as f64, pval, q as f64, eval[q], ccorr[q]]);
    }

    let last = *rk_rows.last().expect("at least one rank row");

    // Populate `r()` (preserving `e()`!)
    let mut rs = ReturnStore::default();
    rs.set_scalar("N", StataScalar::from_f64(big_n));
    if let Some(nc2) = n_clust2_out {
        rs.set_scalar("N_clust2", StataScalar::from_f64(nc2 as f64));
    }
    if let Some(nc1) = n_clust1_out {
        rs.set_scalar("N_clust1", StataScalar::from_f64(nc1 as f64));
    }
    if let Some(nc) = n_clust_out {
        rs.set_scalar("N_clust", StataScalar::from_f64(nc as f64));
    }
    rs.set_scalar("K2", StataScalar::from_f64(k2_orig as f64));
    rs.set_scalar("K1", StataScalar::from_f64(k1_orig as f64));
    rs.set_scalar("K3", StataScalar::from_f64(k3 as f64));
    rs.set_scalar("rank", StataScalar::from_f64(last[3]));
    rs.set_scalar("p", StataScalar::from_f64(last[2]));
    rs.set_scalar("chi2", StataScalar::from_f64(last[0]));
    rs.set_scalar("df", StataScalar::from_f64(last[1]));
    rs.set_scalar(
        "cons",
        StataScalar::from_f64(if opt_noconstant { 0.0 } else { 1.0 }),
    );
    if let Some(rr) = opt_rr {
        rs.set_scalar("rr", StataScalar::from_f64(rr as f64));
    }

    let testtype = if opt_wald { "Wald" } else { "LM" };
    let testdesc = if is_iid {
        if opt_wald {
            "Cragg-Donald Wald"
        } else {
            "Anderson canonical correlations LM"
        }
    } else if opt_wald {
        "Kleibergen-Paap robust LIML-based (Wald version)"
    } else {
        "Kleibergen-Paap robust LIML-based (LM version)"
    };
    let vcedesc1 = if is_iid {
        "Test consistent for homoskedasticity only".to_string()
    } else if !cluster_vars.is_empty() {
        format!(
            "Test statistic robust to heteroskedasticity and clustering on {}",
            cluster_vars.join(" ")
        )
    } else if opt_robust && opt_bw.is_some() {
        "Test statistic robust to heteroskedasticity and autocorrelation".to_string()
    } else if opt_robust {
        "Test statistic robust to heteroskedasticity".to_string()
    } else {
        "Test statistic robust to autocorrelation".to_string()
    };

    rs.set_macro("version", RANKTEST_VERSION);
    rs.set_macro("cmd", "ranktest");
    rs.set_macro("ranktestcmd", "ranktest");
    rs.set_macro("testtype", testtype);
    rs.set_macro("testdesc", testdesc);
    rs.set_macro("vcedesc1", &vcedesc1);
    if let Some(bw) = opt_bw {
        let kern = opt_kernel.unwrap_or(Kernel::Bartlett);
        let bw_str = if bw.fract() == 0.0 {
            format!("{}", bw as i64)
        } else {
            format!("{bw}")
        };
        let kern_desc = format!(
            "Kernel: {}   Bandwidth: {bw_str}",
            ranktest_kernel_label(kern)
        );
        if !cluster_vars.is_empty() {
            rs.set_macro(
                "vcedesc2",
                "and kernel-robust to common correlated disturbances",
            );
            rs.set_macro("vcedesc3", &kern_desc);
        } else {
            rs.set_macro("vcedesc2", &kern_desc);
        }
    }
    if opt_small {
        rs.set_macro("small", "small");
    }
    rs.set_macro("varlist1", names1_raw.join(" "));
    rs.set_macro("varlist2", names2_raw.join(" "));
    if !collin_dropped.is_empty() {
        rs.set_macro("collin", collin_dropped.join(" "));
    }
    if !partial_raw.is_empty() {
        let p_names: Vec<String> = namesp_raw
            .iter()
            .filter(|nm| nm.as_str() != "_cons")
            .cloned()
            .collect();
        if !p_names.is_empty() {
            rs.set_macro("partial", p_names.join(" "));
        }
    }

    let mut sv_stripes = Vec::with_capacity(mdim);
    for yn in &y_names {
        for zn in &z_names {
            sv_stripes.push((yn.clone(), zn.clone()));
        }
    }
    rs.set_matrix(
        "S",
        StataMatrix {
            rows: mdim,
            cols: mdim,
            row_stripes: sv_stripes.clone(),
            col_stripes: sv_stripes.clone(),
            values: s_mat.iter().map(|&v| f64_cell(v)).collect(),
            notes: Default::default(),
        },
    );
    rs.set_matrix(
        "V",
        StataMatrix {
            rows: mdim,
            cols: mdim,
            row_stripes: sv_stripes.clone(),
            col_stripes: sv_stripes,
            values: v_kp.iter().map(|&v| f64_cell(v)).collect(),
            notes: Default::default(),
        },
    );

    let vec_cols: Vec<(String, String)> =
        (1..=k).map(|j| (String::new(), format!("c{j}"))).collect();
    rs.set_matrix(
        "eval",
        StataMatrix {
            rows: 1,
            cols: k,
            row_stripes: vec![(String::new(), "r1".to_string())],
            col_stripes: vec_cols.clone(),
            values: eval.iter().map(|&v| f64_cell(v)).collect(),
            notes: Default::default(),
        },
    );
    rs.set_matrix(
        "ccorr",
        StataMatrix {
            rows: 1,
            cols: k,
            row_stripes: vec![(String::new(), "r1".to_string())],
            col_stripes: vec_cols,
            values: ccorr.iter().map(|&v| f64_cell(v)).collect(),
            notes: Default::default(),
        },
    );

    let nrow = rk_rows.len();
    let rk_row_stripes: Vec<(String, String)> = (1..=nrow)
        .map(|i| (String::new(), format!("r{i}")))
        .collect();
    let rk_col_stripes: Vec<(String, String)> = ["rk", "df", "p", "rank", "eval", "ccorr"]
        .iter()
        .map(|&c| (String::new(), c.to_string()))
        .collect();
    let mut rk_vals = Vec::with_capacity(nrow * 6);
    for row in &rk_rows {
        for &v in row {
            rk_vals.push(f64_cell(v));
        }
    }
    rs.set_matrix(
        "rkmatrix",
        StataMatrix {
            rows: nrow,
            cols: 6,
            row_stripes: rk_row_stripes,
            col_stripes: rk_col_stripes,
            values: rk_vals,
            notes: Default::default(),
        },
    );

    *session.r_returns_mut() = rs;

    // Emit concise human-readable ranktest summary
    session.write_output_line(&format!("\n{testdesc} test of rank of matrix"));
    session.write_output_line(&format!("  {vcedesc1}"));
    for row in &rk_rows {
        session.write_output_line(&format!(
            "  Test of rank={:<2}  rk={:10.4}  Chi-sq({:<3}) p-val={:7.4}",
            row[3] as usize, row[0], row[1] as usize, row[2]
        ));
    }

    Ok(())
}

#[cfg(test)]
mod ranktest_screen_tests {
    use super::{are_far_from_collinear, gs_residual_vec, ranktest_screen_cols, weighted_norm};

    /// Columns that the ones before them nearly explain, down to rounding, with weights far apart:
    /// where the short way answers, every residual is far above the limit of the long one.
    #[test]
    fn columns_far_from_collinear_have_large_residuals() {
        let (n, m) = (60, 5);
        let (mut short, mut long) = (0, 0);
        for power in 0..16 {
            for (case, least) in [1.0, 1e-3, 1e-8, 1e-12, 0.0].into_iter().enumerate() {
                let distance = 10f64.powi(-power);
                let cell = |i: usize, j: usize| ((i * (7 * j + 3) + case) as f64).sin();
                let mut mat = Vec::new();
                for i in 0..n {
                    let x = [cell(i, 0), 1e6 * cell(i, 1), 1e-7 * cell(i, 2)];
                    let near = x[0] + 1e-6 * x[1] + distance * cell(i, 3);
                    mat.extend([x[0], x[1], x[2], near, 1.0]);
                }
                let weights: Vec<f64> = (0..n)
                    .map(|i| if i % 4 == 0 { least } else { 1.5 })
                    .collect();
                let sqrt_w: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
                let kept = ranktest_screen_cols(&mat, n, m, &weights);
                assert_eq!(kept.contains(&3), power <= 9, "{power} {least}");
                if !are_far_from_collinear(&mat, m, &[0, 1, 2, 3, 4], &weights) {
                    long += 1;
                    continue;
                }
                short += 1;
                assert_eq!(kept, [0, 1, 2, 3, 4]);
                let mut basis: Vec<Vec<f64>> = Vec::new();
                for j in 0..m {
                    let column: Vec<f64> = mat[j..].iter().step_by(m).copied().collect();
                    let rest = gs_residual_vec(&basis, &column, &sqrt_w);
                    let share = weighted_norm(&rest, &sqrt_w) / weighted_norm(&column, &sqrt_w);
                    assert!(share > 1e-9, "{power} {least} {j}: {share}");
                    let length = rest.iter().map(|v| v * v).sum::<f64>().sqrt();
                    basis.push(rest.iter().map(|v| v / length).collect());
                }
            }
        }
        assert!(short > 10 && long > 40, "{short} {long}");
    }

    /// `(x * w.sqrt())^2` is too large for an `f64`, `w * x * x` is not.
    #[test]
    fn a_column_with_an_infinite_norm_is_left_out() {
        let cell = |at: usize| match at {
            0 => 9.480751908109176e153,
            _ if at.is_multiple_of(2) => (at as f64).sin(),
            _ => (at as f64).cos(),
        };
        let mat: Vec<f64> = (0..40).map(cell).collect();
        let weights = [2.0; 20];
        assert!(are_far_from_collinear(&mat, 2, &[0, 1], &weights));
        assert_eq!(ranktest_screen_cols(&mat, 20, 2, &weights), [1]);
    }

    /// The last column follows from the others, but no pivot is small before it: only the inverse
    /// shows that rounding decides about the last one.
    #[test]
    fn chains_of_close_columns_are_not_far_from_collinear() {
        let wave = |i: usize, j: usize| (((i * (j + 1)) % 997) as f64 * 0.0063 + j as f64).sin();
        for (near, m) in [(0.05, 6), (0.05, 8), (0.01, 5), (0.004, 4), (0.002, 4)] {
            let cell = |i: usize, j: usize| match j {
                0 => wave(i, 0),
                j if j + 1 == m => wave(i, m - 2),
                j => wave(i, j - 1) + near * wave(i, j),
            };
            let mat: Vec<f64> = (0..997 * m).map(|at| cell(at / m, at % m)).collect();
            let all: Vec<usize> = (0..m).collect();
            assert!(!are_far_from_collinear(&mat, m, &all, &[1.0; 997]));
        }
    }
}
