//! Programmable maximum-likelihood engine (`ml model`, `ml clear`, `ml query`, `ml check`,
//! `ml init`, `ml search`, `ml maximize`, `ml display`, `ml score`, `ml report`, `ml trace`,
//! `ml count`, `ml footnote`) and evaluator helper commands (`mleval`, `mlsum`, `mlvecsum`,
//! `mlmatsum`, `mlmatbysum`).
//!
//! Powered by the shared derivative-based optimization engine in `rustata_mata::opt_core`
//! (`nr`, `bfgs`, `dfp`, `bhhh`, hybrid schedules, linear equality constraints, and OIM/OPG/
//! robust/cluster variance estimation).

use std::collections::BTreeMap;
use std::sync::Arc;

use fixreg_core::sweeps::Waiting;
use rustata_mata::linalg::QuadSum;
use rustata_mata::opt_core::{
    self, ConstraintSystem, EvalOutput, OptConfig, OptEvaluator, OptResult, SingularHMethod,
    TechniqueSchedule, optimize_derivative, sandwich_vce,
};
use rustata_mata::opt_numderiv::{EquationSteps, NO_DERIVATIVES, Stop};
use serde::{Deserialize, Serialize};

use crate::commands::constraints::{SlashNames, build_cns_matrix};
use crate::commands::{
    InRange, extract_if_in, is_valid_stata_name_syntax, parse_options, split_options,
};
use crate::dataset::{ColumnData, StataNum, StataStorageType, StataVariable};
use crate::estimation::factor::{
    FittedColumnSpec, FittedComponent, FittedDesignSpec, ParsedTermList, UnseenLevelPolicy,
    expand_design_matrix, parse_factor_varlist,
};
use crate::estimation::gram::MANY_COLUMNS;
use crate::estimation::ml_common::{
    CLOSE, VceSpec, abbrev, chi2_tail, effective_n, parse_iterate, parse_vce, put, put_macros,
    put_weight_macros, sweep_many_by_rows, sym_invsym_pivoted, wald_invsym,
};
use crate::estimation::ordered_products::{Cells, Products, Table};
use crate::estimation::product_factor::doubt;
use crate::estimation::result::{DisplayOptions, EstimationResult, PredictionLink};
use crate::estimation::sample::{SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample};
use crate::runtime::expr::{eval_expr, eval_numeric_bound, parse_expr};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

mod predictors;
pub(super) mod rows;

use predictors::{Bases, Linear, Tiles};
use rows::{Numbers, SampleRows, Tracker, for_each_value, set_column, set_double};

// =============================================================================================
// Public session state types
// =============================================================================================

/// Hidden `StataDataset` stored-sample key tracking the exact observations marked by `ml model`
/// across `sort`, `gsort`, `keep`, and `drop` (matching Stata's internal `$ML_samp` lifecycle).
const ML_ACTIVE_SAMPLE_KEY: &str = "__rs_ml_active";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MlMethod {
    Lf,
    Lf0,
    Lf1,
    Lf2,
    D0,
    D1,
    D2,
    /// `d1` with a score variable for each equation, from which the gradient is taken.
    E1,
    E2,
    Gf0,
    Gf1,
    Gf2,
}

impl MlMethod {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        match raw.to_ascii_lowercase().as_str() {
            "lf" => Ok(Self::Lf),
            "lf0" => Ok(Self::Lf0),
            "lf1" | "lf1debug" => Ok(Self::Lf1),
            "lf2" | "lf2debug" => Ok(Self::Lf2),
            "d0" => Ok(Self::D0),
            "d1" | "d1debug" => Ok(Self::D1),
            "d2" | "d2debug" => Ok(Self::D2),
            "e1" | "e1debug" => Ok(Self::E1),
            "e2" | "e2debug" => Ok(Self::E2),
            "gf0" | "v0" => Ok(Self::Gf0),
            "gf1" | "gf1debug" | "v1" | "v1debug" => Ok(Self::Gf1),
            "gf2" | "gf2debug" | "v2" | "v2debug" => Ok(Self::Gf2),
            other => Err(SessionError::runtime(
                198,
                format!("ml method {other} not allowed"),
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lf => "lf",
            Self::Lf0 => "lf0",
            Self::Lf1 => "lf1",
            Self::Lf2 => "lf2",
            Self::D0 => "d0",
            Self::D1 => "d1",
            Self::D2 => "d2",
            Self::E1 => "e1",
            Self::E2 => "e2",
            Self::Gf0 => "gf0",
            Self::Gf1 => "gf1",
            Self::Gf2 => "gf2",
        }
    }

    #[must_use]
    const fn is_lf_simple(self) -> bool {
        matches!(self, Self::Lf)
    }

    #[must_use]
    const fn is_obs_level(self) -> bool {
        matches!(
            self,
            Self::Lf | Self::Lf0 | Self::Lf1 | Self::Lf2 | Self::Gf0 | Self::Gf1 | Self::Gf2
        )
    }

    /// Whether the program fills a score variable for each equation.
    #[must_use]
    const fn sets_scores(self) -> bool {
        matches!(self, Self::Lf1 | Self::Lf2 | Self::E1 | Self::E2)
    }

    #[must_use]
    const fn has_grad(self) -> bool {
        self.sets_scores() || matches!(self, Self::Lf | Self::D1 | Self::D2 | Self::Gf1 | Self::Gf2)
    }

    #[must_use]
    const fn has_hess(self) -> bool {
        matches!(self, Self::Lf | Self::Lf2 | Self::D2 | Self::E2 | Self::Gf2)
    }
}

/// One equation in an `ml model` specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlEquation {
    pub eq_name: String,
    pub is_freeparm: bool,
    pub depvars: Vec<String>,
    pub nocons: bool,
    pub offset_var: Option<String>,
    pub exposure_var: Option<String>,
    /// Original parsed RHS terms so the design matrix can be rebuilt on live dataset changes.
    #[serde(skip)]
    pub raw_rhs: ParsedTermList,
    /// Column names inside this equation (`x1`, `x2`, `_cons`, or `<parm>` for `/parm`).
    pub col_names: Vec<String>,
    /// Per-column omission flags (`true` for collinear or base-level columns fixed at 0).
    #[serde(default)]
    pub omitted: Vec<bool>,
    /// Expanded design column metadata for `predict`.
    pub expanded_cols: Vec<FittedColumnSpec>,
    pub factor_levels: BTreeMap<String, Vec<i64>>,
    /// Slice offset in the full parameter vector `b`.
    pub param_start: usize,
    pub param_len: usize,
    /// Design matrix on kept sample rows (`n_kept x param_len`, row-major).
    #[serde(skip)]
    pub design: Arc<Vec<f64>>,
    /// Offset vector on kept sample rows (`n_kept`; `ln(exposure)` when `exposure()` is used).
    #[serde(skip)]
    pub offset: Arc<Vec<f64>>,
    /// Whether this equation has at least one non-constant covariate (for `e(k_eq_model)`).
    pub has_covariates: bool,
}

/// Complete session-stored `ml model` definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlModelState {
    pub method: MlMethod,
    pub method_raw: String,
    /// Before `version 11` the programs of `d1` and `d2` get score variables too, for the variance.
    #[serde(default)]
    pub scores_beside_g: bool,
    pub program: String,
    pub equations: Vec<MlEquation>,
    pub all_depvars: Vec<String>,
    pub stripes: Vec<(String, String)>,
    #[serde(skip)]
    pub if_expr: Option<String>,
    #[serde(skip)]
    pub in_range: Option<InRange>,
    #[serde(skip)]
    pub kept_rows: Arc<Vec<usize>>,
    #[serde(skip)]
    pub kept_mask: Vec<bool>,
    #[serde(skip)]
    pub weights: Arc<Vec<f64>>,
    #[serde(skip)]
    pub weight_spec: Option<WeightSpec>,
    #[serde(default)]
    pub n_eff: f64,
    #[serde(skip)]
    pub(crate) vce: VceSpec,
    #[serde(skip)]
    pub clusters: Option<(Vec<usize>, usize)>,
    #[serde(default)]
    pub cluster_var: Option<String>,
    #[serde(default)]
    pub cns_matrix: Option<StataMatrix>,
    #[serde(default)]
    pub k_auto_cns: usize,
    #[serde(default)]
    pub omitted_params: Vec<usize>,
    #[serde(default)]
    pub nocnsnotes: bool,
    #[serde(skip)]
    pub schedule: TechniqueSchedule,
    #[serde(skip)]
    pub singular_h: SingularHMethod,
    #[serde(default)]
    pub negh: bool,
    #[serde(default)]
    pub missing_ok: bool,
    #[serde(default)]
    pub novce: bool,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub crittype: String,
    #[serde(default)]
    pub lf0: Option<(usize, f64)>,
    #[serde(default)]
    pub continue_prev: bool,
    #[serde(default)]
    pub waldtest: Option<isize>,
    #[serde(default)]
    pub obs_override: Option<usize>,
    #[serde(default)]
    pub init_b: Vec<f64>,
    #[serde(default)]
    pub init_set: bool,
    #[serde(default)]
    pub search_mode: String,
    #[serde(default)]
    pub repeat: usize,
    #[serde(default)]
    pub score_vars: Option<Vec<String>>,
    #[serde(default)]
    pub max_iter: usize,
    #[serde(default)]
    pub ptol: f64,
    #[serde(default)]
    pub ltol: f64,
    #[serde(default)]
    pub nrtol: f64,
    #[serde(default)]
    pub ignore_nrtol: bool,
    #[serde(default)]
    pub level: f64,
    #[serde(default)]
    pub nooutput: bool,
    #[serde(default)]
    pub noheader: bool,
    #[serde(default)]
    pub noclear: bool,
    #[serde(default)]
    pub trace: bool,
    #[serde(default)]
    pub count_enabled: bool,
    #[serde(default)]
    pub eval_count: usize,
    #[serde(default)]
    pub cmdline: String,
}

/// Active evaluator context pushed on `StataSession` while an `ml` evaluator program executes,
/// so `mleval` / `mlsum` / `mlvecsum` / `mlmatsum` / `mlmatbysum` resolve equations & weights directly.
#[derive(Debug, Clone)]
pub struct MlActiveEval {
    equations: Arc<Vec<MlEquation>>,
    tiles: Arc<Vec<Option<Tiles>>>,
    /// What `mleval` adds to each equation while `lf0` takes derivatives.
    moves: Vec<f64>,
    /// Keeps the rows aligned with the designs, offsets and weights when an evaluator sorts the data.
    tracker: Arc<Tracker>,
    weights: Arc<Vec<f64>>,
    bases: Bases,
}

/// Container stored on `StataSession` holding the active interactive `ml` model, the last posted
/// `ml` model (for `ml score` / `ml display` / `predict, xb|stdp|scores`), and the active
/// evaluator stack frame.
#[derive(Debug, Clone, Default)]
pub struct MlSessionStore {
    pub active: Option<MlModelState>,
    pub last_posted: Option<MlModelState>,
    /// Shared, because each helper command of an evaluator reads it.
    pub eval_ctx: Option<Arc<MlActiveEval>>,
}

// =============================================================================================
// Command entrypoints
// =============================================================================================

/// Dispatch `ml <subcommand> ...`.
pub fn exec_ml(
    session: &mut StataSession,
    rest: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return exec_ml_query(session);
    }
    let end = trimmed
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(trimmed.len());
    let sub = trimmed[..end].to_ascii_lowercase();
    let tail = trimmed[end..].trim();

    if abbrev(&sub, "model", 3) {
        exec_ml_model(session, tail, run)
    } else if sub == "clear" {
        exec_ml_clear(session)
    } else if abbrev(&sub, "query", 1) {
        exec_ml_query(session)
    } else if sub == "check" {
        exec_ml_check(session, tail, run)
    } else if abbrev(&sub, "init", 4) {
        exec_ml_init(session, tail)
    } else if abbrev(&sub, "search", 3) {
        exec_ml_search(session, tail, run)
    } else if abbrev(&sub, "maximize", 3) {
        exec_ml_maximize(session, tail, run)
    } else if abbrev(&sub, "display", 2) {
        exec_ml_display(session, tail)
    } else if sub == "score" {
        exec_ml_score(session, tail, run)
    } else if abbrev(&sub, "report", 3) {
        exec_ml_report(session, run)
    } else if sub == "trace" {
        exec_ml_trace(session, tail)
    } else if sub == "count" {
        exec_ml_count(session, tail)
    } else if abbrev(&sub, "footnote", 4) {
        Ok(())
    } else if abbrev(&sub, "plot", 2) || abbrev(&sub, "graph", 2) {
        Err(SessionError::not_implemented(format!(
            "ml {sub} is not implemented"
        )))
    } else {
        Err(SessionError::runtime(
            198,
            format!("ml subcommand {sub} not recognized"),
        ))
    }
}

fn clear_ml_globals(session: &mut StataSession) {
    let keys: Vec<String> = session
        .globals()
        .keys()
        .filter(|k| k.starts_with("ML_"))
        .cloned()
        .collect();
    for k in keys {
        session.remove_global_macro(&k);
    }
}

fn exec_ml_clear(session: &mut StataSession) -> Result<(), SessionError> {
    session.ml_store_mut().active = None;
    session.ml_store_mut().eval_ctx = None;
    clear_ml_globals(session);
    Ok(())
}

fn exec_ml_query(session: &mut StataSession) -> Result<(), SessionError> {
    let Some(m) = session.ml_store().active.clone() else {
        if session.output_enabled() {
            session.write_output_line("no ml model defined");
        }
        return Ok(());
    };
    if session.output_enabled() {
        session.write_output_line(&format!("Method:          {}", m.method_raw));
        session.write_output_line(&format!("Evaluator:       {}", m.program));
        session.write_output_line(&format!("Technique:       {}", m.schedule.text));
        session.write_output_line(&format!("VCE:             {}", m.vce.stata_name()));
        session.write_output_line(&format!("Equations:       {}", m.equations.len()));
        for (idx, eq) in m.equations.iter().enumerate() {
            session.write_output_line(&format!(
                "  Equation {}:    {} ({})",
                idx + 1,
                eq.eq_name,
                eq.col_names.join(" ")
            ));
        }
    }
    Ok(())
}

fn exec_ml_trace(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let arg = tail.trim().to_ascii_lowercase();
    let on = match arg.as_str() {
        "on" => true,
        "off" | "" => false,
        other => {
            return Err(SessionError::runtime(
                198,
                format!("ml trace {other} invalid"),
            ));
        }
    };
    if let Some(m) = session.ml_store_mut().active.as_mut() {
        m.trace = on;
    }
    Ok(())
}

fn exec_ml_count(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let arg = tail.trim().to_ascii_lowercase();
    if session.ml_store().active.is_some() {
        match arg.as_str() {
            "on" => {
                if let Some(m) = session.ml_store_mut().active.as_mut() {
                    m.count_enabled = true;
                }
            }
            "off" => {
                if let Some(m) = session.ml_store_mut().active.as_mut() {
                    m.count_enabled = false;
                }
            }
            "clear" => {
                if let Some(m) = session.ml_store_mut().active.as_mut() {
                    m.eval_count = 0;
                }
            }
            "" => {
                let count = session
                    .ml_store()
                    .active
                    .as_ref()
                    .map_or(0, |m| m.eval_count);
                if session.output_enabled() {
                    session.write_output_line(&format!("f = {count}"));
                }
            }
            other => {
                return Err(SessionError::runtime(
                    198,
                    format!("ml count {other} invalid"),
                ));
            }
        }
    }
    Ok(())
}

// =============================================================================================
// `ml model` parser
// =============================================================================================

#[derive(Debug)]
struct RawEquation {
    eq_name: Option<String>,
    is_freeparm: bool,
    depvars: Vec<String>,
    rhs_raw: String,
    nocons: bool,
    offset_var: Option<String>,
    exposure_var: Option<String>,
}

/// Split `<eq1> [<eq2> ...] [if ...] [in ...] [weight]` into raw equations and the trailing
/// sample/weight clause. Before `version 15`, `/parm` is the equation `parm` with only a constant.
fn parse_equations_and_tail(
    input: &str,
    old: bool,
) -> Result<(Vec<RawEquation>, String), SessionError> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut eqs = Vec::new();

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        if bytes[i] == b'(' {
            // Match balanced parentheses (respecting quotes).
            let start = i + 1;
            let mut depth = 1usize;
            let mut in_quote = false;
            i += 1;
            while i < len && depth > 0 {
                if bytes[i] == b'"' {
                    in_quote = !in_quote;
                } else if !in_quote {
                    if bytes[i] == b'(' {
                        depth += 1;
                    } else if bytes[i] == b')' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
                i += 1;
            }
            if depth != 0 {
                return Err(SessionError::syntax("unmatched '(' in ml model equation"));
            }
            let inner = &input[start..i];
            i += 1; // consume ')'
            eqs.push(parse_single_paren_eq(inner)?);
        } else if bytes[i] == b'/' {
            // Free parameter `/parm`.
            let start = i + 1;
            i += 1;
            while i < len
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'('
                && bytes[i] != b','
                && bytes[i] != b'['
            {
                i += 1;
            }
            let parm = input[start..i].trim();
            if parm.is_empty() {
                return Err(SessionError::syntax(
                    "free parameter name required after '/'",
                ));
            }
            eqs.push(RawEquation {
                eq_name: Some(parm.to_string()),
                is_freeparm: !old,
                depvars: Vec::new(),
                rhs_raw: String::new(),
                nocons: false,
                offset_var: None,
                exposure_var: None,
            });
        } else {
            // Remainder is `[if ...] [in ...] [weight]`.
            break;
        }
    }

    if eqs.is_empty() {
        return Err(SessionError::syntax(
            "ml model requires at least one equation",
        ));
    }
    Ok((eqs, input[i..].trim().to_string()))
}

fn parse_single_paren_eq(inner: &str) -> Result<RawEquation, SessionError> {
    let (body_raw, opts_raw) = split_options(inner.trim());
    let mut nocons = false;
    let mut offset_var = None;
    let mut exposure_var = None;
    let mut freeparm = false;
    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        if abbrev(&n, "noconstant", 6) && opt.arg.is_none() {
            nocons = true;
        } else if abbrev(&n, "offset", 3) {
            let v = opt.arg.unwrap_or_default().trim().to_string();
            if v.is_empty() {
                return Err(SessionError::syntax("offset() requires a variable"));
            }
            offset_var = Some(v);
        } else if abbrev(&n, "exposure", 3) {
            let v = opt.arg.unwrap_or_default().trim().to_string();
            if v.is_empty() {
                return Err(SessionError::syntax("exposure() requires a variable"));
            }
            exposure_var = Some(v);
        } else if n == "freeparm" && opt.arg.is_none() {
            freeparm = true;
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed in equation", opt.name),
            ));
        }
    }
    if offset_var.is_some() && exposure_var.is_some() {
        return Err(SessionError::runtime(
            198,
            "offset() and exposure() cannot both be specified",
        ));
    }

    let body = body_raw.trim();
    let (eq_name, after_colon) = if let Some(colon_pos) = find_top_level_char(body, ':') {
        let name = body[..colon_pos].trim();
        let rest = body[colon_pos + 1..].trim();
        (
            if name.is_empty() {
                None
            } else {
                Some(name.to_string())
            },
            rest,
        )
    } else {
        (None, body)
    };

    let (depvars, rhs_raw) = if let Some(eq_pos) = find_top_level_char(after_colon, '=') {
        let lhs = after_colon[..eq_pos].trim();
        let rhs = after_colon[eq_pos + 1..].trim();
        let deps: Vec<String> = lhs
            .split_whitespace()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        (deps, rhs.to_string())
    } else if freeparm && after_colon.is_empty() {
        (Vec::new(), String::new())
    } else {
        (Vec::new(), after_colon.to_string())
    };

    Ok(RawEquation {
        eq_name,
        is_freeparm: freeparm,
        depvars,
        rhs_raw,
        nocons,
        offset_var,
        exposure_var,
    })
}

fn find_top_level_char(s: &str, needle: char) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_quote = false;
    for (idx, ch) in s.char_indices() {
        if ch == '"' {
            in_quote = !in_quote;
        } else if !in_quote {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth = depth.saturating_sub(1);
            } else if depth == 0 && ch == needle {
                return Some(idx);
            }
        }
    }
    None
}

/// Collect all variable/TS names referenced by an `MlModelState` so temporary time-series columns
/// can be materialized inside [`crate::dataset::ts_ops::with_ts_columns`].
fn collect_ml_ts_terms(model: &MlModelState) -> Vec<String> {
    let mut terms = model.all_depvars.clone();
    if let Some(cv) = &model.cluster_var {
        terms.push(cv.clone());
    }
    for eq in &model.equations {
        terms.extend(eq.depvars.iter().cloned());
        if let Some(off) = &eq.offset_var {
            terms.push(off.clone());
        }
        if let Some(exp) = &eq.exposure_var {
            terms.push(exp.clone());
        }
        terms.extend(eq.raw_rhs.referenced_variables());
        for col in &eq.expanded_cols {
            for comp in &col.components {
                match comp {
                    FittedComponent::Continuous { var, .. }
                    | FittedComponent::FactorLevel { var, .. } => terms.push(var.clone()),
                    FittedComponent::Constant => {}
                }
            }
        }
    }
    terms
}

fn exec_ml_model(
    session: &mut StataSession,
    tail: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    let (init_opt, run_maximize) =
        crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
            exec_ml_model_setup(session, tail)
        })?;
    if let Some(init_spec) = init_opt {
        exec_ml_init(session, &init_spec)?;
    }
    if run_maximize {
        exec_ml_maximize(session, "", run)?;
        if session
            .ml_store()
            .active
            .as_ref()
            .is_some_and(|m| !m.noclear)
        {
            session.ml_store_mut().active = None;
            clear_ml_globals(session);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn exec_ml_model_setup(
    session: &mut StataSession,
    tail: &str,
) -> Result<(Option<String>, bool), SessionError> {
    // Stata `ml model` clears any previous active model upfront, even if the new call fails.
    session.ml_store_mut().active = None;
    clear_ml_globals(session);

    let (main_raw, opts_raw) = split_options(tail);
    let main_trimmed = main_raw.trim();

    // Token 1: method; Token 2: program name.
    let mut parts = main_trimmed.splitn(3, char::is_whitespace);
    let method_raw = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| SessionError::syntax("ml model requires a method"))?;
    let rest_after_method = parts.next().unwrap_or("").trim_start();
    let rest_all = match parts.next() {
        Some(r) => format!("{rest_after_method} {r}"),
        None => rest_after_method.to_string(),
    };
    let rest_all = rest_all.trim_start();
    let prog_end = rest_all
        .find(|c: char| c.is_whitespace() || c == '(' || c == '/')
        .unwrap_or(rest_all.len());
    let program = rest_all[..prog_end].trim().to_string();
    if program.is_empty() {
        return Err(SessionError::syntax("ml model requires a program name"));
    }
    let eqs_and_sample = rest_all[prog_end..].trim();

    let method = MlMethod::parse(method_raw)?;
    let is_old = session.version_num() < 11.0;
    let scores_beside_g = is_old && matches!(method, MlMethod::D1 | MlMethod::D2);
    if is_old && matches!(method, MlMethod::E1 | MlMethod::E2) {
        let text = format!("ml method {method_raw} needs version 11 or later");
        return Err(SessionError::runtime(199, text));
    }
    if session.program(&program).is_none()
        && crate::runtime::ado_loader::find_ado_source(session, &program).is_none()
    {
        return Err(SessionError::runtime(
            199,
            format!("unrecognized command:  {program}"),
        ));
    }
    let has_old_parms = session.version_num() < 15.0 || session.user_version_num() < 15.0;
    let (raw_eqs, sample_tail) = parse_equations_and_tail(eqs_and_sample, has_old_parms)?;
    if is_old && raw_eqs.iter().any(|eq| eq.is_freeparm) {
        return Err(SessionError::runtime(198, "option freeparm not allowed"));
    }

    // Parse `[if] [in] [weight]`.
    let (body_no_wt, weight_spec) = crate::estimation::sample::extract_weight_clause_with_default(
        &sample_tail,
        WeightKind::Frequency,
    )?;
    let (leftover, if_expr, in_range) = extract_if_in(&body_no_wt)?;
    if !leftover.trim().is_empty() {
        return Err(SessionError::syntax(format!(
            "unexpected tokens in ml model: {}",
            leftover.trim()
        )));
    }

    // Parse options.
    let mut vce_opt: Option<VceSpec> = None;
    let mut cluster_opt: Option<String> = None;
    let mut robust = false;
    let mut constraints_raw: Option<String> = None;
    let mut title: Option<String> = None;
    let mut crittype: Option<String> = None;
    let mut schedule = TechniqueSchedule::default();
    let mut singular_h = SingularHMethod::ModifiedMarquardt;
    let mut negh = scores_beside_g; // the programs of that time return the negative Hessian
    let mut collinear = false;
    let mut missing_ok = false;
    let mut novce = false;
    let mut lf0: Option<(usize, f64)> = None;
    let mut continue_prev = false;
    let mut waldtest: Option<isize> = None;
    let mut obs_override: Option<usize> = None;
    let mut init_opt: Option<String> = None;
    let mut search_mode = "on".to_string();
    let mut repeat = 0usize;
    let mut score_vars: Option<Vec<String>> = None;
    let mut run_maximize = false;
    let mut max_iter = 300usize;
    let mut ptol = 1e-6;
    let mut ltol = 1e-7;
    let mut nrtol = 1e-5;
    let mut ignore_nrtol = false;
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    let mut nooutput = false;
    let mut noheader = false;
    let mut noclear = false;
    let mut nocnsnotes = false;
    let mut trace = false;

    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().map(str::trim);
        if n == "vce" {
            let a = arg.ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            if !a.trim().is_empty() {
                let v = parse_vce(a)?;
                super::count_censored::validate_ml_vce(&v)?;
                vce_opt.get_or_insert(v);
            }
        } else if abbrev(&n, "robust", 1) && opt.arg.is_none() {
            robust = true;
        } else if abbrev(&n, "cluster", 2) {
            let v = arg.ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            if !v.is_empty() {
                cluster_opt.get_or_insert(v.to_string());
            }
        } else if abbrev(&n, "constraints", 5) {
            constraints_raw = arg.filter(|s| !s.is_empty()).map(str::to_string);
        } else if abbrev(&n, "title", 2) {
            title = arg.map(|s| s.trim_matches('"').to_string());
        } else if n == "crittype" {
            crittype = arg.map(|s| s.trim_matches('"').to_string());
        } else if abbrev(&n, "technique", 4) {
            schedule = TechniqueSchedule::parse(arg.unwrap_or("nr"))
                .map_err(|msg| SessionError::runtime(198, msg))?;
        } else if n == "negh" && opt.arg.is_none() && !scores_beside_g {
            negh = true;
        } else if abbrev(&n, "collinear", 3) && opt.arg.is_none() {
            collinear = true;
        } else if abbrev(&n, "missing", 4) && opt.arg.is_none() {
            missing_ok = true;
        } else if n == "novce" && opt.arg.is_none() {
            novce = true;
        } else if abbrev(&n, "maximize", 3) && opt.arg.is_none() {
            run_maximize = true;
        } else if abbrev(&n, "init", 3) {
            init_opt = arg.map(str::to_string);
        } else if abbrev(&n, "search", 3) {
            search_mode = arg.unwrap_or("on").to_ascii_lowercase();
        } else if abbrev(&n, "repeat", 1) && opt.arg.is_some() {
            repeat = arg
                .unwrap_or("10")
                .parse::<usize>()
                .map_err(|_| SessionError::syntax("repeat() invalid"))?;
        } else if abbrev(&n, "score", 2) {
            let vars: Vec<String> = arg
                .unwrap_or("")
                .split_whitespace()
                .map(str::to_string)
                .collect();
            if !vars.is_empty() {
                score_vars = Some(vars);
            }
        } else if n == "lf0" {
            let toks: Vec<&str> = arg.unwrap_or("").split_whitespace().collect();
            if toks.len() != 2 {
                return Err(SessionError::syntax("lf0() requires #k #ll0"));
            }
            let k0: usize = toks[0]
                .parse()
                .map_err(|_| SessionError::syntax("lf0() invalid k"))?;
            let ll0: f64 = toks[1]
                .parse()
                .map_err(|_| SessionError::syntax("lf0() invalid ll0"))?;
            lf0 = Some((k0, ll0));
        } else if abbrev(&n, "continue", 4) && opt.arg.is_none() {
            continue_prev = true;
        } else if abbrev(&n, "waldtest", 4) {
            let w: isize = arg
                .unwrap_or("1")
                .parse()
                .map_err(|_| SessionError::syntax("waldtest() invalid"))?;
            waldtest = Some(w);
        } else if n == "obs" {
            let o: usize = arg
                .unwrap_or("0")
                .parse()
                .map_err(|_| SessionError::syntax("obs() invalid"))?;
            obs_override = Some(o);
        } else if abbrev(&n, "difficult", 4) && opt.arg.is_none() {
            singular_h = SingularHMethod::Hybrid;
        } else if abbrev(&n, "iterate", 4) {
            max_iter = parse_iterate(arg)?;
        } else if abbrev(&n, "tolerance", 3) {
            ptol = parse_nonneg_f64(arg, "tolerance")?;
        } else if abbrev(&n, "ltolerance", 4) {
            ltol = parse_nonneg_f64(arg, "ltolerance")?;
        } else if abbrev(&n, "nrtolerance", 5) {
            nrtol = parse_nonneg_f64(arg, "nrtolerance")?;
        } else if abbrev(&n, "nonrtolerance", 6) && opt.arg.is_none() {
            ignore_nrtol = true;
        } else if abbrev(&n, "level", 1) && opt.arg.is_some() {
            level = parse_nonneg_f64(arg, "level")?;
        } else if abbrev(&n, "nooutput", 5) && opt.arg.is_none() {
            nooutput = true;
        } else if abbrev(&n, "noheader", 3) && opt.arg.is_none() {
            noheader = true;
        } else if n == "noclear" && opt.arg.is_none() {
            noclear = true;
        } else if n == "nocnsnotes" && opt.arg.is_none() {
            nocnsnotes = true;
        } else if n == "trace" && opt.arg.is_none() {
            trace = true;
        } else if abbrev(&n, "nopreserve", 5)
            || abbrev(&n, "nowarning", 6)
            || abbrev(&n, "noskipline", 6)
            || abbrev(&n, "nofootnote", 6)
            || abbrev(&n, "nocnsreport", 6)
            || abbrev(&n, "noomitted", 6)
            || abbrev(&n, "noemptycells", 7)
            || abbrev(&n, "baselevels", 4)
            || abbrev(&n, "allbaselevels", 7)
            || abbrev(&n, "coeflegend", 5)
            || abbrev(&n, "showeqns", 6)
            || n == "vsquish"
            || n == "nolstretch"
            || n == "nolo"
            || n == "nolog"
            || n == "lo"
            || n == "log"
            || n == "gradient"
            || n == "hessian"
            || n == "showstep"
            || n == "showtolerance"
            || n == "bounds"
            || n == "deriv"
            || n == "group"
            || n == "cformat"
            || n == "pformat"
            || n == "sformat"
            || abbrev(&n, "eform", 2)
            || matches!(
                n.as_str(),
                "hr" | "shr" | "irr" | "or" | "rrr" | "first" | "neq" | "plus"
            )
        {
            // Accepted display / compatibility options.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    // Black-box Stata 19.5: `vce()` wins over `robust`, the first of two `vce()` or `cluster()`
    // counts, and beside `cluster()` only a `vce(cluster ...)` on the same variable may stand.
    // Without any of them `pweight` forces `robust` and pure `bhhh` defaults to `opg`.
    let vce = match (vce_opt, cluster_opt) {
        (Some(VceSpec::Cluster(v)), Some(c))
            if resolve_single_var(session, &v)? != resolve_single_var(session, &c)? =>
        {
            return Err(SessionError::runtime(
                100,
                "vce(cluster) and cluster() name different variables",
            ));
        }
        (Some(v @ VceSpec::Cluster(_)), _) | (Some(v), None) => v,
        (Some(v), Some(_)) => {
            return Err(SessionError::runtime(
                if matches!(v, VceSpec::Oim) { 111 } else { 198 },
                "options vce() and cluster() may not be combined",
            ));
        }
        (None, Some(c)) => VceSpec::Cluster(c),
        (None, None)
            if robust
                || weight_spec
                    .as_ref()
                    .is_some_and(|w| w.kind == WeightKind::Probability) =>
        {
            VceSpec::Robust
        }
        (None, None) if schedule.is_pure_bhhh() => VceSpec::Opg,
        (None, None) => VceSpec::Oim,
    };

    // Validate `score()` variable names upfront so existing variables fail before fitting.
    if let Some(ref svars) = score_vars {
        validate_score_vars(session, raw_eqs.len(), svars)?;
    }

    let cluster_var = match &vce {
        VceSpec::Cluster(v) => Some(resolve_single_var(session, v)?),
        _ => None,
    };

    // Collect required variables for sample construction.
    let mut required_numeric = Vec::new();
    let mut all_depvars = Vec::new();
    let mut resolved_eq_depvars: Vec<Vec<String>> = Vec::with_capacity(raw_eqs.len());
    let mut parsed_rhs_list = Vec::with_capacity(raw_eqs.len());

    for eq in &raw_eqs {
        let mut eq_deps = Vec::with_capacity(eq.depvars.len());
        for dv in &eq.depvars {
            if !crate::dataset::ts_ops::is_ts_column_name(dv)
                && (dv.contains('.') || dv.contains('#'))
            {
                if let Err(err) =
                    crate::estimation::factor::strip_depvar_continuous_ops(session.dataset(), dv)
                    && err.rc() == 101
                {
                    return Err(err);
                }
                return Err(SessionError::syntax(format!(
                    "dependent variable `{dv}` may not contain factor operators"
                )));
            }
            let resolved = if crate::dataset::ts_ops::is_ts_column_name(dv) {
                let expanded_dv =
                    crate::estimation::factor::resolve_term_abbrevs(session.dataset(), dv);
                let canon = crate::dataset::ts_ops::canonical_term(&expanded_dv);
                crate::dataset::ts_ops::materialize_ts_columns(
                    session,
                    std::slice::from_ref(&canon),
                )?;
                canon
            } else {
                resolve_single_var(session, dv)?
            };
            if !all_depvars.contains(&resolved) {
                all_depvars.push(resolved.clone());
            }
            if !missing_ok {
                required_numeric.push(resolved.clone());
            }
            eq_deps.push(resolved);
        }
        resolved_eq_depvars.push(eq_deps);
        if let Some(off) = &eq.offset_var {
            let resolved = resolve_single_var(session, off)?;
            required_numeric.push(resolved);
        }
        if let Some(exp) = &eq.exposure_var {
            let resolved = resolve_single_var(session, exp)?;
            required_numeric.push(resolved);
        }
        let parsed = if eq.rhs_raw.trim().is_empty() {
            ParsedTermList::default()
        } else {
            let expanded =
                crate::estimation::factor::expand_plain_wildcards(session.dataset(), &eq.rhs_raw)?;
            parse_factor_varlist(&expanded)?
        };
        if !missing_ok {
            required_numeric.extend(parsed.referenced_variables());
        }
        parsed_rhs_list.push(parsed);
    }
    let mut ts_terms = all_depvars.clone();
    for p in &parsed_rhs_list {
        ts_terms.extend(p.referenced_variables());
    }
    crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;

    let mut required_any = Vec::new();
    if let Some(cv) = &cluster_var {
        required_any.push(cv.clone());
    }

    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr: if_expr.clone(),
            in_range: in_range.clone(),
            required_numeric_vars: required_numeric,
            required_any_type_vars: required_any,
            weight: weight_spec.clone(),
        },
    )?;

    let kept_rows = sample.kept_rows().to_vec();
    let kept_mask = sample.kept_mask();
    let n_kept = kept_rows.len();
    if n_kept == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    // Weights: normalize aweights to sum to n_kept (matching Stata).
    let weights: Vec<f64> = match (&weight_spec, sample.weights()) {
        (Some(ws), Some(raw_w)) => {
            if ws.kind == WeightKind::Analytic {
                let sum_w: f64 = raw_w.iter().sum();
                if sum_w <= 0.0 || !sum_w.is_finite() {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                let scale = (n_kept as f64) / sum_w;
                raw_w.iter().map(|&w| w * scale).collect()
            } else {
                raw_w.to_vec()
            }
        }
        _ => vec![1.0; n_kept],
    };
    let n_eff = effective_n(
        &weights,
        &(0..n_kept).collect::<Vec<_>>(),
        weight_spec.as_ref().map(|w| w.kind),
    );

    // Build cluster IDs if vce(cluster).
    let clusters = match &cluster_var {
        Some(cv) => {
            let resolved_cv = resolve_single_var(session, cv)?;
            let var = session.dataset().variable(&resolved_cv).ok_or_else(|| {
                SessionError::runtime(111, format!("variable {resolved_cv} not found"))
            })?;
            let mut map: BTreeMap<String, usize> = BTreeMap::new();
            let mut ids = Vec::with_capacity(n_kept);
            for &r in &kept_rows {
                let key = match var.data() {
                    ColumnData::Str(col) => col
                        .get_bytes(r)
                        .map(|b| crate::byte_text::bytes_to_text(b).into_owned())
                        .unwrap_or_default(),
                    ColumnData::StrL(col) => col
                        .get(r)
                        .map(|s| crate::byte_text::bytes_to_text(s.as_bytes()).into_owned())
                        .unwrap_or_default(),
                    _ => match var.data().get_num(r) {
                        Some(StataNum::Finite(v)) => {
                            let bits = if v == 0.0 {
                                0.0f64.to_bits()
                            } else {
                                v.to_bits()
                            };
                            format!("n:{bits}")
                        }
                        _ => "m".to_string(),
                    },
                };
                let next = map.len();
                let id = *map.entry(key).or_insert(next);
                ids.push(id);
            }
            Some((ids, map.len()))
        }
        None => None,
    };

    // Build equations and design matrices.
    let mut equations = Vec::with_capacity(raw_eqs.len());
    let mut stripes = Vec::new();
    let mut omitted_params = Vec::new();
    let mut param_cursor = 0usize;

    for (idx, ((raw_eq, parsed_rhs), resolved_deps)) in raw_eqs
        .into_iter()
        .zip(parsed_rhs_list)
        .zip(resolved_eq_depvars)
        .enumerate()
    {
        let resolved_offset = match raw_eq.offset_var.as_deref() {
            Some(off) => Some(resolve_single_var(session, off)?),
            None => None,
        };
        let resolved_exposure = match raw_eq.exposure_var.as_deref() {
            Some(exp) => Some(resolve_single_var(session, exp)?),
            None => None,
        };
        let offset = build_offset_vec(
            session,
            &kept_rows,
            resolved_offset.as_deref(),
            resolved_exposure.as_deref(),
        )?;

        if raw_eq.is_freeparm && parsed_rhs.terms.is_empty() {
            let parm_name = raw_eq.eq_name.unwrap_or_else(|| format!("eq{}", idx + 1));
            let stripe = ("/".to_string(), parm_name.clone());
            stripes.push(stripe);
            equations.push(MlEquation {
                eq_name: "/".to_string(),
                is_freeparm: true,
                depvars: resolved_deps,
                nocons: false,
                offset_var: resolved_offset,
                exposure_var: resolved_exposure,
                raw_rhs: parsed_rhs,
                col_names: vec![parm_name],
                omitted: vec![false],
                expanded_cols: Vec::new(),
                factor_levels: BTreeMap::new(),
                param_start: param_cursor,
                param_len: 1,
                design: Arc::new(vec![1.0; n_kept]),
                offset: Arc::new(offset),
                has_covariates: false,
            });
            param_cursor += 1;
            continue;
        }

        let eq_name = raw_eq.eq_name.unwrap_or_else(|| format!("eq{}", idx + 1));
        let include_cons = !raw_eq.nocons;
        let mut expanded = expand_design_matrix(
            session.dataset(),
            &sample,
            &parsed_rhs,
            &eq_name,
            include_cons,
        )?;
        let param_len = expanded.spec.columns.len();
        if param_len == 0 {
            return Err(SessionError::runtime(
                102,
                format!("equation {eq_name} has no parameters"),
            ));
        }
        let mut design = vec![0.0; n_kept * param_len];
        for c_idx in 0..param_len {
            for r in 0..n_kept {
                design[r * param_len + c_idx] = expanded.full_columns[c_idx][r];
            }
        }
        let mut omitted: Vec<bool> = expanded
            .spec
            .columns
            .iter()
            .map(|c| c.is_omitted || c.is_base)
            .collect();
        if !collinear {
            let newly_omitted = detect_collinear_columns(
                &design,
                n_kept,
                param_len,
                &expanded.spec.columns,
                &omitted,
            );
            for c_idx in newly_omitted {
                omitted[c_idx] = true;
                let orig_name = expanded.spec.columns[c_idx].stripe.1.clone();
                expanded.spec.mark_collinear_omitted(c_idx);
                if session.output_enabled() {
                    session.write_output_line(&format!(
                        "note: {orig_name} omitted because of collinearity."
                    ));
                }
            }
        }
        let mut col_names = Vec::with_capacity(param_len);
        for (c_idx, col) in expanded.spec.columns.iter().enumerate() {
            col_names.push(col.stripe.1.clone());
            stripes.push((eq_name.clone(), col.stripe.1.clone()));
            if omitted[c_idx] {
                omitted_params.push(param_cursor + c_idx);
                for r in 0..n_kept {
                    design[r * param_len + c_idx] = 0.0;
                }
            }
        }
        let has_covariates = col_names
            .iter()
            .enumerate()
            .any(|(c_idx, c)| c != "_cons" && !omitted[c_idx]);
        equations.push(MlEquation {
            eq_name,
            is_freeparm: false,
            depvars: resolved_deps,
            nocons: raw_eq.nocons,
            offset_var: resolved_offset,
            exposure_var: resolved_exposure,
            raw_rhs: parsed_rhs,
            col_names,
            omitted,
            expanded_cols: expanded.spec.columns,
            factor_levels: expanded.spec.factor_levels,
            param_start: param_cursor,
            param_len,
            design: Arc::new(design),
            offset: Arc::new(offset),
            has_covariates,
        });
        param_cursor += param_len;
    }

    let k_total = param_cursor;
    let (cns_matrix, k_auto_cns) = match &constraints_raw {
        Some(raw) => {
            let (mat_opt, notes) = build_cns_matrix(session, raw, &stripes)?;
            if !nocnsnotes && session.output_enabled() {
                for note in notes {
                    session.write_output_line(&note);
                }
            }
            match mat_opt {
                Some((mat, auto)) => (Some(mat), auto),
                None => (None, 0),
            }
        }
        None => (None, 0),
    };

    // If `continue` was specified and previous `e(ll)` exists, record `lf0`.
    let lf0 = if lf0.is_some() {
        lf0
    } else if continue_prev {
        let prev_ll = match session.e_returns().get_scalar("ll") {
            Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
            _ => None,
        };
        let prev_k = match session.e_returns().get_scalar("k") {
            Some(StataScalar::Float(v)) if v.is_finite() => *v as usize,
            _ => 0,
        };
        prev_ll.map(|v| (prev_k, v))
    } else {
        None
    };

    let crittype = crittype.unwrap_or_else(|| match &vce {
        VceSpec::Robust | VceSpec::Cluster(_) => "log pseudolikelihood".to_string(),
        _ => "log likelihood".to_string(),
    });

    let model = MlModelState {
        method,
        method_raw: method_raw.to_string(),
        scores_beside_g,
        program,
        equations,
        all_depvars,
        stripes,
        if_expr,
        in_range,
        kept_rows: Arc::new(kept_rows),
        kept_mask,
        weights: Arc::new(weights),
        weight_spec,
        n_eff,
        vce,
        clusters,
        cluster_var,
        cns_matrix,
        k_auto_cns,
        omitted_params,
        nocnsnotes,
        schedule,
        singular_h,
        negh,
        missing_ok,
        novce,
        title,
        crittype,
        lf0,
        continue_prev,
        waldtest,
        obs_override,
        init_b: vec![0.0; k_total],
        init_set: false,
        search_mode,
        repeat,
        score_vars,
        max_iter,
        ptol,
        ltol,
        nrtol,
        ignore_nrtol,
        level,
        nooutput,
        noheader,
        noclear,
        trace,
        count_enabled: false,
        eval_count: 0,
        cmdline: format!("ml model {}", tail.trim()),
    };

    let initial_mask = model.kept_mask.clone();
    session.ml_store_mut().active = Some(model);
    let _ = session.set_stored_estimate_sample(ML_ACTIVE_SAMPLE_KEY, initial_mask);

    Ok((init_opt, run_maximize))
}

fn resolve_single_var(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    let vars = crate::commands::resolve_varlist(session.dataset(), raw.trim(), false)?;
    if vars.len() != 1 {
        return Err(SessionError::runtime(
            111,
            format!("variable {raw} not found"),
        ));
    }
    Ok(vars.into_iter().next().expect("checked len == 1"))
}

fn build_offset_vec(
    session: &StataSession,
    kept_rows: &[usize],
    offset_var: Option<&str>,
    exposure_var: Option<&str>,
) -> Result<Vec<f64>, SessionError> {
    if let Some(vname) = offset_var {
        let resolved = resolve_single_var(session, vname)?;
        let var = session
            .dataset()
            .variable(&resolved)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {resolved} not found")))?;
        let mut out = Vec::with_capacity(kept_rows.len());
        for &r in kept_rows {
            match var.data().get_num(r) {
                Some(StataNum::Finite(x)) => out.push(x),
                _ => {
                    return Err(SessionError::runtime(
                        2000,
                        "offset contains missing values",
                    ));
                }
            }
        }
        return Ok(out);
    }
    if let Some(vname) = exposure_var {
        let resolved = resolve_single_var(session, vname)?;
        let var = session
            .dataset()
            .variable(&resolved)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {resolved} not found")))?;
        let mut out = Vec::with_capacity(kept_rows.len());
        for &r in kept_rows {
            match var.data().get_num(r) {
                Some(StataNum::Finite(x)) if x > 0.0 => out.push(x.ln()),
                _ => {
                    return Err(SessionError::runtime(
                        459,
                        "exposure variable must be strictly positive",
                    ));
                }
            }
        }
        return Ok(out);
    }
    Ok(vec![0.0; kept_rows.len()])
}

fn parse_nonneg_f64(arg: Option<&str>, name: &str) -> Result<f64, SessionError> {
    let raw = arg.unwrap_or("").trim();
    let v: f64 = raw
        .parse()
        .ok()
        .filter(|x: &f64| x.is_finite() && *x >= 0.0)
        .ok_or_else(|| SessionError::syntax(format!("{name}({raw}) invalid")))?;
    Ok(v)
}

// =============================================================================================
// `ml init`
// =============================================================================================

/// The system of the constraints `cns`, which loses repeated rows. Stata only looks for these where
/// there are fewer rows than coefficients, and refuses rows that depend on each other, even if they agree.
pub(crate) fn constraint_system(cns: &mut StataMatrix) -> Result<ConstraintSystem, SessionError> {
    let k = cns.cols - 1;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for row in cns.values.chunks(cns.cols) {
        let number = |c: &MatrixCell| match c {
            MatrixCell::Finite(v) => *v,
            MatrixCell::Missing(_) => f64::NAN,
        };
        let row: Vec<f64> = row.iter().map(number).collect();
        if cns.rows >= k || !rows.contains(&row) {
            rows.push(row);
        }
    }
    let flat = rows.concat();
    let system = ConstraintSystem::from_cns_matrix(&flat, rows.len(), k)
        .ok()
        .filter(|system| system.q + rows.len() == k)
        .ok_or_else(|| SessionError::runtime(412, "redundant or inconsistent constraints"))?;
    cns.rows = rows.len();
    cns.row_stripes.truncate(cns.rows);
    cns.values = flat.into_iter().map(MatrixCell::Finite).collect();
    Ok(system)
}

/// The variance of coefficients of which some are held fixed.
struct Beside {
    /// The `k x k` variance, once the pivots have been subtracted.
    left: Vec<f64>,
    k: usize,
    /// Its diagonal as it is now.
    variances: Vec<f64>,
    /// With many coefficients: fixed ones that `left` still has to take in.
    pivots: Option<Waiting>,
}

impl Beside {
    fn new(v: &[f64], k: usize, many: usize) -> Self {
        // The pivots leave steps out whose factor is zero, which is the same for finite numbers only.
        let can_wait = k >= many && v.iter().all(|x| x.is_finite());
        Self {
            left: v.to_vec(),
            k,
            variances: v.iter().step_by(k + 1).copied().collect(),
            pivots: can_wait.then(|| Waiting::new(k)),
        }
    }

    /// Holds the coefficient `j` fixed as well.
    fn fix(&mut self, j: usize) {
        let k = self.k;
        let Some(pivots) = &mut self.pivots else {
            let row = self.left[j * k..(j + 1) * k].to_vec();
            for (i, cells) in self.left.chunks_mut(k).enumerate() {
                let f = cells[j] / row[j];
                for (cell, x) in cells.iter_mut().zip(&row) {
                    *cell -= f * x;
                }
                self.variances[i] = cells[i];
            }
            return;
        };
        if pivots.is_full() {
            pivots.subtract_from_matrix(&mut self.left, |_, _| ());
        }
        let mut row = self.left[j * k..(j + 1) * k].to_vec();
        pivots.subtract_from_row(j, &mut row);
        let mut factors: Vec<f64> = self.left[j..].iter().step_by(k).copied().collect();
        pivots.subtract_from_column(j, 0, &mut factors);
        for ((variance, f), x) in self.variances.iter_mut().zip(&mut factors).zip(&row) {
            *f /= row[j];
            *variance -= *f * x;
        }
        pivots.push(&row, &factors);
    }
}

/// The coefficients `tested` that still vary with all others held fixed. Of those that depend on each
/// other, the ones with the largest variance stay, as with the pivots of Stata's `invsym()`.
pub(crate) fn free_beside_others(v: &[f64], k: usize, tested: &[usize]) -> Vec<usize> {
    free_beside(v, k, tested, MANY_COLUMNS)
}

/// [`free_beside_others`], where the pivots wait from `many` coefficients on.
pub(super) fn free_beside(v: &[f64], k: usize, tested: &[usize], many: usize) -> Vec<usize> {
    let varies = |left: &Beside, j: usize| {
        let (rest, floor) = (left.variances[j], (1e-9 * v[j * (k + 1)]).max(1e-19));
        if rest > floor / CLOSE && rest < floor * CLOSE {
            doubt();
        }
        rest > floor
    };
    let mut left = Beside::new(v, k, many);
    for j in (0..k).filter(|j| !tested.contains(j)) {
        if varies(&left, j) {
            left.fix(j);
        }
    }
    let mut open = tested.to_vec();
    let mut kept = Vec::new();
    loop {
        open.retain(|&j| varies(&left, j)); // not one that is fixed: its variance is 0
        let most = (open.iter().map(|&j| left.variances[j])).fold(0.0, f64::max);
        // Under a constraint such as `x + w = 1` two are the same up to rounding, and the last one stays
        let last = open
            .iter()
            .rfind(|&&j| left.variances[j] >= (1.0 - 1e-9) * most);
        let Some(&next) = last else { break };
        left.fix(next);
        kept.push(next);
    }
    kept
}

/// `ml init`: vectors and `[eq:]name=#`, or with `copy` vectors and numbers that are joined. Black-box
/// StataNow/SE 19.5: a missing cell sets nothing (0 with `copy`), and an error changes nothing.
fn exec_ml_init(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let Some(mut model) = session.ml_store().active.clone() else {
        return Err(SessionError::runtime(198, "no ml model defined"));
    };
    let (main, opts_raw) = split_options(tail);
    let (mut copy, mut skip) = (false, false);
    for opt in parse_options(opts_raw)? {
        match (opt.name.to_ascii_lowercase().as_str(), &opt.arg) {
            ("copy", None) => copy = true,
            ("skip", None) => skip = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let k = model.stripes.len();
    let is_old = session.version_num() < 15.0;
    let slash = SlashNames::of(session);
    let (mut joined, mut set) = (Vec::new(), vec![false; k]);
    for token in normalize_eq_assignments(main).split_whitespace() {
        let vector = match token {
            "e(b)" => session.e_returns().get_matrix("b"),
            _ => session.matrix(token),
        };
        if vector.is_some_and(|m| m.rows != 1 && m.cols != 1) {
            return Err(SessionError::runtime(503, format!("{token} is no vector")));
        }
        let cells = vector.into_iter().flat_map(|m| m.values.iter());
        let cells = cells.map(|cell| match cell {
            MatrixCell::Finite(x) => Some(*x),
            MatrixCell::Missing(_) => None,
        });
        let number = |text: &str| text.parse::<f64>().ok().filter(|x| x.is_finite());
        if copy {
            if vector.is_none() {
                let text = "option copy takes a list of numbers or vectors";
                joined.push(number(token).ok_or_else(|| SessionError::runtime(198, text))?);
            }
            joined.extend(cells.map(|cell| cell.unwrap_or(0.0)));
            continue;
        }
        let mut named = Vec::new();
        if let Some(m) = vector {
            let names = [&m.row_stripes, &m.col_stripes][usize::from(m.rows == 1)];
            let names = names.iter().map(|(eq, name)| (eq.as_str(), name.as_str()));
            named.extend(names.zip(cells));
        } else if let Some((name, value)) = token.split_once('=') {
            let text = format!("'{value}' found where number expected");
            let value = number(value).ok_or_else(|| SessionError::runtime(7, text))?;
            named.push((name.split_once(':').unwrap_or(("", name)), Some(value)));
        } else if number(token).is_some() {
            return Err(SessionError::runtime(198, "numbers need option copy"));
        } else {
            return Err(SessionError::runtime(111, format!("{token} not found")));
        }
        for ((eq, name), value) in named {
            let eq = if eq == "_" { "" } else { eq };
            // Without an equation the first coefficient of that name
            let at = |eq: &str, name: &str| {
                let mut stripes = model.stripes.iter();
                stripes.position(|(e, c)| (eq.is_empty() || e == eq) && c == name)
            };
            let parm = name.strip_prefix('/').filter(|_| eq.is_empty());
            let found = match (eq.strip_prefix('/').or(parm), eq) {
                (None, _) => at(eq, name),
                (Some(_), "/") => slash.find(name, at),
                // Typed before `version 15`, `/name` is the constant of `name`, whatever follows
                (Some(parm), _) if is_old && vector.is_none() => at(parm, "_cons"),
                (Some(parm), "") if slash.bare || vector.is_some() => slash.find(parm, at),
                _ => None,
            };
            match found {
                Some(at) if std::mem::replace(&mut set[at], value.is_some()) => {
                    let text = format!("{eq}:{name} specified more than once");
                    return Err(SessionError::runtime(507, text));
                }
                Some(at) => model.init_b[at] = value.unwrap_or(model.init_b[at]),
                None if skip => {}
                None => {
                    let text = format!("{eq}:{name} is not in the ml model");
                    return Err(SessionError::runtime(111, text));
                }
            }
        }
    }
    if copy {
        if joined.len() != k {
            let text = format!("{k} initial values needed, {} given", joined.len());
            return Err(SessionError::runtime(503, text));
        }
        model.init_b = joined;
    }
    model.init_set |= !main.trim().is_empty();
    session.ml_store_mut().active = Some(model);
    Ok(())
}

fn normalize_eq_assignments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '=' {
            while out.ends_with(' ') {
                out.pop();
            }
            out.push('=');
            i += 1;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Detect collinear columns in a single equation's `n_kept x param_len` design matrix via
/// Gram–Schmidt orthogonalization (anchoring `_cons` first when present so constant predictors are
/// omitted rather than `_cons`, matching Stata).
fn detect_collinear_columns(
    design: &[f64],
    n_kept: usize,
    param_len: usize,
    cols: &[FittedColumnSpec],
    already_omitted: &[bool],
) -> Vec<usize> {
    if n_kept == 0 {
        return Vec::new();
    }
    let mut order = Vec::with_capacity(param_len);
    for (c, col) in cols.iter().enumerate() {
        if !already_omitted[c] && col.stripe.1 == "_cons" {
            order.push(c);
        }
    }
    for (c, col) in cols.iter().enumerate() {
        if !already_omitted[c] && col.stripe.1 != "_cons" {
            order.push(c);
        }
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut omitted = Vec::new();
    for c in order {
        let mut v: Vec<f64> = (0..n_kept).map(|r| design[r * param_len + c]).collect();
        let orig_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        if orig_norm_sq <= 1e-24 || !orig_norm_sq.is_finite() {
            if cols[c].stripe.1 != "_cons" {
                omitted.push(c);
            }
            continue;
        }
        // Two-pass modified Gram–Schmidt for numerical stability.
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= dot * qi;
                }
            }
        }
        let rem_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        if rem_norm_sq <= 1e-18 * orig_norm_sq {
            if cols[c].stripe.1 != "_cons" {
                omitted.push(c);
            }
        } else {
            let inv_norm = 1.0 / rem_norm_sq.sqrt();
            for vi in &mut v {
                *vi *= inv_norm;
            }
            basis.push(v);
        }
    }
    omitted
}

/// Validate `score(newvarlist)` upfront and return expanded variable names without mutating data.
fn validate_score_vars(
    session: &StataSession,
    k_eq: usize,
    svars: &[String],
) -> Result<Vec<String>, SessionError> {
    let expanded: Vec<String> = if svars.len() == 1 && svars[0].ends_with('*') {
        let prefix = svars[0].trim_end_matches('*');
        (1..=k_eq).map(|i| format!("{prefix}{i}")).collect()
    } else {
        svars.to_vec()
    };
    if expanded.len() != k_eq {
        return Err(SessionError::runtime(
            102,
            format!(
                "score() expects {k_eq} variable names, got {}",
                expanded.len()
            ),
        ));
    }
    let mut seen = std::collections::HashSet::with_capacity(expanded.len());
    for vname in &expanded {
        if !is_valid_stata_name_syntax(vname) {
            return Err(SessionError::runtime(
                198,
                format!("score(): invalid variable name {vname}"),
            ));
        }
        if !seen.insert(vname.as_str()) {
            return Err(SessionError::runtime(
                110,
                format!("variable {vname} already defined"),
            ));
        }
        if session.dataset().variable(vname).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {vname} already defined"),
            ));
        }
    }
    Ok(expanded)
}

/// Rebuild a stored `MlModelState`'s sample mask, weights, clusters, offsets, and design matrices
/// against the CURRENT live dataset. What is omitted and the constraints stay as `ml model` found them.
///
/// Honors the exact observations marked at `ml model` time (`ML_ACTIVE_SAMPLE_KEY` tracked on
/// `StataDataset` across `sort`/`gsort`/`keep`/`drop`), so `sort`/`drop` between `ml model` and
/// `ml maximize` never re-evaluates `if`/`in` on moved rows.
fn refresh_model_for_live_dataset(
    session: &StataSession,
    model: &mut MlModelState,
) -> Result<(), SessionError> {
    let mut required_numeric = Vec::new();
    for eq in &model.equations {
        if !model.missing_ok {
            required_numeric.extend(eq.depvars.iter().cloned());
        }
        if let Some(off) = &eq.offset_var {
            required_numeric.push(off.clone());
        }
        if let Some(exp) = &eq.exposure_var {
            required_numeric.push(exp.clone());
        }
        if !model.missing_ok {
            required_numeric.extend(eq.raw_rhs.referenced_variables());
        }
    }
    let mut required_any = Vec::new();
    if let Some(cv) = &model.cluster_var {
        required_any.push(cv.clone());
    }

    let n_total = session.dataset().n_obs();
    let tracked_mask = session
        .stored_estimate_sample(ML_ACTIVE_SAMPLE_KEY)
        .filter(|m| m.len() == n_total);

    let (kept_rows, kept_mask, raw_weights_opt) = if let Some(tmask) = tracked_mask {
        // Intersect the `ml model`-marked observations with live non-missing checks & weights.
        let sample = build_estimation_sample(
            session,
            &SampleRoleSpec {
                if_expr: None,
                in_range: None,
                required_numeric_vars: required_numeric,
                required_any_type_vars: required_any,
                weight: model.weight_spec.clone(),
            },
        )?;
        let mut live_rows = Vec::new();
        let mut live_mask = vec![false; n_total];
        let mut live_w = sample.weights().map(|_| Vec::new());
        for (pos, &r) in sample.kept_rows().iter().enumerate() {
            if tmask.get(r).copied().unwrap_or(false) {
                live_rows.push(r);
                live_mask[r] = true;
                if let (Some(dst), Some(src)) = (live_w.as_mut(), sample.weights()) {
                    dst.push(src[pos]);
                }
            }
        }
        (live_rows, live_mask, live_w)
    } else {
        let sample = build_estimation_sample(
            session,
            &SampleRoleSpec {
                if_expr: model.if_expr.clone(),
                in_range: model.in_range.clone(),
                required_numeric_vars: required_numeric,
                required_any_type_vars: required_any,
                weight: model.weight_spec.clone(),
            },
        )?;
        (
            sample.kept_rows().to_vec(),
            sample.kept_mask(),
            sample.weights().map(<[f64]>::to_vec),
        )
    };
    let n_kept = kept_rows.len();
    if n_kept == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let weights: Vec<f64> = match (&model.weight_spec, raw_weights_opt.as_deref()) {
        (Some(ws), Some(raw_w)) => {
            if ws.kind == WeightKind::Analytic {
                let sum_w: f64 = raw_w.iter().sum();
                if sum_w <= 0.0 || !sum_w.is_finite() {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                let scale = (n_kept as f64) / sum_w;
                raw_w.iter().map(|&w| w * scale).collect()
            } else {
                raw_w.to_vec()
            }
        }
        _ => vec![1.0; n_kept],
    };
    let n_eff = effective_n(
        &weights,
        &(0..n_kept).collect::<Vec<_>>(),
        model.weight_spec.as_ref().map(|w| w.kind),
    );
    let clusters = match &model.cluster_var {
        Some(cv) => {
            let var = session
                .dataset()
                .variable(cv)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {cv} not found")))?;
            let mut map: BTreeMap<String, usize> = BTreeMap::new();
            let mut ids = Vec::with_capacity(n_kept);
            for &r in &kept_rows {
                let key = match var.data() {
                    ColumnData::Str(col) => col
                        .get_bytes(r)
                        .map(|b| crate::byte_text::bytes_to_text(b).into_owned())
                        .unwrap_or_default(),
                    ColumnData::StrL(col) => col
                        .get(r)
                        .map(|s| crate::byte_text::bytes_to_text(s.as_bytes()).into_owned())
                        .unwrap_or_default(),
                    _ => match var.data().get_num(r) {
                        Some(StataNum::Finite(v)) => {
                            let bits = if v == 0.0 {
                                0.0f64.to_bits()
                            } else {
                                v.to_bits()
                            };
                            format!("n:{bits}")
                        }
                        _ => "m".to_string(),
                    },
                };
                let next = map.len();
                let id = *map.entry(key).or_insert(next);
                ids.push(id);
            }
            Some((ids, map.len()))
        }
        None => None,
    };

    for eq in &mut model.equations {
        eq.offset = Arc::new(build_offset_vec(
            session,
            &kept_rows,
            eq.offset_var.as_deref(),
            eq.exposure_var.as_deref(),
        )?);
        if eq.is_freeparm {
            eq.design = Arc::new(vec![1.0; n_kept]);
            continue;
        }
        let eq_design = FittedDesignSpec {
            equation: eq.eq_name.clone(),
            columns: eq.expanded_cols.clone(),
            factor_levels: eq.factor_levels.clone(),
            include_constant: !eq.nocons,
            aliases: None,
            alias_snapshot: None,
        };
        let mut design = vec![0.0; n_kept * eq.param_len];
        let mut design_rows = eq_design.rows(session.dataset());
        for (cells, &r) in design.chunks_mut(eq.param_len).zip(&kept_rows) {
            if let Some(row_vals) = design_rows.get(r)? {
                for ((cell, &val), &omitted) in cells.iter_mut().zip(row_vals).zip(&eq.omitted) {
                    *cell = if omitted { 0.0 } else { val };
                }
            }
        }
        eq.design = Arc::new(design);
    }
    model.kept_rows = Arc::new(kept_rows);
    model.kept_mask = kept_mask;
    model.weights = Arc::new(weights);
    model.n_eff = n_eff;
    model.clusters = clusters;
    Ok(())
}

/// Rebuild a model's live `kept_rows`, `design`, `offset`, and `weights` specifically over
/// `target_rows` of the current dataset for `ml score` / `predict, scores`.
fn refresh_model_for_score_rows(
    session: &StataSession,
    model: &mut MlModelState,
    target_rows: &[usize],
) -> Result<(), SessionError> {
    let n_total = session.dataset().n_obs();
    let mut valid_rows = Vec::with_capacity(target_rows.len());
    let mut per_eq_designs: Vec<Vec<f64>> = model.equations.iter().map(|_| Vec::new()).collect();
    let mut per_eq_offsets: Vec<Vec<f64>> = model.equations.iter().map(|_| Vec::new()).collect();
    let eq_specs: Vec<Option<FittedDesignSpec>> = model
        .equations
        .iter()
        .map(|eq| {
            if eq.is_freeparm {
                None
            } else {
                Some(FittedDesignSpec {
                    equation: eq.eq_name.clone(),
                    columns: eq.expanded_cols.clone(),
                    factor_levels: eq.factor_levels.clone(),
                    include_constant: !eq.nocons,
                    aliases: None,
                    alias_snapshot: None,
                })
            }
        })
        .collect();

    'row_loop: for &r in target_rows {
        if r >= n_total {
            continue;
        }
        if !model.missing_ok {
            for dv in &model.all_depvars {
                let ok = session
                    .dataset()
                    .variable(dv)
                    .and_then(|v| v.data().get_num(r))
                    .is_some_and(|n| matches!(n, StataNum::Finite(x) if x.is_finite()));
                if !ok {
                    continue 'row_loop;
                }
            }
        }
        let mut row_designs: Vec<Vec<f64>> = Vec::with_capacity(model.equations.len());
        let mut row_offsets: Vec<f64> = Vec::with_capacity(model.equations.len());
        for (e_idx, eq) in model.equations.iter().enumerate() {
            let off_val = if let Some(off) = &eq.offset_var {
                match session
                    .dataset()
                    .variable(off)
                    .and_then(|v| v.data().get_num(r))
                {
                    Some(StataNum::Finite(x)) if x.is_finite() => x,
                    _ => continue 'row_loop,
                }
            } else if let Some(exp) = &eq.exposure_var {
                match session
                    .dataset()
                    .variable(exp)
                    .and_then(|v| v.data().get_num(r))
                {
                    Some(StataNum::Finite(x)) if x.is_finite() && x > 0.0 => x.ln(),
                    _ => continue 'row_loop,
                }
            } else {
                0.0
            };
            row_offsets.push(off_val);

            if eq.is_freeparm {
                row_designs.push(vec![1.0]);
            } else if let Some(ref spec) = eq_specs[e_idx] {
                match spec.evaluate_row(session.dataset(), r, UnseenLevelPolicy::Zero)? {
                    Some(mut vals) => {
                        for (c, v) in vals.iter_mut().enumerate().take(eq.param_len) {
                            if eq.omitted.get(c).copied().unwrap_or(false) {
                                *v = 0.0;
                            }
                        }
                        row_designs.push(vals);
                    }
                    None => continue 'row_loop,
                }
            }
        }
        valid_rows.push(r);
        for (e_idx, vals) in row_designs.into_iter().enumerate() {
            per_eq_designs[e_idx].extend(vals);
            per_eq_offsets[e_idx].push(row_offsets[e_idx]);
        }
    }

    let n_kept = valid_rows.len();
    let mut kept_mask = vec![false; n_total];
    for &r in &valid_rows {
        kept_mask[r] = true;
    }
    for (e_idx, eq) in model.equations.iter_mut().enumerate() {
        eq.design = Arc::new(std::mem::take(&mut per_eq_designs[e_idx]));
        eq.offset = Arc::new(std::mem::take(&mut per_eq_offsets[e_idx]));
    }
    model.kept_rows = Arc::new(valid_rows);
    model.kept_mask = kept_mask;
    model.weights = Arc::new(vec![1.0; n_kept]);
    model.n_eff = n_kept as f64;
    Ok(())
}

// =============================================================================================
// Evaluator execution engine
// =============================================================================================

struct MlEvalHandle<'a, 'b> {
    session: &'a mut StataSession,
    run: &'b mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
    model: MlModelState,
    samp_var: String,
    rid_var: String,
    tracker: Arc<Tracker>,
    tiles: Arc<Vec<Option<Tiles>>>,
    weight_var: Option<String>,
    lnf_name: String,
    theta_vars: Vec<String>,
    b_mat_name: String,
    g_name: String,
    h_name: String,
    g_vars: Vec<String>,
    n_total: usize,
    eval_calls: usize,
    lf_steps: EquationSteps,
    /// The predictors that an `lf` program got last.
    thetas: Option<Thetas>,
    /// The values of the observations in the last run of another program that has some.
    obs_values: Option<Vec<f64>>,
}

/// The linear predictors of all equations.
struct Thetas {
    /// The point, if there is one.
    b: Vec<f64>,
    by_equation: Vec<Vec<f64>>,
    /// The variables with them, where one was made for these rows.
    columns: Vec<Option<(SampleRows, Arc<ColumnData>)>>,
}

impl Thetas {
    fn new(b: &[f64], by_equation: Vec<Vec<f64>>) -> Self {
        let (b, columns) = (b.to_vec(), vec![None; by_equation.len()]);
        Self {
            b,
            by_equation,
            columns,
        }
    }

    fn are_at(&self, b: &[f64]) -> bool {
        let same = |(x, y): (&f64, &f64)| x.to_bits() == y.to_bits();
        self.b.len() == b.len() && self.b.iter().zip(b).all(same)
    }
}

impl<'a, 'b> MlEvalHandle<'a, 'b> {
    fn new(
        session: &'a mut StataSession,
        run: &'b mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
        model: MlModelState,
    ) -> Result<Self, SessionError> {
        let n_total = session.dataset().n_obs();
        if model.kept_rows.iter().any(|&r| r >= n_total) {
            return Err(SessionError::runtime(
                198,
                "ml estimation sample is out of range for current dataset",
            ));
        }
        let samp_var = session.allocate_tempvar();
        let mut samp_col = vec![StataNum::Finite(0.0); n_total];
        let rid_var = session.allocate_tempvar();
        let mut rid_col = vec![StataNum::Missing(StataMissing::Dot); n_total];
        for (pos, &r) in model.kept_rows.iter().enumerate() {
            samp_col[r] = StataNum::Finite(1.0);
            rid_col[r] = StataNum::Finite(pos as f64);
        }
        add_or_replace_num_var(session, &samp_var, StataStorageType::Byte, samp_col)?;
        add_or_replace_num_var(session, &rid_var, StataStorageType::Double, rid_col)?;

        let weight_var = if model.weight_spec.is_some() {
            let wv = session.allocate_tempvar();
            let mut w_col = vec![StataNum::Finite(0.0); n_total];
            for (&r, &w) in model.kept_rows.iter().zip(&*model.weights) {
                w_col[r] = StataNum::Finite(w);
            }
            add_or_replace_num_var(session, &wv, StataStorageType::Double, w_col)?;
            Some(wv)
        } else {
            None
        };

        let lnf_name = if model.method.is_obs_level() {
            let v = session.allocate_tempvar();
            add_or_replace_num_var(
                session,
                &v,
                StataStorageType::Double,
                vec![StataNum::Missing(StataMissing::Dot); n_total],
            )?;
            v
        } else {
            session.allocate_tempname()
        };

        let mut theta_vars = Vec::new();
        if model.method.is_lf_simple() {
            for _ in 0..model.equations.len() {
                let tv = session.allocate_tempvar();
                add_or_replace_num_var(
                    session,
                    &tv,
                    StataStorageType::Double,
                    vec![StataNum::Missing(StataMissing::Dot); n_total],
                )?;
                theta_vars.push(tv);
            }
        }

        let mut g_vars = Vec::new();
        if model.method.sets_scores() || model.scores_beside_g {
            for _ in 0..model.equations.len() {
                let gv = session.allocate_tempvar();
                add_or_replace_num_var(
                    session,
                    &gv,
                    StataStorageType::Double,
                    vec![StataNum::Missing(StataMissing::Dot); n_total],
                )?;
                g_vars.push(gv);
            }
        }

        let b_mat_name = session.allocate_tempname();
        let g_name = session.allocate_tempname();
        let h_name = session.allocate_tempname();

        // Populate Stata `$ML_*` globals.
        session.set_global_macro("ML_samp", samp_var.clone());
        session.set_global_macro("ML_k", model.equations.len().to_string());
        session.set_global_macro("ML_n", format!("{}", model.n_eff));
        session.set_global_macro("ML_b", b_mat_name.clone());
        session.set_global_macro("ML_ic", "0".to_string());
        if let Some(wv) = &weight_var {
            session.set_global_macro("ML_w", wv.clone());
        } else {
            session.set_global_macro("ML_w", "1".to_string());
        }
        if let Some(ws) = &model.weight_spec {
            session.set_global_macro("ML_wtyp", ws.kind.stata_name().to_string());
        } else {
            session.remove_global_macro("ML_wtyp");
        }
        for (idx, dv) in model.all_depvars.iter().enumerate() {
            session.set_global_macro(format!("ML_y{}", idx + 1), dv.clone());
        }
        for (idx, eq) in model.equations.iter().enumerate() {
            session.set_global_macro(format!("ML_eq{}", idx + 1), eq.eq_name.clone());
        }

        let threads = session.processors();
        let tiles_of = |eq: &MlEquation| Tiles::of(&eq.design, eq.param_len, threads);
        let tiles = Arc::new(model.equations.iter().map(tiles_of).collect::<Vec<_>>());
        let rows = SampleRows::new(Arc::clone(&model.kept_rows));
        let tracker = Arc::new(Tracker::new(rid_var.clone(), rows));
        // Push active evaluator context for `mleval` / `mlsum` / `mlvecsum` / `mlmatsum`.
        let k_eq = model.equations.len();
        // With one equation the same predictor is wanted twice for the moves of `lf0` only.
        let is_kept = k_eq > 1 || model.method == MlMethod::Lf0;
        session.ml_store_mut().eval_ctx = Some(Arc::new(MlActiveEval {
            equations: Arc::new(model.equations.clone()),
            tiles: Arc::clone(&tiles),
            moves: vec![0.0; k_eq],
            tracker: Arc::clone(&tracker),
            weights: Arc::clone(&model.weights),
            bases: Bases::new(if is_kept { k_eq } else { 0 }),
        }));

        Ok(Self {
            session,
            run,
            model,
            samp_var,
            rid_var,
            tracker,
            tiles,
            weight_var,
            lnf_name,
            theta_vars,
            b_mat_name,
            g_name,
            h_name,
            g_vars,
            n_total,
            eval_calls: 0,
            lf_steps: EquationSteps::default(),
            thetas: None,
            obs_values: None,
        })
    }

    /// Synchronize `model.kept_rows`, `n_total`, and `eval_ctx` in case the evaluator sorted or
    /// reordered observations during execution.
    fn sync_row_order(&mut self) -> Result<(), SessionError> {
        let live = self.tracker.now(self.session)?;
        self.n_total = self.session.dataset().n_obs();
        if live.is(self.tracker.last()) {
            return Ok(());
        }
        self.model.kept_rows = Arc::clone(live.rows());
        self.tracker = Arc::new(self.tracker.moved_to(live));
        if let Some(ctx) = self.session.ml_store_mut().eval_ctx.as_mut() {
            Arc::make_mut(ctx).tracker = Arc::clone(&self.tracker);
        }
        Ok(())
    }

    fn cleanup(&mut self) {
        self.session.ml_store_mut().eval_ctx = None;
        let _ = self.session.dataset_mut().remove_variable(&self.samp_var);
        let _ = self.session.dataset_mut().remove_variable(&self.rid_var);
        if let Some(wv) = &self.weight_var {
            let _ = self.session.dataset_mut().remove_variable(wv);
        }
        if self.model.method.is_obs_level() {
            let _ = self.session.dataset_mut().remove_variable(&self.lnf_name);
        } else {
            self.session.remove_scalar(&self.lnf_name);
        }
        for tv in &self.theta_vars {
            let _ = self.session.dataset_mut().remove_variable(tv);
        }
        for gv in &self.g_vars {
            let _ = self.session.dataset_mut().remove_variable(gv);
        }
        self.session.remove_matrix(&self.b_mat_name);
        self.session.remove_matrix(&self.g_name);
        self.session.remove_matrix(&self.h_name);
    }

    /// Compute linear predictors `theta[eq][obs]` for parameter vector `b`.
    fn compute_thetas(&self, b: &[f64]) -> Vec<Vec<f64>> {
        let threads = self.session.processors();
        let of = |(eq, tiles): (&MlEquation, &Option<Tiles>)| {
            let linear = Linear {
                design: &eq.design,
                tiles: tiles.as_ref(),
                offset: &eq.offset,
                b: &b[eq.param_start..eq.param_start + eq.param_len],
            };
            linear.values(threads)
        };
        self.model
            .equations
            .iter()
            .zip(&*self.tiles)
            .map(of)
            .collect()
    }

    /// The predictors at `b`: those of the last run if it was there.
    fn thetas_at(&mut self, b: &[f64]) -> Thetas {
        (self.thetas.take())
            .filter(|last| last.are_at(b))
            .unwrap_or_else(|| Thetas::new(b, self.compute_thetas(b)))
    }

    /// Invoke an `lf` evaluator with the linear predictors `thetas`, each moved by a number,
    /// returning per-observation `lnf_i` (`n_kept`) or `None` if any kept observation is missing.
    fn invoke_lf(
        &mut self,
        thetas: &mut Thetas,
        by: &[f64],
    ) -> Result<Option<Vec<f64>>, SessionError> {
        self.eval_calls += 1;
        self.sync_row_order()?;
        let rows = self.tracker.last().clone();
        let is_double = |session: &StataSession, name: &str| {
            let var = session.dataset().variable(name);
            var.is_some_and(|var| var.storage_type() == StataStorageType::Double)
        };
        // Write theta tempvars on kept rows.
        for (eq_idx, tv) in self.theta_vars.iter().enumerate() {
            let (theta, by) = (&thetas.by_equation[eq_idx], by[eq_idx]);
            if !is_double(self.session, tv) {
                // The program changed the variable, which keeps its type then.
                let mut col = vec![StataNum::Missing(StataMissing::Dot); self.n_total];
                for (&r, &value) in rows.rows().iter().zip(theta) {
                    if (value + by).is_finite() {
                        col[r] = StataNum::Finite(value + by);
                    }
                }
                replace_num_var(self.session, tv, col)?;
                continue;
            }
            let moved = |start: usize, out: &mut [f64]| {
                for (out, value) in out.iter_mut().zip(&theta[start..]) {
                    *out = value + by;
                }
            };
            if by != 0.0 || self.theta_vars.len() == 1 {
                set_double(self.session, tv, &rows, 1, moved)?;
                continue;
            }
            // While another equation moves, the program gets the same variable every time.
            let known = &mut thetas.columns[eq_idx];
            let column = match known {
                Some((of, column)) if of.is(&rows) && column.len() == self.n_total => column,
                _ => {
                    let threads = self.session.processors();
                    let column = rows::double_column(self.n_total, &rows, threads, 1, moved);
                    &mut known.insert((rows.clone(), Arc::new(column))).1
                }
            };
            set_column(self.session, tv, Arc::clone(column))?;
        }
        self.reset_lnf()?;

        let cmd = format!(
            "{} {} {}",
            self.model.program,
            self.lnf_name,
            self.theta_vars.join(" ")
        );
        self.run_program(&cmd)?;
        Ok(self.read_lnf())
    }

    /// Resets the variable `lnf` to missing.
    fn reset_lnf(&mut self) -> Result<(), SessionError> {
        let var = self.session.dataset().variable(&self.lnf_name);
        if var.is_some_and(|var| var.storage_type() == StataStorageType::Double) {
            let none = SampleRows::new(Arc::default());
            return set_double(self.session, &self.lnf_name, &none, 1, |_, _| {});
        }
        let missing = vec![StataNum::Missing(StataMissing::Dot); self.n_total];
        replace_num_var(self.session, &self.lnf_name, missing)
    }

    /// Runs the user's program, which may sort the data.
    fn run_program(&mut self, cmd: &str) -> Result<(), SessionError> {
        let prev_out = self.session.output_enabled();
        if !self.model.trace {
            self.session.set_output_enabled(false);
        }
        let call_res = (self.run)(self.session, cmd);
        self.session.set_output_enabled(prev_out);
        call_res?;
        self.sync_row_order()
    }

    /// The variable `lnf` in the sample, unless a value is missing.
    fn read_lnf(&self) -> Option<Vec<f64>> {
        self.read_var(&self.lnf_name)
    }

    fn read_var(&self, name: &str) -> Option<Vec<f64>> {
        let var = self.session.dataset().variable(name)?;
        let threads = self.session.processors();
        self.tracker.last().read(var.data(), threads)
    }

    /// Whether the derivatives are those by the equations, see [`Self::eval_lf`].
    const fn by_equation(&self) -> bool {
        matches!(self.model.method, MlMethod::Lf | MlMethod::Lf0)
    }

    /// The values of the observations with the equations `thetas` moved: `lf` gets them as variables,
    /// an `lf0` program sees the move in what `mleval` returns, but not in its `b`.
    fn eval_moved(
        &mut self,
        b: &[f64],
        thetas: &mut Thetas,
        by: &[f64],
    ) -> Result<Option<Vec<f64>>, SessionError> {
        if self.model.method.is_lf_simple() {
            return self.invoke_lf(thetas, by);
        }
        let set = |handle: &mut Self, by: Vec<f64>| {
            if let Some(ctx) = handle.session.ml_store_mut().eval_ctx.as_mut() {
                Arc::make_mut(ctx).moves = by;
            }
        };
        set(self, by.to_vec());
        let values = self.eval_obs_values_general(b);
        set(self, vec![0.0; by.len()]);
        values
    }

    /// Evaluate `lf` or `lf0` model at `b`. The derivatives are those by the equations, see
    /// [`EquationSteps`], times the regressors.
    fn eval_lf(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, SessionError> {
        let mut out = EvalOutput {
            value: None,
            grad: None,
            hess: None,
            scores: None,
            opg: None,
        };
        let Some(lnf0) = self.eval_obs_values(b)? else {
            return Ok(out);
        };
        let weights = Arc::clone(&self.model.weights);
        let total = |lnf: &[f64]| {
            let mut sum = QuadSum::default();
            for (&l, &w) in lnf.iter().zip(&*weights) {
                sum.add(w * l);
            }
            sum.value()
        };
        out.value = Some(total(&lnf0));
        if todo == 0 {
            return Ok(out);
        }
        let n_eff: f64 = weights.iter().sum();
        let mut thetas = self.thetas_at(b);
        let means: Vec<f64> = (thetas.by_equation.iter())
            .map(|t| total(t) / n_eff)
            .collect();
        let mut steps = std::mem::take(&mut self.lf_steps);
        let run = |by: &[f64]| self.eval_moved(b, &mut thetas, by);
        let found = steps.derivatives(&means, &lnf0, todo >= 2, run, total);
        self.lf_steps = steps;
        self.thetas = Some(thetas);
        let found = found.map_err(|stop| match stop {
            Stop::Eval(e) => e,
            Stop::Flat => SessionError::runtime(430, NO_DERIVATIVES),
        })?;
        if found.gap {
            out.value = None;
        }

        let n_kept = lnf0.len();
        let k_total = self.model.stripes.len();
        let mut scores = vec![0.0; n_kept * k_total];
        let mut grad = vec![0.0; k_total];
        for (eq, slopes) in self.model.equations.iter().zip(&found.slopes) {
            let of_equation = eq.param_start..eq.param_start + eq.param_len;
            let grad = &mut grad[of_equation.clone()];
            let rows = slopes.iter().zip(&*weights);
            let rows = rows.zip(eq.design.chunks_exact(eq.param_len));
            for (((slope, w), x), scores) in rows.zip(scores.chunks_exact_mut(k_total)) {
                let scores = &mut scores[of_equation.clone()];
                for ((x, score), sum) in x.iter().zip(scores).zip(&mut *grad) {
                    *score = slope * x;
                    *sum += w * *score;
                }
            }
        }
        out.grad = Some(grad);
        if !found.gap {
            out.opg = Some(self.compute_opg(&scores, n_kept));
            out.scores = Some((n_kept, scores));
        }
        if todo >= 2 {
            let mut hess = vec![0.0; k_total * k_total];
            for (e1, e2, curves) in &found.curves {
                let (eq1, eq2) = (&self.model.equations[*e1], &self.model.equations[*e2]);
                let first = eq1.param_start * k_total + eq2.param_start;
                Products {
                    rows: curves.len(),
                    x: Table::rows(&eq1.design, eq1.param_len),
                    f: |i: usize| weights[i] * curves[i],
                    y: Table::rows(&eq2.design, eq2.param_len),
                    cells: Cells::All,
                }
                .add_to(&mut hess[first..], k_total, self.session.processors());
            }
            for r in 0..k_total {
                for c in 0..r {
                    hess[c * k_total + r] = hess[r * k_total + c];
                }
            }
            out.hess = Some(hess);
        }
        Ok(out)
    }

    /// Evaluate `d0`/`d1`/`d2`/`lf0`/`lf1`/`lf2`/`gf0`/`gf1`/`gf2` evaluator at `b`.
    fn eval_general(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, SessionError> {
        self.eval_calls += 1;
        self.obs_values = None;
        let k_total = self.model.stripes.len();
        let n_kept = self.model.kept_rows.len();

        // Write `b` matrix (1 x k_total with exact stripes).
        let b_mat = StataMatrix::new(
            1,
            k_total,
            vec![(String::new(), "y1".to_string())],
            self.model.stripes.clone(),
            b.iter()
                .map(|&v| match v.is_finite() {
                    true => MatrixCell::Finite(v),
                    false => MatrixCell::Missing(StataMissing::Dot),
                })
                .collect(),
        );
        self.session.set_matrix(&self.b_mat_name, b_mat);

        // Initialize `lnf`, `g`, `H`.
        if self.model.method.is_obs_level() {
            self.reset_lnf()?;
        } else {
            self.session
                .set_scalar(&self.lnf_name, StataScalar::Missing(StataMissing::Dot));
        }

        // Initialize gradient & Hessian sentinels with missing cells (never finite zeros) so
        // evaluators that omit `g` or `H` are detected reliably by `ml check` and `eval_general`.
        // As in Stata a later run finds the gradient, or the scores, of the run before. `.z` tells a
        // `g` that no run has set from one that was set to missing.
        if self.session.matrix(&self.g_name).is_none() {
            let missing_g = StataMatrix::new(
                1,
                k_total,
                vec![(String::new(), "r1".to_string())],
                self.model.stripes.clone(),
                vec![MatrixCell::Missing(StataMissing::Z); k_total],
            );
            self.session.set_matrix(&self.g_name, missing_g);
        }

        let missing_h = StataMatrix::new(
            k_total,
            k_total,
            self.model.stripes.clone(),
            self.model.stripes.clone(),
            vec![MatrixCell::Missing(StataMissing::Dot); k_total * k_total],
        );
        self.session.set_matrix(&self.h_name, missing_h);

        self.sync_row_order()?;

        // `lf1` and `lf2` get the scores and `H`, the others `g`, `H` and the scores
        let method = self.model.method;
        let is_lf = matches!(method, MlMethod::Lf1 | MlMethod::Lf2);
        let scores_last = !is_lf && !self.g_vars.is_empty();
        let mut cmd = format!(
            "{} {todo} {} {}",
            self.model.program, self.b_mat_name, self.lnf_name
        );
        let (before, after) = self
            .g_vars
            .split_at(if is_lf { self.g_vars.len() } else { 0 });
        let g = (method.has_grad() && !is_lf).then_some(&self.g_name);
        let h = (method.has_hess() || scores_last).then_some(&self.h_name);
        for name in before.iter().chain(g).chain(h).chain(after) {
            cmd.push(' ');
            cmd.push_str(name);
        }

        self.run_program(&cmd)?;

        // Read scalar or summed observation-level log-likelihood.
        let value = if self.model.method.is_obs_level() {
            if self.session.dataset().variable(&self.lnf_name).is_none() {
                return Ok(EvalOutput {
                    value: None,
                    grad: None,
                    hess: None,
                    scores: None,
                    opg: None,
                });
            }
            self.obs_values = self.read_lnf();
            self.obs_values.as_ref().map(|values| {
                let mut sum = QuadSum::default();
                for (v, w) in values.iter().zip(&*self.model.weights) {
                    sum.add(w * v);
                }
                sum.value()
            })
        } else {
            match self.session.scalar(&self.lnf_name) {
                Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
                _ => None,
            }
        };

        // Read gradient and scores.
        let mut grad = None;
        let mut scores = None;
        if todo >= 1 && self.model.method.has_grad() {
            if !self.g_vars.is_empty() {
                let mut sc = vec![0.0; n_kept * k_total];
                let mut g = vec![0.0; k_total];
                let mut ok = true;
                for (eq_idx, gv) in self.g_vars.iter().enumerate() {
                    let Some(values) = self.read_var(gv) else {
                        ok = false;
                        break;
                    };
                    let eq = &self.model.equations[eq_idx];
                    let of_equation = eq.param_start..eq.param_start + eq.param_len;
                    let g = &mut g[of_equation.clone()];
                    let rows = values.iter().zip(&*self.model.weights);
                    let rows = rows.zip(eq.design.chunks_exact(eq.param_len));
                    for (((s_eq, wi), x), sc) in rows.zip(sc.chunks_exact_mut(k_total)) {
                        let sc = &mut sc[of_equation.clone()];
                        for ((x, sp), g) in x.iter().zip(sc).zip(&mut *g) {
                            *sp = s_eq * x;
                            *g += wi * *sp;
                        }
                    }
                }
                if ok {
                    grad = Some(g);
                    scores = Some((n_kept, sc));
                }
            }
            if self.model.method.sets_scores() {
                // the gradient is that of the scores
            } else if let Some(gm) = self.session.matrix(&self.g_name)
                && gm.values.len() == k_total
                && !(gm.values.iter()).all(|x| matches!(x, MatrixCell::Missing(StataMissing::Z)))
            {
                let number = |x: &MatrixCell| match x {
                    MatrixCell::Finite(v) => *v,
                    MatrixCell::Missing(_) => f64::NAN,
                };
                grad = Some(gm.values.iter().map(number).collect());
            } else {
                grad = None;
            }
        }
        if value.is_none() {
            return Ok(EvalOutput {
                value,
                grad,
                hess: None,
                scores: None,
                opg: None,
            });
        }

        // Read Hessian (if `d2`/`lf2`/`gf2`).
        let mut hess = None;
        if todo >= 2
            && self.model.method.has_hess()
            && let Some(hm) = self.session.matrix(&self.h_name)
            && hm.rows == k_total
            && hm.cols == k_total
        {
            let h_sign = if self.model.negh { -1.0 } else { 1.0 };
            let mut h = Vec::with_capacity(k_total * k_total);
            let mut ok = true;
            for cell in &hm.values {
                match cell {
                    MatrixCell::Finite(v) if v.is_finite() => h.push(h_sign * v),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                hess = Some(h);
            }
        }

        Ok(EvalOutput {
            value,
            grad,
            hess,
            scores,
            opg: None,
        })
    }

    /// Compute equation-level unweighted scores `s[eq][i] = d lnf_i / d theta_eq` at `b`
    /// (for `ml score` and `predict, scores`).
    fn compute_equation_scores(&mut self, b: &[f64]) -> Result<Vec<Vec<f64>>, SessionError> {
        let n_kept = self.model.kept_rows.len();
        let k_eq = self.model.equations.len();
        if self.model.method.is_lf_simple() {
            let still = vec![0.0; k_eq];
            let thetas = self.compute_thetas(b);
            let mut invoke_lf = |thetas: &[Vec<f64>]| {
                self.invoke_lf(&mut Thetas::new(&[], thetas.to_vec()), &still)
            };
            let Some(lnf0) = invoke_lf(&thetas)? else {
                return Err(SessionError::runtime(
                    1400,
                    "could not evaluate log-likelihood for scores",
                ));
            };
            let mut out = Vec::with_capacity(k_eq);
            for eq in 0..k_eq {
                let steps: Vec<f64> = thetas[eq]
                    .iter()
                    .map(|&t| 1e-5 * t.abs().max(1.0))
                    .collect();
                let mut th_p = thetas.clone();
                let mut th_m = thetas.clone();
                for i in 0..n_kept {
                    th_p[eq][i] += steps[i];
                    th_m[eq][i] -= steps[i];
                }
                let fp = invoke_lf(&th_p)?;
                let fm = invoke_lf(&th_m)?;
                let mut sc = vec![0.0; n_kept];
                for i in 0..n_kept {
                    let h = steps[i];
                    sc[i] = match (&fp, &fm) {
                        (Some(p), Some(m)) => (p[i] - m[i]) / (2.0 * h),
                        (Some(p), None) => (p[i] - lnf0[i]) / h,
                        (None, Some(m)) => (lnf0[i] - m[i]) / h,
                        (None, None) => f64::NAN,
                    };
                }
                out.push(sc);
            }
            return Ok(out);
        }

        // Call the evaluator with `todo = 1` and read `g_vars`.
        if !self.g_vars.is_empty() {
            let _ = self.eval_general(b, 1)?;
            let mut out = Vec::with_capacity(k_eq);
            for gv in &self.g_vars {
                let var = self
                    .session
                    .dataset()
                    .variable(gv)
                    .ok_or_else(|| SessionError::runtime(111, "score variable missing"))?;
                let mut sc = Vec::with_capacity(n_kept);
                for &r in &*self.model.kept_rows {
                    match var.data().get_num(r) {
                        Some(StataNum::Finite(v)) => sc.push(v),
                        _ => sc.push(f64::NAN),
                    }
                }
                out.push(sc);
            }
            return Ok(out);
        }

        // For `lf0`/`gf0`/`gf1`/`gf2`, perturb each equation's linear predictor directly via its
        // offset (`theta_eq[i] += ±h`), which gives exact `d lnf_i / d theta_eq` even with
        // `nocons` or zero covariates! If an evaluator reads `b` directly without `mleval` (so
        // offset has zero effect), fall back to `_cons` perturbation when present.
        if self.model.method.is_obs_level() {
            let v0 = self.eval_obs_values_general(b)?.ok_or_else(|| {
                SessionError::runtime(1400, "could not evaluate observation log-likelihood")
            })?;
            let thetas = self.compute_thetas(b);
            let mut out = Vec::with_capacity(k_eq);
            for (eq_idx, theta_eq) in thetas.iter().enumerate().take(k_eq) {
                let steps: Vec<f64> = theta_eq.iter().map(|&t| 1e-5 * t.abs().max(1.0)).collect();
                let orig_offset = Arc::clone(&self.model.equations[eq_idx].offset);

                let mut off_p = orig_offset.to_vec();
                let mut off_m = orig_offset.to_vec();
                for i in 0..n_kept {
                    off_p[i] += steps[i];
                    off_m[i] -= steps[i];
                }
                let set_offset = |handle: &mut Self, offset: Arc<Vec<f64>>| {
                    if let Some(ctx) = handle.session.ml_store_mut().eval_ctx.as_mut() {
                        let ctx = Arc::make_mut(ctx);
                        Arc::make_mut(&mut ctx.equations)[eq_idx].offset = offset;
                    }
                };
                set_offset(self, Arc::new(off_p));
                let vp = self.eval_obs_values_general(b)?;
                set_offset(self, Arc::new(off_m));
                let vm = self.eval_obs_values_general(b)?;
                set_offset(self, orig_offset);

                let offset_had_effect = match (&vp, &vm) {
                    (Some(p), Some(m)) => p.iter().zip(m).any(|(a, b)| (a - b).abs() > 0.0),
                    _ => true,
                };
                if offset_had_effect {
                    let mut sc = vec![0.0; n_kept];
                    for i in 0..n_kept {
                        let h = steps[i];
                        sc[i] = match (&vp, &vm) {
                            (Some(p), Some(m)) => (p[i] - m[i]) / (2.0 * h),
                            (Some(p), None) => (p[i] - v0[i]) / h,
                            (None, Some(m)) => (v0[i] - m[i]) / h,
                            (None, None) => f64::NAN,
                        };
                    }
                    out.push(sc);
                } else if let Some(scalar_idx) = if self.model.equations[eq_idx].is_freeparm
                    && self.model.equations[eq_idx].param_len == 1
                {
                    Some(self.model.equations[eq_idx].param_start)
                } else {
                    self.model.equations[eq_idx]
                        .col_names
                        .iter()
                        .position(|c| c == "_cons")
                        .map(|p| self.model.equations[eq_idx].param_start + p)
                } {
                    let h = 1e-5 * b[scalar_idx].abs().max(1.0);
                    let mut bp = b.to_vec();
                    let mut bm = b.to_vec();
                    bp[scalar_idx] += h;
                    bm[scalar_idx] -= h;
                    let vp2 = self.eval_obs_values_general(&bp)?;
                    let vm2 = self.eval_obs_values_general(&bm)?;
                    let mut sc = vec![0.0; n_kept];
                    for i in 0..n_kept {
                        sc[i] = match (&vp2, &vm2) {
                            (Some(p), Some(m)) => (p[i] - m[i]) / (2.0 * h),
                            (Some(p), None) => (p[i] - v0[i]) / h,
                            (None, Some(m)) => (v0[i] - m[i]) / h,
                            (None, None) => f64::NAN,
                        };
                    }
                    out.push(sc);
                } else {
                    out.push(vec![0.0; n_kept]);
                }
            }
            return Ok(out);
        }

        Err(SessionError::runtime(
            321,
            "scores not available for method d0/d1/d2",
        ))
    }

    fn eval_obs_values_general(&mut self, b: &[f64]) -> Result<Option<Vec<f64>>, SessionError> {
        if !self.model.method.is_obs_level() {
            return Ok(None);
        }
        self.eval_general(b, 0)?;
        Ok(self.obs_values.take())
    }
}

impl OptEvaluator<SessionError> for MlEvalHandle<'_, '_> {
    fn dim(&self) -> usize {
        self.model.stripes.len()
    }

    fn has_grad(&self) -> bool {
        self.by_equation() || self.model.method.has_grad()
    }

    fn has_hess(&self) -> bool {
        self.by_equation() || self.model.method.has_hess()
    }

    fn has_scores(&self) -> bool {
        self.model.method.is_obs_level() || !self.g_vars.is_empty()
    }

    fn eval_obs_values(&mut self, b: &[f64]) -> Result<Option<Vec<f64>>, SessionError> {
        if self.model.method.is_lf_simple() {
            let mut thetas = self.thetas_at(b);
            let still = vec![0.0; thetas.by_equation.len()];
            let values = self.invoke_lf(&mut thetas, &still);
            self.thetas = Some(thetas);
            values
        } else {
            self.eval_obs_values_general(b)
        }
    }

    fn compute_opg(&self, scores: &[f64], n_obs: usize) -> Vec<f64> {
        let k = self.dim();
        let mut opg = vec![0.0; k * k];
        let is_fw = self
            .model
            .weight_spec
            .as_ref()
            .is_some_and(|w| w.kind == WeightKind::Frequency);
        let has_weights = self.model.weight_spec.is_some();
        let weights = &*self.model.weights;
        let weight = |i: usize| match weights.get(i) {
            Some(&w) if is_fw => w,
            Some(&w) if has_weights => w * w,
            _ => 1.0,
        };
        Products {
            rows: n_obs,
            x: Table::rows(scores, k),
            f: weight,
            y: Table::rows(scores, k),
            cells: Cells::All,
        }
        .add_to(&mut opg, k, self.session.processors());
        opg
    }

    fn eval(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, SessionError> {
        if self.by_equation() {
            self.eval_lf(b, todo)
        } else {
            self.eval_general(b, todo)
        }
    }

    fn check_cancel(&self) -> Result<(), SessionError> {
        self.session.cancel_token().check()
    }
}

fn column_from_nums(storage: StataStorageType, data: &[StataNum]) -> ColumnData {
    match storage {
        StataStorageType::Byte => {
            ColumnData::Byte(data.iter().map(|n| n.to_packed_byte()).collect())
        }
        StataStorageType::Float => {
            ColumnData::Float(data.iter().map(|n| n.to_packed_float()).collect())
        }
        _ => ColumnData::Double(data.iter().map(|n| n.to_packed_double()).collect()),
    }
}

fn eval_expr_column(session: &StataSession, src: &str) -> Result<Vec<StataNum>, SessionError> {
    let expr = parse_expr(src)?;
    if let Some(col) = eval_numeric_bound(&expr, session) {
        return Ok(col);
    }
    let n = session.dataset().n_obs();
    let mut out = Vec::with_capacity(n);
    for r in 0..n {
        let val = eval_expr(&expr, session, Some(r))?;
        out.push(val.as_num()?);
    }
    Ok(out)
}

fn add_or_replace_num_var(
    session: &mut StataSession,
    name: &str,
    storage: StataStorageType,
    data: Vec<StataNum>,
) -> Result<(), SessionError> {
    let col = column_from_nums(storage, &data);
    if session.dataset().variable(name).is_some() {
        session.dataset_mut().replace_variable_data(name, col)
    } else {
        let var = StataVariable::new(name, col);
        session.dataset_mut().add_variable(var)
    }
}

fn replace_num_var(
    session: &mut StataSession,
    name: &str,
    data: Vec<StataNum>,
) -> Result<(), SessionError> {
    let storage = session
        .dataset()
        .variable(name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?
        .storage_type();
    let col = column_from_nums(storage, &data);
    session.dataset_mut().replace_variable_data(name, col)
}

// =============================================================================================
// `ml check`, `ml search`, `ml report`, `ml maximize`, `ml display`, `ml score`
// =============================================================================================

fn exec_ml_check(
    session: &mut StataSession,
    _tail: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    let Some(mut model) = session.ml_store().active.clone() else {
        return Err(SessionError::runtime(198, "no ml model defined"));
    };
    let ts_terms = collect_ml_ts_terms(&model);
    crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
        refresh_model_for_live_dataset(session, &mut model)?;
        let b0 = model.init_b.clone();
        let k = b0.len();
        let mut handle = MlEvalHandle::new(session, run, model.clone())?;
        let res = (|| -> Result<(), SessionError> {
            let out0 = handle.eval(&b0, 0)?;
            let Some(ll0) = out0.value else {
                return Err(SessionError::runtime(
                    1400,
                    "ml check: initial values not feasible",
                ));
            };
            // Check analytical gradient vs numerical if d1/d2/lf1/lf2/gf1/gf2.
            if !model.method.is_lf_simple() && model.method.has_grad() {
                let out1 = handle.eval(&b0, 1)?;
                let whole = |g: &Vec<f64>| g.iter().all(|x| x.is_finite());
                let Some(g_ana) = out1.grad.filter(whole) else {
                    return Err(SessionError::runtime(
                        111,
                        format!(
                            "{} did not issue an error, but it did not set the gradient vector",
                            model.program
                        ),
                    ));
                };
                let mut work = b0.clone();
                for j in 0..k {
                    let h = 1e-5 * b0[j].abs().max(1.0);
                    work[j] = b0[j] + h;
                    let fp = handle.eval(&work, 0)?.value;
                    work[j] = b0[j] - h;
                    let fm = handle.eval(&work, 0)?.value;
                    work[j] = b0[j];
                    if let (Some(p), Some(m)) = (fp, fm) {
                        let g_num = (p - m) / (2.0 * h);
                        let denom = g_num.abs().max(g_ana[j].abs()).max(1.0);
                        if (g_ana[j] - g_num).abs() / denom > 1e-3 {
                            return Err(SessionError::runtime(
                                198,
                                format!(
                                    "ml check: analytical gradient[{j}]={} differs from numerical {g_num}",
                                    g_ana[j]
                                ),
                            ));
                        }
                    }
                }
            }
            // Check analytical Hessian vs finite differences of gradient if d2/lf2/gf2.
            if !model.method.is_lf_simple() && model.method.has_hess() {
                let out2 = handle.eval(&b0, 2)?;
                let Some(h_ana) = out2.hess else {
                    return Err(SessionError::runtime(
                        111,
                        format!(
                            "{} did not issue an error, but it did not set the Hessian matrix",
                            model.program
                        ),
                    ));
                };
                if h_ana.len() != k * k {
                    return Err(SessionError::runtime(
                        111,
                        format!("{} returned malformed Hessian matrix", model.program),
                    ));
                }
                let mut work = b0.clone();
                for j in 0..k {
                    let h = 1e-5 * b0[j].abs().max(1.0);
                    work[j] = b0[j] + h;
                    let gp = handle.eval(&work, 1)?.grad;
                    work[j] = b0[j] - h;
                    let gm = handle.eval(&work, 1)?.grad;
                    work[j] = b0[j];
                    if let (Some(gp), Some(gm)) = (gp, gm) {
                        for i in 0..k {
                            let h_num = (gp[i] - gm[i]) / (2.0 * h);
                            let h_ij = h_ana[i * k + j];
                            let denom = h_num.abs().max(h_ij.abs()).max(1.0);
                            if (h_ij - h_num).abs() / denom > 1e-2 {
                                return Err(SessionError::runtime(
                                    198,
                                    format!(
                                        "ml check: analytical Hessian[{i},{j}]={h_ij} differs from numerical {h_num}"
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
            if handle.session.output_enabled() {
                handle.session.write_output_line(&format!(
                    "Test 1:  Calling {} to check if it computes log likelihood and",
                    model.program
                ));
                handle.session.write_output_line(&format!(
                    "         does not alter coefficient vector... Passed (ll = {ll0:.6})."
                ));
                handle.session.write_output_line(&format!(
                    "The feasible values are verified. {} PASSED all tests.",
                    model.program
                ));
            }
            Ok(())
        })();
        handle.cleanup();
        res
    })
}

fn no_feasible_values() -> SessionError {
    SessionError::runtime(491, "could not find feasible values")
}

/// Lower ends of the ranges `[lo, 3 lo)` that random starting values cycle through.
const SEARCH_RANGES: [f64; 6] = [1.0, 5.0, 10.0, 25.0, 100.0, 1000.0];

/// A starting point and its criterion.
type Trial = (Vec<f64>, f64);

fn try_start(handle: &mut MlEvalHandle, b: Vec<f64>) -> Result<Option<Trial>, SessionError> {
    Ok(handle.eval(&b, 0)?.value.map(|ll| (b, ll)))
}

/// Halves `b[range]`, or else doubles it, for as long as the criterion improves. For one of several
/// equations (`least = 1e-12`) half has to improve it by that much, and one that gets below 1e-8
/// tries the other sign and doubles that by the same limit.
fn rescale_start(
    handle: &mut MlEvalHandle,
    best: &mut Trial,
    range: std::ops::Range<usize>,
    least: f64,
) -> Result<bool, SessionError> {
    let mut scaled = |best: &mut Trial, factor: f64, least: f64| -> Result<bool, SessionError> {
        let mut b = best.0.clone();
        b[range.clone()].iter_mut().for_each(|x| *x *= factor);
        match try_start(handle, b)? {
            Some(new) if new.1 - best.1 > least * (best.1.abs() + 1.0) => *best = new,
            _ => return Ok(false),
        }
        Ok(true)
    };
    let mut improved = false;
    while scaled(best, 0.5, least)? {
        improved = true;
    }
    let tiny = least > 0.0 && best.0[range.clone()].iter().all(|x| x.abs() < 1e-8);
    if improved && !(tiny && scaled(best, -4.0, least)?) {
        return Ok(true);
    }
    let least = if improved { least } else { 0.0 };
    while scaled(best, 2.0, least)? {
        improved = true;
    }
    Ok(improved)
}

/// `ml search`, which `ml maximize` also runs first: better starting values than `b0`, or `None`
/// when no trial gives a criterion. Every trial sets the constants of all equations and leaves the
/// other coefficients; an equation without a constant gets the coefficients whose linear predictor
/// is closest to one. As decoded from the points at which Stata runs an evaluator: an
/// infeasible `b0` is replaced by a feasible trial, `repeat` random ones follow, and a start at zero
/// is left even for a worse one. Then all coefficients are rescaled together, and after that
/// equation by equation, these a second time if the first changed something. Without `rescale` the
/// start at zero stays, too.
fn improve_start(
    handle: &mut MlEvalHandle,
    b0: &[f64],
    repeat: usize,
    rescale: bool,
) -> Result<Option<Trial>, SessionError> {
    let mut shape: Vec<(usize, usize, f64)> = Vec::new();
    for (e, eq) in handle.model.equations.iter().enumerate() {
        let (start, k) = (eq.param_start, eq.param_len);
        if eq.is_freeparm || eq.col_names.last().is_some_and(|c| c == "_cons") {
            shape.push((start + k - 1, e, 1.0));
        } else if k > 0 {
            let (mut xx, mut x1) = (vec![0.0; k * k], vec![0.0; k]);
            for row in eq.design.chunks_exact(k) {
                for i in 0..k {
                    x1[i] += row[i];
                    (0..k).for_each(|j| xx[i * k + j] += row[i] * row[j]);
                }
            }
            let (inv, _) = sym_invsym_pivoted(&xx, k);
            for i in 0..k {
                let coef = (0..k).map(|j| inv[i * k + j] * x1[j]).sum();
                shape.push((start + i, e, coef));
            }
        }
    }
    let place = |value: &dyn Fn(usize) -> f64| {
        let mut b = b0.to_vec();
        shape
            .iter()
            .for_each(|&(j, e, coef)| b[j] = coef * value(e));
        b
    };
    let random = |trial: usize| {
        place(&|e| {
            let hash = (trial as u64 + 1).wrapping_mul(2_654_435_761)
                ^ (e as u64 + 1).wrapping_mul(40_503);
            SEARCH_RANGES[trial % 6] * (1.0 + (hash % 1000) as f64 / 500.0)
        })
    };

    // Both signs of four sizes, up to the first whose positive one is feasible: the better one of
    // these two, or else the last feasible trial
    let signs = |handle: &mut MlEvalHandle| -> Result<Option<Trial>, SessionError> {
        let mut found = None;
        for size in [0.5, 1.25, 2.5, 10.0] {
            let low = try_start(handle, place(&|_| -size))?;
            let high = try_start(handle, place(&|_| size))?;
            if let Some(high) = high {
                return Ok(Some(low.filter(|low| low.1 >= high.1).unwrap_or(high)));
            }
            found = low.or(found);
        }
        Ok(found)
    };

    let mut start = try_start(handle, b0.to_vec())?;
    if start.is_none() {
        start = signs(handle)?;
    }
    for t in 0..1000 {
        if start.is_some() {
            break;
        }
        start = try_start(handle, random(t))?;
    }
    let Some(mut best) = start else {
        return Ok(None);
    };
    for t in 0..repeat {
        if let Some(new) = try_start(handle, random(t))?.filter(|new| new.1 > best.1) {
            best = new;
        }
    }
    if rescale {
        if best.0.iter().all(|&x| x == 0.0) {
            let Some(new) = signs(handle)? else {
                return Ok(Some(best));
            };
            best = new;
        }
        rescale_start(handle, &mut best, 0..b0.len(), 0.0)?;
        let ranges: Vec<_> = (handle.model.equations.iter())
            .map(|eq| eq.param_start..eq.param_start + eq.param_len)
            .collect();
        let mut improved = ranges.len() > 1;
        for _ in 0..2 {
            if !std::mem::take(&mut improved) {
                break;
            }
            for range in &ranges {
                improved |= rescale_start(handle, &mut best, range.clone(), 1e-12)?;
            }
        }
    }
    Ok(Some(best))
}

fn exec_ml_search(
    session: &mut StataSession,
    tail: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    let Some(mut model) = session.ml_store().active.clone() else {
        return Err(SessionError::runtime(198, "no ml model defined"));
    };
    let ts_terms = collect_ml_ts_terms(&model);
    crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
        refresh_model_for_live_dataset(session, &mut model)?;
        let (_main_raw, opts_raw) = split_options(tail);
        let mut repeat = model.repeat;
        let mut restart = false;
        let mut norescale = false;
        for opt in parse_options(opts_raw)? {
            let n = opt.name.to_ascii_lowercase();
            if abbrev(&n, "repeat", 1) {
                if let Some(a) = opt.arg.as_deref() {
                    repeat = a
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| SessionError::syntax("repeat() invalid"))?;
                }
            } else if abbrev(&n, "restart", 4) && opt.arg.is_none() {
                restart = true;
            } else if abbrev(&n, "norescale", 6) && opt.arg.is_none() {
                norescale = true;
            } else if matches!(n.as_str(), "nolo" | "nolog" | "lo" | "log" | "trace") {
                // Display options.
            } else {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }

        let start = if restart {
            vec![0.0; model.stripes.len()]
        } else {
            model.init_b.clone()
        };
        let mut handle = MlEvalHandle::new(session, run, model.clone())?;
        let found = improve_start(&mut handle, &start, repeat, !norescale);
        handle.cleanup();
        let (found_b, ll) = found?.ok_or_else(no_feasible_values)?;
        model.init_b = found_b;
        model.init_set = true;
        if session.output_enabled() {
            session.write_output_line(&format!("initial:       {} = {:>10.5}", model.crittype, ll));
        }
        session.ml_store_mut().active = Some(model);
        Ok(())
    })
}

fn exec_ml_report(
    session: &mut StataSession,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    let Some(mut model) = session.ml_store().active.clone() else {
        return Err(SessionError::runtime(198, "no ml model defined"));
    };
    let ts_terms = collect_ml_ts_terms(&model);
    crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
        refresh_model_for_live_dataset(session, &mut model)?;
        let b0 = model.init_b.clone();
        let mut handle = MlEvalHandle::new(session, run, model.clone())?;
        let out = handle.eval(&b0, 1);
        handle.cleanup();
        let out = out?;
        if session.output_enabled() {
            match out.value {
                Some(v) => session.write_output_line(&format!("{} = {v:.8}", model.crittype)),
                None => {
                    session.write_output_line(&format!("{} = . (not feasible)", model.crittype))
                }
            }
        }
        Ok(())
    })
}

fn exec_ml_maximize(
    session: &mut StataSession,
    tail: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    let Some(mut model) = session.ml_store().active.clone() else {
        return Err(SessionError::runtime(198, "no ml model defined"));
    };
    // Preserve the stored active model's options so one-shot `ml maximize` overrides (like
    // `nooutput`, `iterate()`, `nolog`) do not leak into subsequent `ml maximize` calls.
    let saved_active_opts = model.clone();

    let (_main, opts_raw) = split_options(tail);
    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().map(str::trim);
        if abbrev(&n, "technique", 4) {
            model.schedule = TechniqueSchedule::parse(arg.unwrap_or("nr"))
                .map_err(|msg| SessionError::runtime(198, msg))?;
        } else if abbrev(&n, "difficult", 4) && opt.arg.is_none() {
            model.singular_h = SingularHMethod::Hybrid;
        } else if abbrev(&n, "iterate", 4) {
            model.max_iter = parse_iterate(arg)?;
        } else if abbrev(&n, "tolerance", 3) {
            model.ptol = parse_nonneg_f64(arg, "tolerance")?;
        } else if abbrev(&n, "ltolerance", 4) {
            model.ltol = parse_nonneg_f64(arg, "ltolerance")?;
        } else if abbrev(&n, "nrtolerance", 5) {
            model.nrtol = parse_nonneg_f64(arg, "nrtolerance")?;
        } else if abbrev(&n, "nonrtolerance", 6) && opt.arg.is_none() {
            model.ignore_nrtol = true;
        } else if abbrev(&n, "level", 1) && opt.arg.is_some() {
            model.level = parse_nonneg_f64(arg, "level")?;
        } else if abbrev(&n, "nooutput", 5) && opt.arg.is_none() {
            model.nooutput = true;
        } else if abbrev(&n, "noheader", 3) && opt.arg.is_none() {
            model.noheader = true;
        } else if n == "noclear" && opt.arg.is_none() {
            model.noclear = true;
        } else if n == "trace" && opt.arg.is_none() {
            model.trace = true;
        } else if abbrev(&n, "search", 3) {
            model.search_mode = arg.unwrap_or("on").to_ascii_lowercase();
        } else if abbrev(&n, "repeat", 1) && opt.arg.is_some() {
            model.repeat = arg
                .unwrap_or("10")
                .parse::<usize>()
                .map_err(|_| SessionError::syntax("repeat() invalid"))?;
        } else if n == "novce" && opt.arg.is_none() {
            model.novce = true;
        } else if n == "negh" && opt.arg.is_none() && !model.scores_beside_g {
            model.negh = true;
        } else if abbrev(&n, "score", 2) {
            let vars: Vec<String> = arg
                .unwrap_or("")
                .split_whitespace()
                .map(str::to_string)
                .collect();
            if !vars.is_empty() {
                model.score_vars = Some(vars);
            }
        } else if n == "nolo"
            || n == "nolog"
            || n == "lo"
            || n == "log"
            || n == "gradient"
            || n == "hessian"
            || n == "showstep"
            || n == "showtolerance"
            || abbrev(&n, "noskipline", 6)
            || abbrev(&n, "nofootnote", 6)
            || abbrev(&n, "nocnsreport", 6)
            || abbrev(&n, "noomitted", 6)
            || abbrev(&n, "noemptycells", 7)
            || abbrev(&n, "baselevels", 4)
            || abbrev(&n, "allbaselevels", 7)
            || abbrev(&n, "coeflegend", 5)
            || abbrev(&n, "showeqns", 6)
            || n == "vsquish"
            || n == "nolstretch"
            || n == "cformat"
            || n == "pformat"
            || n == "sformat"
            || abbrev(&n, "eform", 2)
            || matches!(
                n.as_str(),
                "hr" | "shr" | "irr" | "or" | "rrr" | "first" | "neq" | "plus"
            )
        {
            // Accepted display / log options.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let data_unchanged = model.score_vars.is_none();
    let ts_terms = collect_ml_ts_terms(&model);
    crate::dataset::ts_ops::with_ts_columns(session, data_unchanged, |session| {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
        exec_ml_maximize_inner(session, model, saved_active_opts, run)
    })
}

#[allow(clippy::too_many_lines)]
fn exec_ml_maximize_inner(
    session: &mut StataSession,
    mut model: MlModelState,
    saved_active_opts: MlModelState,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    refresh_model_for_live_dataset(session, &mut model)?;

    // Validate `score()` targets upfront before running optimization so existing variables fail
    // with `r(110)` instead of being overwritten.
    if let Some(ref svars) = model.score_vars {
        validate_score_vars(session, model.equations.len(), svars)?;
    }

    // Build linear constraints (combining explicit user `constraints()` and automatic zero rows
    // for omitted/collinear/base columns so omitted regressors stay fixed at 0).
    let k_total = model.stripes.len();
    let constraint_sys = if let Some(cns) = &mut model.cns_matrix {
        Some(constraint_system(cns)?)
    } else if model.omitted_params.is_empty() {
        None
    } else {
        let mut rows = vec![0.0; model.omitted_params.len() * (k_total + 1)];
        for (row, &j) in rows.chunks_mut(k_total + 1).zip(&model.omitted_params) {
            row[j] = 1.0;
        }
        let system = ConstraintSystem::from_cns_matrix(&rows, model.omitted_params.len(), k_total);
        Some(system.map_err(|msg| SessionError::runtime(198, msg))?)
    };

    let cfg = OptConfig {
        maximize: true,
        schedule: model.schedule.clone(),
        singular_h: model.singular_h,
        max_iter: model.max_iter,
        ptol: model.ptol,
        vtol: model.ltol,
        nrtol: model.nrtol,
        ignore_nrtol: model.ignore_nrtol,
        constraints: constraint_sys,
        sweeps: sweep_many_by_rows,
    };

    let mut b0 = model.init_b.clone();
    let mut handle = MlEvalHandle::new(session, run, model.clone())?;
    let opt_res: Result<OptResult, SessionError> = (|| {
        if model.search_mode != "off" && model.max_iter > 0 {
            let rescale = model.search_mode != "norescale";
            (b0, _) = improve_start(&mut handle, &b0, model.repeat, rescale)?
                .ok_or_else(no_feasible_values)?;
        }
        optimize_derivative(&mut handle, &b0, &cfg)
    })();

    // If `score()` was requested on `ml model` / `ml maximize`, compute equation scores now
    // while `handle` is still alive.
    let eval_calls = handle.eval_calls;
    let eq_scores_opt = match (&opt_res, &model.score_vars) {
        (Ok(res), Some(_)) if res.error_code == 0 => {
            Some(handle.compute_equation_scores(&res.params))
        }
        _ => None,
    };
    // Write `score()` variables if requested (using handle's synchronized live kept_rows) and
    // synchronize `model.kept_rows`/`kept_mask` so `e(sample)` reflects any evaluator-side sort.
    let live_kept_rows = Arc::clone(&handle.model.kept_rows);
    handle.cleanup();
    let n_post = session.dataset().n_obs();
    let mut live_kept_mask = vec![false; n_post];
    for &r in &*live_kept_rows {
        if r < n_post {
            live_kept_mask[r] = true;
        }
    }
    model.kept_rows = live_kept_rows.clone();
    model.kept_mask = live_kept_mask;

    let res = opt_res?;
    if res.error_code != 0 {
        return Err(SessionError::runtime(res.return_code, res.error_text));
    }

    if let (Some(svars), Some(eq_scores_res)) = (&model.score_vars, eq_scores_opt) {
        let eq_scores = eq_scores_res?;
        write_score_variables(session, &model, svars, &eq_scores, &live_kept_rows)?;
    }

    // Compute final VCE (`oim`, `opg`, `robust`, `cluster`).
    let (v_final, v_modelbased, rank, vcetype) = compute_ml_vce(&model, &res)?;

    // Build `e()` results matching StataNow/SE 19.5 `[R] ml` / `[R] maximize`.
    let n_obs = model.obs_override.map_or(model.n_eff, |o| o as f64);
    let k_eq = model.equations.len();
    let k_eq_model = model.waldtest.unwrap_or(1).unsigned_abs().min(k_eq);
    let k_dv = model.all_depvars.len();

    // Model Wald (or LR) test: there is none when the first equation has no covariates.
    let mut wald_idx = Vec::new();
    let testable = model.equations.first().is_some_and(|eq| eq.has_covariates);
    for eq in (model.equations.iter().take(k_eq_model)).filter(|_| testable) {
        for (c, cname) in eq.col_names.iter().enumerate() {
            if cname != "_cons" {
                wald_idx.push(eq.param_start + c);
            }
        }
    }
    let (chi2, df_m, p_val, chi2type, ll_0_opt, r2_p_opt) = match (&model.lf0, &model.vce) {
        (Some((k0, ll0)), VceSpec::Oim | VceSpec::Opg) => {
            let lr = 2.0 * (res.value - ll0);
            let df = rank.saturating_sub(*k0);
            let p = chi2_tail(df as f64, lr);
            let r2 = if ll0.abs() > 1e-15 {
                Some(1.0 - res.value / ll0)
            } else {
                None
            };
            (lr, df, p, "LR", Some(*ll0), r2)
        }
        _ => {
            let kept = free_beside_others(&v_final, k_total, &wald_idx);
            let (w, df) = wald_invsym(&res.params, &v_final, k_total, &kept);
            // Without constraints there is no test of a part, as with fewer clusters than coefficients
            let terms = wald_idx
                .iter()
                .filter(|j| !model.omitted_params.contains(j));
            let whole = model.cns_matrix.is_some() || df == terms.count();
            let w = if whole { w } else { f64::NAN };
            let p = chi2_tail(df as f64, w);
            (w, df, p, "Wald", model.lf0.map(|(_, l)| l), None)
        }
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_obs);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", k_eq as f64);
    put(&mut scalars, "k_eq_model", k_eq_model as f64);
    put(&mut scalars, "k_dv", k_dv as f64);
    put(&mut scalars, "df_m", df_m as f64);
    put(&mut scalars, "ll", res.value);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "rank", rank as f64);
    put(&mut scalars, "ic", res.iterations as f64);
    put(&mut scalars, "rc", 0.0);
    put(
        &mut scalars,
        "converged",
        if res.converged { 1.0 } else { 0.0 },
    );
    if let Some((_, g)) = &model.clusters {
        put(&mut scalars, "N_clust", *g as f64);
    }
    if let Some(ll0) = ll_0_opt {
        put(&mut scalars, "ll_0", ll0);
    }
    if let Some(r2) = r2_p_opt {
        put(&mut scalars, "r2_p", r2);
    }
    let k_auto = match model.cns_matrix {
        Some(_) => model.k_auto_cns,
        None => model.omitted_params.len(),
    };
    put(&mut scalars, "k_autoCns", k_auto as f64);

    let depvar_str = model.all_depvars.join(" ");
    let title_str = model
        .title
        .clone()
        .unwrap_or_else(|| "Maximum likelihood estimation".to_string());
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "ml"),
            ("cmdline", &model.cmdline),
            ("depvar", &depvar_str),
            ("title", &title_str),
            ("chi2type", chi2type),
            ("vce", model.vce.stata_name()),
            ("opt", "moptimize"),
            ("which", "max"),
            ("ml_method", model.method.as_str()),
            ("user", &model.program),
            ("technique", &model.schedule.text),
            ("singularHmethod", model.singular_h.as_str()),
            ("crittype", &model.crittype),
            ("properties", "b V"),
            ("predict", "ml_p"),
            ("deriv_useminbound", "off"),
        ],
    );
    if k_eq_model == 0 && chi2type == "Wald" {
        for name in ["chi2", "df_m", "p"] {
            scalars.remove(name);
        }
        macros.remove("chi2type");
    }
    if let Some(vt) = vcetype {
        macros.insert("vcetype".to_string(), vt.to_string());
    }
    if let Some(cv) = &model.cluster_var {
        macros.insert("clustvar".to_string(), cv.clone());
    }
    put_weight_macros(&mut macros, model.weight_spec.as_ref());

    // Extra matrices: `gradient` (1 x k), `ilog` (1 x 20), `V_modelbased`, `Cns`.
    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert(
        "gradient".to_string(),
        StataMatrix::new(
            1,
            k_total,
            vec![(String::new(), "r1".to_string())],
            model.stripes.clone(),
            res.grad
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        MatrixCell::Finite(v)
                    } else {
                        MatrixCell::Missing(StataMissing::Dot)
                    }
                })
                .collect(),
        ),
    );
    let mut ilog_cells = Vec::with_capacity(20);
    let start_ilog = res.ilog.len().saturating_sub(20);
    for &v in &res.ilog[start_ilog..] {
        ilog_cells.push(if v.is_finite() {
            MatrixCell::Finite(v)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        });
    }
    while ilog_cells.len() < 20 {
        ilog_cells.push(MatrixCell::Finite(0.0));
    }
    extra_matrices.insert(
        "ilog".to_string(),
        StataMatrix::new(
            1,
            20,
            vec![(String::new(), "r1".to_string())],
            (1..=20).map(|i| (String::new(), format!("c{i}"))).collect(),
            ilog_cells,
        ),
    );
    if let Some(v_mb) = v_modelbased {
        extra_matrices.insert(
            "V_modelbased".to_string(),
            StataMatrix::new(
                k_total,
                k_total,
                model.stripes.clone(),
                model.stripes.clone(),
                v_mb.into_iter().map(MatrixCell::Finite).collect(),
            ),
        );
    }
    if let Some(cns) = &model.cns_matrix {
        extra_matrices.insert("Cns".to_string(), cns.clone());
    }

    // Update model's stored `init_b` to converged parameters and snapshot into `last_posted`.
    // Keep one-shot `ml maximize` display/run options isolated from `active`.
    model.init_b = res.params.clone();
    model.init_set = true;
    model.eval_count += eval_calls;
    session.ml_store_mut().last_posted = Some(model.clone());
    if session.ml_store().active.is_some() {
        let mut updated_active = saved_active_opts;
        updated_active.init_b = res.params.clone();
        updated_active.init_set = true;
        updated_active.eval_count += eval_calls;
        updated_active.noclear = model.noclear;
        session.ml_store_mut().active = Some(updated_active);
    }

    let first_eq = model.equations.first();
    let est = EstimationResult {
        cmd: "ml".to_string(),
        depvar: depvar_str,
        title: title_str,
        stripes: model.stripes.clone(),
        b: res.params,
        v: v_final,
        scalars,
        macros,
        extra_matrices,
        esample: model.kept_mask.clone(),
        design: FittedDesignSpec {
            equation: first_eq.map_or_else(String::new, |e| e.eq_name.clone()),
            columns: first_eq.map_or_else(Vec::new, |e| e.expanded_cols.clone()),
            factor_levels: first_eq.map_or_else(BTreeMap::new, |e| e.factor_levels.clone()),
            include_constant: first_eq.is_some_and(|e| !e.nocons),
            aliases: None,
            alias_snapshot: None,
        },
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: Some(Box::new(model.clone())),
        anova_state: None,
    };

    est.publish_with_display(
        session,
        model.level,
        DisplayOptions {
            noheader: model.noheader || model.nooutput,
            notable: model.nooutput,
            eform: false,
        },
    )?;

    Ok(())
}

type VceOutcome = (Vec<f64>, Option<Vec<f64>>, usize, Option<&'static str>);

fn compute_ml_vce(model: &MlModelState, res: &OptResult) -> Result<VceOutcome, SessionError> {
    let k = model.stripes.len();
    if model.novce {
        return Ok((vec![0.0; k * k], None, 0, None));
    }
    match &model.vce {
        VceSpec::Oim | VceSpec::Eim | VceSpec::Unadjusted | VceSpec::Hac { .. } => {
            Ok((res.v_oim.clone(), None, res.rank_oim, None))
        }
        VceSpec::Opg => match &res.v_opg {
            Some(v) => Ok((v.clone(), None, res.rank_opg, Some("OPG"))),
            None => Err(SessionError::runtime(
                198,
                "vce(opg) requires observation-level evaluator (lf/gf)",
            )),
        },
        VceSpec::Robust => {
            let Some((n_obs, ref scores)) = res.scores else {
                return Err(SessionError::runtime(
                    198,
                    "vce(robust) requires observation-level evaluator (lf/gf)",
                ));
            };
            let is_fw = model
                .weight_spec
                .as_ref()
                .is_some_and(|w| w.kind == WeightKind::Frequency);
            let v_rob = sandwich_vce(
                &res.v_oim,
                k,
                scores,
                n_obs,
                Some(&model.weights),
                is_fw,
                None,
                model.n_eff,
            );
            let (_, rk) = opt_core::sym_invsym_pivoted(&v_rob, k, sweep_many_by_rows);
            Ok((v_rob, Some(res.v_oim.clone()), rk, Some("Robust")))
        }
        VceSpec::Cluster(_) => {
            let Some((n_obs, ref scores)) = res.scores else {
                return Err(SessionError::runtime(
                    198,
                    "vce(cluster) requires observation-level evaluator (lf/gf)",
                ));
            };
            let cl_ref = model.clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g));
            let v_cl = sandwich_vce(
                &res.v_oim,
                k,
                scores,
                n_obs,
                Some(&model.weights),
                false,
                cl_ref,
                model.n_eff,
            );
            let (_, rk) = opt_core::sym_invsym_pivoted(&v_cl, k, sweep_many_by_rows);
            Ok((v_cl, Some(res.v_oim.clone()), rk, Some("Robust")))
        }
    }
}

fn exec_ml_display(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let Some(est) = session.active_estimation().cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let (_main, opts_raw) = split_options(tail);
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    let mut noheader = false;
    let mut eform = false;
    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        if abbrev(&n, "level", 1) {
            level = parse_nonneg_f64(opt.arg.as_deref(), "level")?;
        } else if abbrev(&n, "noheader", 3) && opt.arg.is_none() {
            noheader = true;
        } else if abbrev(&n, "eform", 2)
            || matches!(n.as_str(), "or" | "hr" | "irr" | "rrr" | "shr")
        {
            eform = true;
        }
    }
    if session.output_enabled() {
        let mut lines = est.header_lines();
        if noheader {
            lines.retain(|line| !line.contains("Number of obs"));
        }
        lines.push(String::new());
        lines.extend(est.table_lines(session, level));
        for line in lines {
            session.write_output_line(&line);
        }
    }
    let _ = eform;
    Ok(())
}

fn exec_ml_score(
    session: &mut StataSession,
    tail: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    let is_ml_active = session.e_returns().get_macro("cmd") == Some("ml")
        || session.e_returns().get_macro("predict") == Some("ml_p");
    if !is_ml_active {
        return Err(SessionError::runtime(
            301,
            "last estimates not found or not from ml",
        ));
    }
    let Some(mut model) = session
        .active_estimation()
        .and_then(|est| est.ml_model.as_deref())
        .cloned()
    else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let Some(b_mat) = session.e_returns().get_matrix("b").cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    if b_mat.values.len() != model.stripes.len() {
        return Err(SessionError::runtime(
            503,
            format!(
                "e(b) dimension ({}) does not match ml model ({})",
                b_mat.values.len(),
                model.stripes.len()
            ),
        ));
    }
    let b: Vec<f64> = b_mat
        .values
        .iter()
        .map(|c| match c {
            MatrixCell::Finite(v) => *v,
            MatrixCell::Missing(_) => 0.0,
        })
        .collect();
    let (main_raw, opts_raw) = split_options(tail);
    let mut eq_filter: Option<usize> = None;
    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        if abbrev(&n, "equation", 2) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            eq_filter = Some(resolve_eq_index(&model, arg)?);
        } else if abbrev(&n, "missing", 4) && opt.arg.is_none() {
            // Accepted option.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let (storage, newvars) = parse_score_newvars(varlist_raw.trim(), &model, eq_filter)?;
    let indices: Vec<usize> = match eq_filter {
        Some(idx) => vec![idx],
        None => (0..model.equations.len()).collect(),
    };
    if newvars.len() != indices.len() {
        return Err(SessionError::runtime(
            102,
            format!(
                "expected {} score variable(s), got {}",
                indices.len(),
                newvars.len()
            ),
        ));
    }
    // Validate target score variable names upfront before invoking the evaluator.
    let mut seen_new = std::collections::HashSet::with_capacity(newvars.len());
    for vname in &newvars {
        if !is_valid_stata_name_syntax(vname) {
            return Err(SessionError::runtime(
                198,
                format!("invalid variable name {vname}"),
            ));
        }
        if !seen_new.insert(vname.as_str()) || session.dataset().variable(vname).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {vname} already defined"),
            ));
        }
    }

    // Evaluate against the CURRENT live dataset rows (never stale cached row indices).
    let ts_terms = collect_ml_ts_terms(&model);
    crate::dataset::ts_ops::with_ts_columns(session, false, |session| {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
        let target_rows = resolve_predict_rows(session, if_expr, in_range, None)?;
        refresh_model_for_score_rows(session, &mut model, &target_rows)?;

        let n_total = session.dataset().n_obs();
        if model.kept_rows.is_empty() {
            for vname in &newvars {
                let col = vec![StataNum::Missing(StataMissing::Dot); n_total];
                let var = StataVariable::new(vname, column_from_nums(storage, &col));
                session.dataset_mut().add_variable(var)?;
            }
            return Ok(());
        }

        let mut handle = MlEvalHandle::new(session, run, model.clone())?;
        let eq_scores = handle.compute_equation_scores(&b);
        let live_kept_rows = Arc::clone(&handle.model.kept_rows);
        handle.cleanup();
        let eq_scores = eq_scores?;

        let n_total = session.dataset().n_obs();
        for (vname, eq_idx) in newvars.iter().zip(indices) {
            let mut col = vec![StataNum::Missing(StataMissing::Dot); n_total];
            for (pos, &r) in live_kept_rows.iter().enumerate() {
                if r < n_total {
                    let v = eq_scores[eq_idx][pos];
                    if v.is_finite() {
                        col[r] = StataNum::Finite(v);
                    }
                }
            }
            let var = StataVariable::new(vname, column_from_nums(storage, &col));
            session.dataset_mut().add_variable(var)?;
        }
        Ok(())
    })
}

fn write_score_variables(
    session: &mut StataSession,
    model: &MlModelState,
    svars: &[String],
    eq_scores: &[Vec<f64>],
    kept_rows: &[usize],
) -> Result<(), SessionError> {
    let expanded = validate_score_vars(session, model.equations.len(), svars)?;
    let n_total = session.dataset().n_obs();
    for (eq_idx, vname) in expanded.iter().enumerate() {
        let mut col = vec![StataNum::Missing(StataMissing::Dot); n_total];
        for (pos, &r) in kept_rows.iter().enumerate() {
            if r < n_total {
                let v = eq_scores[eq_idx][pos];
                if v.is_finite() {
                    col[r] = StataNum::Finite(v);
                }
            }
        }
        let var = StataVariable::new(vname, column_from_nums(StataStorageType::Double, &col));
        session.dataset_mut().add_variable(var)?;
    }
    Ok(())
}

fn parse_score_newvars(
    raw: &str,
    model: &MlModelState,
    eq_filter: Option<usize>,
) -> Result<(StataStorageType, Vec<String>), SessionError> {
    let mut toks: Vec<&str> = raw.split_whitespace().collect();
    if toks.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let storage = match toks[0].to_ascii_lowercase().as_str() {
        "double" => {
            toks.remove(0);
            StataStorageType::Double
        }
        "float" => {
            toks.remove(0);
            StataStorageType::Float
        }
        _ => StataStorageType::Float,
    };
    let n_needed = if eq_filter.is_some() {
        1
    } else {
        model.equations.len()
    };
    let names = if toks.len() == 1 && toks[0].ends_with('*') {
        let prefix = toks[0].trim_end_matches('*');
        (1..=n_needed).map(|i| format!("{prefix}{i}")).collect()
    } else {
        toks.into_iter().map(str::to_string).collect()
    };
    Ok((storage, names))
}

fn resolve_eq_index(model: &MlModelState, spec: &str) -> Result<usize, SessionError> {
    let s = spec.trim();
    if let Some(num_str) = s.strip_prefix('#') {
        let idx: usize = num_str
            .parse::<usize>()
            .map_err(|_| SessionError::runtime(198, format!("equation {s} invalid")))?;
        if idx == 0 || idx > model.equations.len() {
            return Err(SessionError::runtime(
                303,
                format!("equation {s} not found"),
            ));
        }
        return Ok(idx - 1);
    }
    model
        .equations
        .iter()
        .position(|e| {
            e.eq_name == s
                || e.eq_name != "/" && Some(e.eq_name.as_str()) == s.strip_prefix('/')
                || (e.is_freeparm
                    && (s.strip_prefix('/') == e.col_names.first().map(String::as_str)
                        || Some(s) == e.col_names.first().map(String::as_str)))
        })
        .ok_or_else(|| SessionError::runtime(303, format!("equation {s} not found")))
}

fn resolve_predict_rows(
    session: &StataSession,
    if_expr: Option<String>,
    in_range: Option<crate::commands::InRange>,
    default_mask: Option<&[bool]>,
) -> Result<Vec<usize>, SessionError> {
    let n = session.dataset().n_obs();
    let mut rows = Vec::new();
    let (lo, hi) = match in_range {
        Some(r) => {
            let range = r.resolve(n)?;
            (*range.start(), (*range.end() + 1).min(n))
        }
        None => (0, n),
    };
    let if_col = match if_expr {
        Some(expr) => Some(eval_expr_column(session, &expr)?),
        None => None,
    };
    for r in lo..hi {
        if let Some(mask) = default_mask
            && !mask.get(r).copied().unwrap_or(false)
        {
            continue;
        }
        if let Some(ref col) = if_col {
            match col.get(r) {
                Some(StataNum::Finite(v)) if *v != 0.0 => {}
                _ => continue,
            }
        }
        rows.push(r);
    }
    Ok(rows)
}

// =============================================================================================
// Postestimation `predict` (`e(predict) == "ml_p"`)
// =============================================================================================

/// Execute `predict [type] newvarlist [if] [in] [, xb stdp scores equation(...) nooffset]` after `ml`.
pub fn predict_ml(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let Some(model) = est.ml_model.as_deref().cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let (main_raw, opts_raw) = split_options(rest);
    let mut want_scores = false;
    let mut want_stdp = false;
    let mut nooffset = false;
    let mut eq_spec: Option<String> = None;

    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        if abbrev(&n, "scores", 2) && opt.arg.is_none() {
            want_scores = true;
        } else if n == "xb" && opt.arg.is_none() {
            want_scores = false;
            want_stdp = false;
        } else if n == "stdp" && opt.arg.is_none() {
            want_stdp = true;
        } else if abbrev(&n, "nooffset", 5) && opt.arg.is_none() {
            nooffset = true;
        } else if abbrev(&n, "equation", 2) {
            eq_spec = opt.arg.map(|s| s.trim().to_string());
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    if want_scores {
        // Delegate to `ml score` via `session.run_script`.
        let mut runner = |s: &mut StataSession, stmt: &str| -> Result<(), SessionError> {
            s.run_script(stmt)?;
            Ok(())
        };
        let eq_opt = eq_spec
            .as_deref()
            .map(|e| format!(", equation({e})"))
            .unwrap_or_default();
        return exec_ml_score(session, &format!("{main_raw}{eq_opt}"), &mut runner);
    }

    let (head, if_expr, in_range) = extract_if_in(main_raw)?;
    let (storage, newvars) = parse_score_newvars(head.trim(), &model, Some(0))?;
    if newvars.len() != 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let vname = &newvars[0];
    if session.dataset().variable(vname).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("variable {vname} already defined"),
        ));
    }

    let eq_idx = match eq_spec.as_deref() {
        Some(s) => resolve_eq_index(&model, s)?,
        None => 0,
    };
    let ts_terms = collect_ml_ts_terms(&model);
    crate::dataset::ts_ops::with_ts_columns(session, false, |session| {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
        let eq = &model.equations[eq_idx];
        let target_rows = resolve_predict_rows(session, if_expr, in_range, None)?;
        let n_total = session.dataset().n_obs();
        let k_total = est.b.len();
        if eq.param_start + eq.param_len > k_total || est.v.len() < k_total * k_total {
            return Err(SessionError::runtime(
                503,
                "stored ml model dimensions do not match active e(b)/e(V)",
            ));
        }
        let b_eq = &est.b[eq.param_start..eq.param_start + eq.param_len];

        let eq_design = FittedDesignSpec {
            equation: eq.eq_name.clone(),
            columns: eq.expanded_cols.clone(),
            factor_levels: eq.factor_levels.clone(),
            include_constant: !eq.nocons,
            aliases: None,
            alias_snapshot: None,
        };
        let mut out = vec![StataNum::Missing(StataMissing::Dot); n_total];
        for &r in &target_rows {
            let x_row = if eq.is_freeparm {
                vec![1.0]
            } else {
                match eq_design.evaluate_row(session.dataset(), r, UnseenLevelPolicy::Zero)? {
                    Some(row_vals) => row_vals,
                    None => continue,
                }
            };
            let val = if want_stdp {
                let mut quad = 0.0;
                for a in 0..eq.param_len {
                    let pa = eq.param_start + a;
                    for c in 0..eq.param_len {
                        let pc = eq.param_start + c;
                        quad += x_row[a] * est.v[pa * k_total + pc] * x_row[c];
                    }
                }
                if quad >= 0.0 && quad.is_finite() {
                    quad.sqrt()
                } else {
                    f64::NAN
                }
            } else {
                let mut xb: f64 = x_row.iter().zip(b_eq).map(|(x, b)| x * b).sum();
                if !nooffset {
                    if let Some(off) = &eq.offset_var {
                        if let Some(StataNum::Finite(o)) = session
                            .dataset()
                            .variable(off)
                            .and_then(|v| v.data().get_num(r))
                        {
                            xb += o;
                        } else {
                            xb = f64::NAN;
                        }
                    } else if let Some(exp) = &eq.exposure_var {
                        if let Some(StataNum::Finite(e)) = session
                            .dataset()
                            .variable(exp)
                            .and_then(|v| v.data().get_num(r))
                            && e > 0.0
                        {
                            xb += e.ln();
                        } else {
                            xb = f64::NAN;
                        }
                    }
                }
                xb
            };
            if val.is_finite() {
                out[r] = StataNum::Finite(if storage == StataStorageType::Float {
                    f64::from(val as f32)
                } else {
                    val
                });
            }
        }

        session
            .dataset_mut()
            .add_variable(StataVariable::new(vname, column_from_nums(storage, &out)))
    })
}

// =============================================================================================
// Evaluator helper commands: `mleval`, `mlsum`, `mlvecsum`, `mlmatsum`, `mlmatbysum`
// =============================================================================================

/// `mleval newvar = b [, eq(#) scalar]`
pub fn exec_mleval(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some(ctx) = session.ml_store().eval_ctx.clone() else {
        return Err(SessionError::runtime(
            198,
            "mleval requires an active ml evaluator",
        ));
    };
    let (main_raw, opts_raw) = split_options(rest);
    let mut eq_num = 1usize;
    let mut want_scalar = false;
    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        if n == "eq" {
            let s = opt.arg.as_deref().unwrap_or("").trim();
            eq_num = s
                .parse::<usize>()
                .ok()
                .filter(|&v| v >= 1 && v <= ctx.equations.len())
                .ok_or_else(|| SessionError::runtime(198, format!("eq({s}) invalid")))?;
        } else if abbrev(&n, "scalar", 2) && opt.arg.is_none() {
            want_scalar = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let Some((lhs, rhs)) = main_raw.split_once('=') else {
        return Err(SessionError::syntax("mleval requires: newvar = b"));
    };
    let target = lhs.split_whitespace().last().unwrap_or("").trim();
    let b_name = rhs.trim();
    if target.is_empty() || b_name.is_empty() {
        return Err(SessionError::syntax("mleval requires: newvar = b"));
    }
    let b_mat = session
        .matrix(b_name)
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {b_name} not found")))?;
    let (eq, moved) = (&ctx.equations[eq_num - 1], ctx.moves[eq_num - 1]);
    let mut b_eq = Vec::with_capacity(eq.param_len);
    for c in 0..eq.param_len {
        let cell = b_mat.values.get(eq.param_start + c);
        let v = match cell {
            Some(MatrixCell::Finite(x)) => *x,
            _ => f64::NAN,
        };
        b_eq.push(v);
    }

    if want_scalar {
        let val = b_eq.first().copied().unwrap_or(f64::NAN) + moved;
        session.set_scalar(
            target,
            if val.is_finite() {
                StataScalar::Float(val)
            } else {
                StataScalar::Missing(StataMissing::Dot)
            },
        );
        return Ok(());
    }

    let rows = ctx.tracker.now(session)?;
    let linear = Linear {
        design: &eq.design,
        tiles: ctx.tiles[eq_num - 1].as_ref(),
        offset: &eq.offset,
        b: &b_eq,
    };
    let equation = (eq_num - 1, linear, &eq.offset);
    (ctx.bases).set(session, target, &rows, equation, moved)
}

/// `mlsum scalar = exp [if cond] [, [no]weight]`
pub fn exec_mlsum(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some(ctx) = session.ml_store().eval_ctx.clone() else {
        return Err(SessionError::runtime(
            198,
            "mlsum requires an active ml evaluator",
        ));
    };
    let (main_raw, opts_raw) = split_options(rest);
    let mut weight_opt: Option<bool> = None;
    for opt in parse_options(opts_raw)? {
        if weight_opt.is_none() && abbrev(&opt.name, "noweight", 5) && opt.arg.is_none() {
            weight_opt = Some(false);
        } else if weight_opt.is_none() && abbrev(&opt.name, "weight", 3) && opt.arg.is_none() {
            weight_opt = Some(true);
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let weighted = weight_opt.unwrap_or(true);
    let Some((lhs, rhs_all)) = main_raw.split_once('=') else {
        return Err(SessionError::syntax("mlsum requires: scalar = exp"));
    };
    let target = lhs.trim();
    if target.is_empty() {
        return Err(SessionError::syntax("mlsum requires scalar name"));
    }
    let (exp_str, if_expr, _) = extract_if_in(rhs_all.trim())?;
    let vals = Numbers::parse(session, exp_str.trim())?;
    let cond = if_expr.map(|e| Numbers::parse(session, &e)).transpose()?;

    let rows = ctx.tracker.now(session)?;
    let mut sum = QuadSum::default(); // like Stata: d0 methods divide its rounding by tiny squared steps
    let missing = !for_each_value(session, &rows, &vals, cond.as_ref(), |i, v| {
        sum.add(if weighted { ctx.weights[i] * v } else { v });
    });
    let sum = sum.value();
    session.set_scalar(
        target,
        if missing || !sum.is_finite() {
            StataScalar::Missing(StataMissing::Dot)
        } else {
            StataScalar::Float(sum)
        },
    );
    Ok(())
}

/// `mlvecsum lnf matname = exp [if cond] [, eq(#)]`
pub fn exec_mlvecsum(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some(ctx) = session.ml_store().eval_ctx.clone() else {
        return Err(SessionError::runtime(
            198,
            "mlvecsum requires an active ml evaluator",
        ));
    };
    let (main_raw, opts_raw) = split_options(rest);
    let mut eq_num = 1usize;
    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        if n == "eq" {
            let s = opt.arg.as_deref().unwrap_or("").trim();
            eq_num = s
                .parse::<usize>()
                .ok()
                .filter(|&v| v >= 1 && v <= ctx.equations.len())
                .ok_or_else(|| SessionError::runtime(198, format!("eq({s}) invalid")))?;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let Some((lhs, rhs_all)) = main_raw.split_once('=') else {
        return Err(SessionError::syntax("mlvecsum requires: lnf matname = exp"));
    };
    let lhs_toks: Vec<&str> = lhs.split_whitespace().collect();
    if lhs_toks.len() < 2 {
        return Err(SessionError::syntax("mlvecsum requires: lnf matname = exp"));
    }
    let lnf_scalar = lhs_toks[0];
    let mat_name = lhs_toks[1];
    let (exp_str, if_expr, _) = extract_if_in(rhs_all.trim())?;
    let vals = Numbers::parse(session, exp_str.trim())?;
    let cond = if_expr.map(|e| Numbers::parse(session, &e)).transpose()?;

    let eq = &ctx.equations[eq_num - 1];
    let mut g = vec![0.0; eq.param_len];
    let rows = ctx.tracker.now(session)?;
    let missing = !for_each_value(session, &rows, &vals, cond.as_ref(), |i, v| {
        let v = v * ctx.weights[i];
        let x = &eq.design[i * eq.param_len..(i + 1) * eq.param_len];
        for (g, x) in g.iter_mut().zip(x) {
            *g += v * x;
        }
    });

    if missing {
        session.set_scalar(lnf_scalar, StataScalar::Missing(StataMissing::Dot));
    }
    let col_stripes: Vec<(String, String)> = eq
        .col_names
        .iter()
        .map(|c| (eq.eq_name.clone(), c.clone()))
        .collect();
    let mat = StataMatrix::new(
        1,
        eq.param_len,
        vec![(String::new(), "r1".to_string())],
        col_stripes,
        g.into_iter()
            .map(|v| {
                if !missing && v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
    );
    session.set_matrix(mat_name, mat);
    Ok(())
}

/// The equation numbers of `eq(#1[, #2])`; the second is the first when it is left out.
fn parse_eq_pair(arg: Option<&str>, n_eqs: usize) -> Result<(usize, usize), SessionError> {
    let arg = arg.unwrap_or("");
    let nums: Option<Vec<usize>> = arg
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse().ok())
        .map(|v| v.filter(|v| (1..=n_eqs).contains(v)))
        .collect();
    match nums.as_deref() {
        Some(&[one]) => Ok((one, one)),
        Some(&[one, two]) => Ok((one, two)),
        _ => Err(SessionError::runtime(198, format!("eq({arg}) invalid"))),
    }
}

/// `mlmatsum lnf matname = exp [if cond] [, eq(#1[, #2])]`
pub fn exec_mlmatsum(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some(ctx) = session.ml_store().eval_ctx.clone() else {
        return Err(SessionError::runtime(
            198,
            "mlmatsum requires an active ml evaluator",
        ));
    };
    let (main_raw, opts_raw) = split_options(rest);
    let mut eq1_num = 1usize;
    let mut eq2_num = 1usize;
    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        if n == "eq" {
            (eq1_num, eq2_num) = parse_eq_pair(opt.arg.as_deref(), ctx.equations.len())?;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let Some((lhs, rhs_all)) = main_raw.split_once('=') else {
        return Err(SessionError::syntax("mlmatsum requires: lnf matname = exp"));
    };
    let lhs_toks: Vec<&str> = lhs.split_whitespace().collect();
    if lhs_toks.len() < 2 {
        return Err(SessionError::syntax("mlmatsum requires: lnf matname = exp"));
    }
    let lnf_scalar = lhs_toks[0];
    let mat_name = lhs_toks[1];
    let (exp_str, if_expr, _) = extract_if_in(rhs_all.trim())?;
    let vals = Numbers::parse(session, exp_str.trim())?;
    let cond = if_expr.map(|e| Numbers::parse(session, &e)).transpose()?;

    let eq1 = &ctx.equations[eq1_num - 1];
    let eq2 = &ctx.equations[eq2_num - 1];
    let p1 = eq1.param_len;
    let p2 = eq2.param_len;
    let rows = ctx.tracker.now(session)?;
    let mut h = vec![0.0; p1 * p2];
    // The observations that count, and their factors.
    let mut taken = Vec::new();
    let mut factors = Vec::with_capacity(rows.len());
    let missing = !for_each_value(session, &rows, &vals, cond.as_ref(), |i, v| {
        if cond.is_some() {
            taken.push(i);
        }
        factors.push(v * ctx.weights[i]);
    });
    if missing {
        // No cell will have a value.
    } else if cond.is_none() {
        Products {
            rows: factors.len(),
            x: Table::rows(&eq1.design, p1),
            f: |i: usize| factors[i],
            y: Table::rows(&eq2.design, p2),
            cells: Cells::All,
        }
        .add_to(&mut h, p2, session.processors());
    } else {
        for (&i, v) in taken.iter().zip(&factors) {
            let x2 = &eq2.design[i * p2..(i + 1) * p2];
            for (x1, h) in eq1.design[i * p1..].iter().zip(h.chunks_exact_mut(p2)) {
                let xa = v * x1;
                for (h, x2) in h.iter_mut().zip(x2) {
                    *h += xa * x2;
                }
            }
        }
    }

    if missing {
        session.set_scalar(lnf_scalar, StataScalar::Missing(StataMissing::Dot));
    }
    let row_stripes: Vec<(String, String)> = eq1
        .col_names
        .iter()
        .map(|c| (eq1.eq_name.clone(), c.clone()))
        .collect();
    let col_stripes: Vec<(String, String)> = eq2
        .col_names
        .iter()
        .map(|c| (eq2.eq_name.clone(), c.clone()))
        .collect();
    let mat = StataMatrix::new(
        p1,
        p2,
        row_stripes,
        col_stripes,
        h.into_iter()
            .map(|v| {
                if !missing && v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
    );
    session.set_matrix(mat_name, mat);
    Ok(())
}

/// `mlmatbysum lnf matname var_a var_b [var_c] [if], by(groupvar) [eq(#1[, #2])]`
///
/// Exact Stata `[R] ml` group-sum outer-product formula:
/// `H = sum_g (sum_{i in g} w_i * a_i) * (sum_{i in g} b_i * x1_i) * (sum_{i in g} c_i * x2_i)'`
/// (with `c = b` when only two variables `var_a var_b` are supplied).
pub fn exec_mlmatbysum(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some(ctx) = session.ml_store().eval_ctx.clone() else {
        return Err(SessionError::runtime(
            198,
            "mlmatbysum requires an active ml evaluator",
        ));
    };
    let (main_raw, opts_raw) = split_options(rest);
    let mut by_var: Option<String> = None;
    let mut eq1_num = 1usize;
    let mut eq2_num = 1usize;
    for opt in parse_options(opts_raw)? {
        let n = opt.name.to_ascii_lowercase();
        if n == "by" {
            by_var = opt.arg.map(|s| s.trim().to_string());
        } else if n == "eq" {
            (eq1_num, eq2_num) = parse_eq_pair(opt.arg.as_deref(), ctx.equations.len())?;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let by_name = by_var
        .filter(|s| !s.is_empty())
        .ok_or_else(|| SessionError::syntax("mlmatbysum requires by(groupvar)"))?;
    let (head, if_expr, _) = extract_if_in(main_raw)?;
    let toks: Vec<&str> = head.split_whitespace().collect();
    if toks.len() < 4 || toks.len() > 5 {
        return Err(SessionError::syntax(
            "mlmatbysum requires: lnf matname var_a var_b [var_c]",
        ));
    }
    let lnf_scalar = toks[0];
    let mat_name = toks[1];
    let var_a_name = toks[2];
    let var_b_name = toks[3];
    let var_c_name = toks.get(4).copied().unwrap_or(var_b_name);

    let va = eval_expr_column(session, var_a_name)?;
    let vb = eval_expr_column(session, var_b_name)?;
    let vc = if var_c_name == var_b_name {
        vb.clone()
    } else {
        eval_expr_column(session, var_c_name)?
    };
    let cond = match if_expr {
        Some(e) => Some(eval_expr_column(session, &e)?),
        None => None,
    };
    let by_col = session
        .dataset()
        .variable(&by_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {by_name} not found")))?
        .clone();

    let eq1 = &ctx.equations[eq1_num - 1];
    let eq2 = &ctx.equations[eq2_num - 1];
    let p1 = eq1.param_len;
    let p2 = eq2.param_len;

    let rows = ctx.tracker.now(session)?;

    // Group rows by `by_name`, accumulating `(sum w_i*a_i, sum b_i*X1_i, sum c_i*X2_i)`.
    let mut groups: BTreeMap<String, (f64, Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut missing = false;
    for (i, &r) in rows.rows().iter().enumerate() {
        if let Some(ref c) = cond {
            match c.get(r) {
                Some(StataNum::Finite(v)) if *v != 0.0 => {}
                _ => continue,
            }
        }
        let gkey = match by_col.data() {
            ColumnData::Str(col) => col
                .get_bytes(r)
                .map(|b| crate::byte_text::bytes_to_text(b).into_owned())
                .unwrap_or_default(),
            ColumnData::StrL(col) => col
                .get(r)
                .map(|s| crate::byte_text::bytes_to_text(s.as_bytes()).into_owned())
                .unwrap_or_default(),
            _ => match by_col.data().get_num(r) {
                Some(StataNum::Finite(x)) => format!("n:{}", x.to_bits()),
                _ => "m".to_string(),
            },
        };
        let (a_val, b_val, c_val) = match (va.get(r), vb.get(r), vc.get(r)) {
            (
                Some(StataNum::Finite(av)),
                Some(StataNum::Finite(bv)),
                Some(StataNum::Finite(cv)),
            ) if av.is_finite() && bv.is_finite() && cv.is_finite() => {
                (av * ctx.weights[i], bv, cv)
            }
            _ => {
                missing = true;
                break;
            }
        };
        let entry = groups
            .entry(gkey)
            .or_insert_with(|| (0.0, vec![0.0; p1], vec![0.0; p2]));
        entry.0 += a_val;
        let x1_base = i * p1;
        let x2_base = i * p2;
        for a in 0..p1 {
            entry.1[a] += b_val * eq1.design[x1_base + a];
        }
        for c in 0..p2 {
            entry.2[c] += c_val * eq2.design[x2_base + c];
        }
    }

    let mut h = vec![0.0; p1 * p2];
    if !missing {
        for (sa, sb, sc) in groups.values() {
            for a in 0..p1 {
                let fac = (*sa) * sb[a];
                for c in 0..p2 {
                    h[a * p2 + c] += fac * sc[c];
                }
            }
        }
    } else {
        session.set_scalar(lnf_scalar, StataScalar::Missing(StataMissing::Dot));
    }

    let row_stripes: Vec<(String, String)> = eq1
        .col_names
        .iter()
        .map(|c| (eq1.eq_name.clone(), c.clone()))
        .collect();
    let col_stripes: Vec<(String, String)> = eq2
        .col_names
        .iter()
        .map(|c| (eq2.eq_name.clone(), c.clone()))
        .collect();
    let mat = StataMatrix::new(
        p1,
        p2,
        row_stripes,
        col_stripes,
        h.into_iter()
            .map(|v| {
                if !missing && v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
    );
    session.set_matrix(mat_name, mat);
    Ok(())
}
