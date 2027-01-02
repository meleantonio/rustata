//! Heavy panel-data estimators (`xt*`):
//!
//! 1. `xtpcse`: Beck-Katz (1995) OLS / Prais-Winsten Panel-Corrected Standard Errors
//!    (`corr(independent|ar1|psar1)`, `hetonly`, `independent`, `pairwise`, `casewise`,
//!    `rhotype(regress|freg|tscorr|dw)`, `nmk`, `noconstant`, `np1`, `[aw|iw]`).
//! 2. `xtgee`: Liang-Zeger (1986) Generalized Estimating Equations (population-averaged panel
//!    models; also powers `xtlogit, pa`, `xtprobit, pa`, `xtnbreg, pa`, `xtpoisson, pa`).
//! 3. `xtlogit` / `xtprobit`: Random-effects (`re`, 12-point adaptive Gauss-Hermite quadrature),
//!    conditional fixed-effects (`xtlogit, fe` delegating to `selection_multi::run_clogit_engine`),
//!    and population-averaged (`pa` delegating to `xtgee`).
//! 4. `xtnbreg` / `xtpoisson`: Random-effects (HHG Beta-NB; Gamma RE and Gaussian-normal GH RE),
//!    conditional fixed-effects (HHG FE NB retaining `_cons`; FE Poisson with Wooldridge robust
//!    cluster sandwich), and population-averaged (`pa`).
//! 5. `xtabond`: Arellano-Bond (1991) linear dynamic panel-data GMM estimator (1-step, `twostep`,
//!    Windmeijer finite-sample VCE for `twostep vce(robust)`, `lags(#)`, `maxldep(#)`,
//!    `maxlags(#)`, `pre()`, `endogenous()`, `inst()`, `noconstant`).
//! 6. `xtregar`: Baltagi-Wu (1999) fixed-effects and random-effects linear panel regression with
//!    AR(1) disturbances (`fe`, `re`, `rhotype(dw|regress|freg|tscorr|theil|nagar)`, `rhof(#)`,
//!    `lbi` Baltagi-Wu LBI & modified Bhargava-Franzini-Narendranathan DW).
//! 7. `xtivreg`: Panel instrumental-variables estimators (`fe`, `re` G2SLS, `ec2sls`, `be`, `fd`,
//!    `small`, `nosa`, `first`, `vce(conventional|robust|cluster)`).
//!
//! Clean-room Rust implementation verified strictly via black-box differential execution
//! against StataNow/SE 19.5.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::PI;
use std::ops::Range;
use std::sync::Mutex;

type PanelLlsAdapts = (Vec<f64>, Vec<(f64, f64)>);
/// The parameters of the last log likelihood, and the nodes of its panels.
type LastNodes = (Vec<f64>, Vec<(f64, f64)>);
type TwoSlsResult = (Vec<f64>, Vec<f64>, Vec<f64>, f64);

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;
use statrs::function::gamma::ln_gamma;

use crate::commands::{extract_if_in, resolve_varlist, split_options};
use crate::dataset::StataNum;
use crate::dataset::ts_ops::{materialize_ts_columns, ts_delta, with_ts_columns};
use crate::estimation::VceOptionBuilder;
use crate::estimation::count_censored::{
    accumulate_weighted_xtx, resolve_ml_vce, validate_ml_vce, wald_model_test,
};
use crate::estimation::count_rows::{
    digamma_diffs_of, ln_factorials, ln_gamma_diffs, trigamma_diffs_of,
};
use crate::estimation::design_rows::{
    DesignRows, TASK_ROWS, add_outer_products, likelihood_threads, no_products,
};
use crate::estimation::factor::{
    FittedColumnSpec, FittedComponent, FittedDesignSpec, expand_design_matrix,
    expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_vec;
use crate::estimation::group_numbers::places_by_key;
use crate::estimation::heavy_math::{
    DesignScale, aux_column_spec, continuous_column_spec, digamma_diff, gauss_hermite_normal_log,
    invert_oim_psd, ln_beta, ln_gamma_diff, maximize_bfgs_then_newton, maximize_damped,
    neg_hessian_from_grad, norm_cdf, norm_pdf, resolve_single_var, screen_binary_separation,
    trigamma, trigamma_diff, weighted_ols,
};
use crate::estimation::ml_common::{
    MlDerivs, MlFit, MlProblem, ModelDataSpec, Technique, VceSpec, abbrev, build_model_data,
    chi2_tail, cluster_groups, cross, cross_vec, effective_n, embed, gather_x, invert_sym,
    is_ignorable_ml_option, mat_vec, matmul, parse_iterate, parse_vce, put, put_macros,
    put_weight_macros, sandwich, screen_collinear, sym_invsym_pivoted, symmetrize, wald_invsym,
};
use crate::estimation::ordered_products;
use crate::estimation::panel_columns::{PanelColumns, add_products, small};
use crate::estimation::panel_correlation::{LONGEST_AS_MATRIX, PanelCorrelation};
use crate::estimation::panel_sums::{Cells, Outers, PanelShares, add_rows_by_node, same_bits};
use crate::estimation::probit::{BinaryLink, fit_pooled};
use crate::estimation::result::{
    AbsorbedFeEstimate, DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, FeGroupKey,
    FeKeyAtom, PredictionLink, abbreviated_display_option, is_level_option, parse_level_option,
};
use crate::estimation::row_blocks::ROWS;
use crate::estimation::row_lls::{Link, PanelRows};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::estimation::selection_multi::run_clogit_engine;
use crate::estimation::xt_re_panel::{BinaryPanels, fit_binary, stop_option};
use crate::estimation::zero_inflated::{DEFAULT_STOP, Stop};
use crate::parallel::for_each_task;
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

// =============================================================================================
// Shared Panel Utilities
// =============================================================================================

fn try_replay_xt(
    session: &mut StataSession,
    expected_cmd: &str,
    expected_cmd2: Option<&str>,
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
    let matches_cmd = est.cmd == expected_cmd
        || expected_cmd2.is_some_and(|c2| {
            est.macros.get("cmd2").map(String::as_str) == Some(c2) || est.cmd == c2
        });
    if !matches_cmd {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    est.publish_owned_with_display(session, level, display)?;
    Ok(true)
}

fn require_panel_var(
    session: &mut StataSession,
    i_override: Option<&str>,
) -> Result<String, SessionError> {
    if let Some(raw) = i_override {
        let vars = resolve_varlist(session.dataset(), raw, false)?;
        match vars.as_slice() {
            [v] => {
                session.dataset_mut().set_ts_panel(Some(v.clone()));
                return Ok(v.clone());
            }
            [] => return Err(SessionError::runtime(100, "varlist required")),
            _ => return Err(SessionError::runtime(103, "too many variables specified")),
        }
    }
    session
        .dataset()
        .ts_panel()
        .map(str::to_string)
        .ok_or_else(|| SessionError::runtime(459, "panel variable not set; use xtset varname ..."))
}

fn require_time_var(
    session: &mut StataSession,
    t_override: Option<&str>,
) -> Result<String, SessionError> {
    if let Some(raw) = t_override {
        let vars = resolve_varlist(session.dataset(), raw, false)?;
        match vars.as_slice() {
            [v] => {
                session.dataset_mut().set_ts_var(Some(v.clone()));
                return Ok(v.clone());
            }
            [] => return Err(SessionError::runtime(100, "varlist required")),
            _ => return Err(SessionError::runtime(103, "too many variables specified")),
        }
    }
    session
        .dataset()
        .ts_var()
        .map(str::to_string)
        .ok_or_else(|| {
            SessionError::runtime(459, "time variable not set; use xtset varname timevar")
        })
}

#[derive(Debug, Clone)]
struct PanelGroup {
    key: FeKeyAtom,
    label: String,
    /// Kept-sample observation indices (`0..n`), ordered by time if timevar is set.
    rows: Vec<usize>,
    /// Time values aligned with `rows` (empty if no timevar).
    times: Vec<f64>,
}

#[derive(Debug, Clone)]
struct PanelLayout {
    panels: Vec<PanelGroup>,
    n_g: usize,
    g_min: f64,
    g_avg: f64,
    g_max: f64,
    delta: f64,
}

fn fe_atom_label(atom: &FeKeyAtom) -> String {
    match atom {
        FeKeyAtom::Int(v) => v.to_string(),
        FeKeyAtom::FloatBits(bits) => format!("{}", f64::from_bits(*bits)),
        FeKeyAtom::Str(s) => s.clone(),
    }
}

fn build_panel_layout(
    session: &StataSession,
    panel_var: &str,
    time_var: Option<&str>,
    sample: &SampleIndexMap,
) -> Result<PanelLayout, SessionError> {
    let n = sample.n_kept();
    let ds = session.dataset();
    let pcol = ds
        .variable(panel_var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {panel_var} not found")))?;
    let tcol = if let Some(tv) = time_var {
        Some(
            ds.variable(tv)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {tv} not found")))?,
        )
    } else {
        None
    };

    let kept = sample.kept_rows();
    let by_key = places_by_key(pcol.data(), kept);
    let mut panels = Vec::with_capacity(by_key.len());
    for (key, places) in by_key {
        let Some(key) = key else {
            return Err(SessionError::runtime(459, "missing panel variable value"));
        };
        let mut entries: Vec<(usize, Option<f64>)> = Vec::with_capacity(places.len());
        for ki in places {
            let orig_row = kept[ki];
            let tv = if let Some(tc) = tcol {
                match tc.data().get_num(orig_row) {
                    Some(StataNum::Finite(v)) => Some(v),
                    _ => {
                        return Err(SessionError::runtime(459, "missing time variable value"));
                    }
                }
            } else {
                None
            };
            entries.push((ki, tv));
        }
        if time_var.is_some() {
            entries.sort_by(|a, b| a.1.unwrap_or(0.0).total_cmp(&b.1.unwrap_or(0.0)));
            for win in entries.windows(2) {
                if win[0].1.unwrap_or(0.0).to_bits() == win[1].1.unwrap_or(0.0).to_bits() {
                    return Err(SessionError::runtime(
                        451,
                        "repeated time values within panel",
                    ));
                }
            }
        }
        let mut rows = Vec::with_capacity(entries.len());
        let mut times = Vec::with_capacity(if time_var.is_some() { entries.len() } else { 0 });
        for (ki, tv) in entries {
            rows.push(ki);
            if let Some(t) = tv {
                times.push(t);
            }
        }
        let label = fe_atom_label(&key);
        panels.push(PanelGroup {
            key,
            label,
            rows,
            times,
        });
    }

    let n_g = panels.len();
    let g_min = panels.iter().map(|p| p.rows.len()).min().unwrap_or(0) as f64;
    let g_max = panels.iter().map(|p| p.rows.len()).max().unwrap_or(0) as f64;
    let g_avg = if n_g > 0 {
        (n as f64) / (n_g as f64)
    } else {
        0.0
    };
    let delta = ts_delta(ds).max(1e-12);
    Ok(PanelLayout {
        panels,
        n_g,
        g_min,
        g_avg,
        g_max,
        delta,
    })
}

fn stata_matrix_from_vals(
    rows: usize,
    cols: usize,
    row_names: &[String],
    col_names: &[String],
    vals: &[f64],
) -> StataMatrix {
    StataMatrix {
        rows,
        cols,
        row_stripes: without_equation(row_names),
        col_stripes: without_equation(col_names),
        values: vals.iter().map(|&v| finite_or_missing(v)).collect(),
        notes: Default::default(),
    }
}

fn without_equation(names: &[String]) -> Vec<(String, String)> {
    let names = names.iter();
    names.map(|name| (String::new(), name.clone())).collect()
}

fn finite_or_missing(v: f64) -> MatrixCell {
    if v.is_finite() {
        MatrixCell::Finite(v)
    } else {
        MatrixCell::Missing(StataMissing::Dot)
    }
}

/// Most rows and columns of a matrix, as in Stata/SE.
const LARGEST_MATRIX: usize = 11_000;

/// The covariances of the disturbances of the panels.
enum PanelCovariances {
    /// Only the variances; all others are zero.
    Diagonal(Vec<f64>),
    /// All of them, one row per panel.
    Full(Vec<f64>),
}

impl PanelCovariances {
    fn matrix(&self, row_names: &[String], col_names: &[String]) -> StataMatrix {
        let n_g = row_names.len();
        match self {
            Self::Full(cells) => stata_matrix_from_vals(n_g, n_g, row_names, col_names, cells),
            Self::Diagonal(variances) => {
                let mut values = vec![MatrixCell::Finite(0.0); n_g * n_g];
                for (cell, &variance) in values.iter_mut().step_by(n_g + 1).zip(variances) {
                    *cell = finite_or_missing(variance);
                }
                let (rows, cols) = (without_equation(row_names), without_equation(col_names));
                StataMatrix::new(n_g, n_g, rows, cols, values)
            }
        }
    }
}

fn check_panel_weights_constant(
    layout: &PanelLayout,
    w: &[f64],
    has_weights: bool,
) -> Result<(), SessionError> {
    if !has_weights {
        return Ok(());
    }
    for pg in &layout.panels {
        let w0 = w[pg.rows[0]];
        if pg
            .rows
            .iter()
            .any(|&r| (w[r] - w0).abs() > 1e-12 * w0.abs().max(1.0))
        {
            return Err(SessionError::runtime(
                101,
                "weight must be constant within panel",
            ));
        }
    }
    Ok(())
}

fn validate_panel_cluster_nesting(
    layout: &PanelLayout,
    obs_cids: &[usize],
    cluster_var: &str,
    _nonest: bool,
) -> Result<Vec<usize>, SessionError> {
    let mut panel_cids = Vec::with_capacity(layout.n_g);
    for pg in &layout.panels {
        let c0 = obs_cids[pg.rows[0]];
        if pg.rows.iter().any(|&r| obs_cids[r] != c0) {
            return Err(SessionError::runtime(
                498,
                format!("panels are not nested within clusters ({cluster_var})"),
            ));
        }
        panel_cids.push(c0);
    }
    Ok(panel_cids)
}

fn is_contiguous(t_prev: f64, t_curr: f64, delta: f64) -> bool {
    ((t_curr - t_prev) - delta).abs() <= 1e-6 * delta.abs().max(1.0)
}

fn make_plain_col(term: &str, var: &str) -> FittedColumnSpec {
    continuous_column_spec("", term, var)
}

fn make_cons_col(eq: &str) -> FittedColumnSpec {
    aux_column_spec(eq, "_cons")
}

/// Weighted Pearson correlation between two vectors (used for panel R^2_w / R^2_b / R^2_o).
fn pearson_r2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 {
        return f64::NAN;
    }
    let nf = n as f64;
    let ma = a.iter().sum::<f64>() / nf;
    let mb = b.iter().sum::<f64>() / nf;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    if saa <= 0.0 || sbb <= 0.0 {
        return 0.0;
    }
    let r = sab / (saa * sbb).sqrt();
    (r * r).clamp(0.0, 1.0)
}

/// Compute panel-level `R^2_w`, `R^2_b`, `R^2_o` from original `y` and `xb = X*b` (excluding `u_i`).
fn panel_r2_wbo(layout: &PanelLayout, y: &[f64], xb: &[f64]) -> (f64, f64, f64) {
    let n = y.len();
    let mut y_dm = vec![0.0; n];
    let mut xb_dm = vec![0.0; n];
    let mut y_bar = Vec::with_capacity(layout.n_g);
    let mut xb_bar = Vec::with_capacity(layout.n_g);
    for pg in &layout.panels {
        let ti = pg.rows.len() as f64;
        let ym: f64 = pg.rows.iter().map(|&r| y[r]).sum::<f64>() / ti;
        let xm: f64 = pg.rows.iter().map(|&r| xb[r]).sum::<f64>() / ti;
        y_bar.push(ym);
        xb_bar.push(xm);
        for &r in &pg.rows {
            y_dm[r] = y[r] - ym;
            xb_dm[r] = xb[r] - xm;
        }
    }
    (
        pearson_r2(&y_dm, &xb_dm),
        pearson_r2(&y_bar, &xb_bar),
        pearson_r2(y, xb),
    )
}

/// Build `AbsorbedFeEstimate` storing panel fixed/random effect `u_i` keyed by `panel_var`.
fn build_panel_u_absorbed(
    panel_var: &str,
    layout: &PanelLayout,
    u_vals: &[f64],
) -> Vec<AbsorbedFeEstimate> {
    let mut map = BTreeMap::new();
    for (p_idx, pg) in layout.panels.iter().enumerate() {
        map.insert(FeGroupKey::Tuple(vec![pg.key.clone()]), u_vals[p_idx]);
    }
    vec![AbsorbedFeEstimate {
        group_vars: vec![panel_var.to_string()],
        slope_var: None,
        saved_var: Some("u".to_string()),
        group_values: map.into(),
    }]
}

// =============================================================================================
// 1. `xtpcse` — Beck-Katz (1995) Panel-Corrected Standard Errors
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PcseCorr {
    Independent,
    Ar1,
    Psar1,
}

/// The word that counts in `correlation()` and `panels()` of `xtpcse` and `xtgls`: the first one,
/// so that `ar 1` is `ar1` (black-box Stata 19.5). No word at all is the default.
pub(crate) fn first_choice_word(arg: &str) -> &str {
    let arg = arg.trim().trim_matches('"');
    arg.split_whitespace().next().unwrap_or("")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PcsePanels {
    Correlated,
    Heteroskedastic,
    Independent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PcseRhoType {
    Regress,
    Freg,
    Tscorr,
    Dw,
}

impl PcseRhoType {
    fn as_stata(self) -> &'static str {
        match self {
            Self::Regress => "regress",
            Self::Freg => "freg",
            Self::Tscorr => "tscorr",
            Self::Dw => "dw",
        }
    }
}

fn estimate_ar1_rho_subset(
    panels: &[&PanelGroup],
    resids: &[f64],
    delta: f64,
    rhotype: PcseRhoType,
) -> f64 {
    let mut sum_prod = 0.0;
    let mut sum_prev2 = 0.0;
    let mut sum_curr2 = 0.0;
    let mut sum_diff2 = 0.0;
    let mut sum_all2 = 0.0;
    for pg in panels {
        for &r in &pg.rows {
            sum_all2 += resids[r] * resids[r];
        }
        for k in 1..pg.rows.len() {
            if is_contiguous(pg.times[k - 1], pg.times[k], delta) {
                let ep = resids[pg.rows[k - 1]];
                let ec = resids[pg.rows[k]];
                sum_prod += ec * ep;
                sum_prev2 += ep * ep;
                sum_curr2 += ec * ec;
                let d = ec - ep;
                sum_diff2 += d * d;
            }
        }
    }
    let raw = match rhotype {
        PcseRhoType::Regress => {
            if sum_prev2 > 0.0 {
                sum_prod / sum_prev2
            } else {
                0.0
            }
        }
        PcseRhoType::Freg => {
            if sum_curr2 > 0.0 {
                sum_prod / sum_curr2
            } else {
                0.0
            }
        }
        PcseRhoType::Tscorr => {
            if sum_all2 > 0.0 {
                sum_prod / sum_all2
            } else {
                0.0
            }
        }
        PcseRhoType::Dw => {
            if sum_all2 > 0.0 {
                1.0 - 0.5 * sum_diff2 / sum_all2
            } else {
                0.0
            }
        }
    };
    raw.clamp(-1.0 + 1e-10, 1.0 - 1e-10)
}

/// Columns of the design that [`PcseMeat`] adds up at a time.
const PCSE_COLUMNS: usize = 8;

/// The sum of `(sigma_ij x_ia) x_jb` over the pairs `(i, j)` of rows of each period, one after the
/// other in each cell `(a, b)`. Products with a zero in the design are left out.
struct PcseMeat<'a> {
    /// The design by rows, with `px` columns.
    x: &'a [f64],
    px: usize,
    /// For each period the panel and the row of its observations.
    periods: &'a [&'a [(usize, usize)]],
    /// The covariances of the panels, one row of `step` numbers per panel; or, with a `step` of 0,
    /// only their variances, for periods of a single row.
    sigma: &'a [f64],
    step: usize,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for PcseMeat<'_> {
    type Output = Vec<f64>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Vec<f64> {
        let (x, px) = (self.x, self.px);
        let largest = |v: &[f64]| {
            (v.iter()).fold(0.0, |max: f64, v| {
                if v.is_nan() {
                    f64::INFINITY
                } else {
                    max.max(v.abs())
                }
            })
        };
        // A product with a zero is NaN if the other factor is not finite.
        let x_max = largest(x);
        let zeros_add_nothing = x_max.is_finite() && (largest(self.sigma) * x_max).is_finite();
        let is_used = |v: f64| v != 0.0 || !zeros_add_nothing;

        let stride = px.next_multiple_of(PCSE_COLUMNS);
        let mut sums = vec![0.0; px * stride];
        // For each group of columns the panels with a value there in this period.
        let mut tiles: Vec<Vec<(usize, [f64; PCSE_COLUMNS])>> =
            vec![Vec::new(); stride / PCSE_COLUMNS];
        let mut own: Vec<(usize, f64)> = Vec::with_capacity(px);
        for period in self.periods {
            for tile in &mut tiles {
                tile.clear();
            }
            for &(panel, row) in *period {
                let cells = x[row * px..(row + 1) * px].chunks(PCSE_COLUMNS);
                for (tile, cells) in tiles.iter_mut().zip(cells) {
                    if cells.iter().any(|&v| is_used(v)) {
                        let mut values = [0.0; PCSE_COLUMNS];
                        values[..cells.len()].copy_from_slice(cells);
                        tile.push((panel, values));
                    }
                }
            }
            for &(panel, row) in *period {
                let sigma = &self.sigma[panel * self.step..];
                own.clear();
                let cells = x[row * px..(row + 1) * px].iter().copied().enumerate();
                own.extend(cells.filter(|&(_, v)| is_used(v)));
                for (at, tile) in tiles.iter().enumerate() {
                    if tile.is_empty() {
                        continue;
                    }
                    let sums = &mut sums[at * PCSE_COLUMNS..];
                    let (fours, rest) = own.as_chunks::<4>();
                    for own in fours {
                        add_pcse_pairs(sums, stride, own, tile, sigma);
                    }
                    match *rest {
                        [a, b, c] => add_pcse_pairs(sums, stride, &[a, b, c], tile, sigma),
                        [a, b] => add_pcse_pairs(sums, stride, &[a, b], tile, sigma),
                        [a] => add_pcse_pairs(sums, stride, &[a], tile, sigma),
                        _ => {}
                    }
                }
            }
        }
        let rows = sums.chunks_exact(stride.max(1));
        rows.flat_map(|row| &row[..px]).copied().collect()
    }
}

/// The pairs of one row of [`PcseMeat`], with the values `own` in `A` columns, and the rows of a
/// period, for the columns of a tile. The sums stay in registers.
#[inline(always)]
fn add_pcse_pairs<const A: usize>(
    sums: &mut [f64],
    stride: usize,
    own: &[(usize, f64); A],
    tile: &[(usize, [f64; PCSE_COLUMNS])],
    sigma: &[f64],
) {
    let mut cells = [[0.0; PCSE_COLUMNS]; A];
    for (cells, (a, _)) in cells.iter_mut().zip(own) {
        cells.copy_from_slice(&sums[a * stride..][..PCSE_COLUMNS]);
    }
    for (other, x) in tile {
        let s = sigma[*other];
        if s == 0.0 {
            continue;
        }
        for (cells, (_, xa)) in cells.iter_mut().zip(own) {
            let f = s * xa;
            for (cell, xb) in cells.iter_mut().zip(x) {
                *cell += f * xb;
            }
        }
    }
    for (cells, (a, _)) in cells.iter().zip(own) {
        sums[a * stride..][..PCSE_COLUMNS].copy_from_slice(cells);
    }
}

/// Execute `xtpcse depvar [indepvars] [if] [in] [aw|iw], [correlation() hetonly independent pairwise casewise rhotype() nmk noconstant np1]`.
pub fn exec_xtpcse(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_xtpcse_inner(session, rest))
}

#[allow(clippy::too_many_lines)]
fn exec_xtpcse_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut corr = PcseCorr::Independent;
    let mut panels_opt: Option<PcsePanels> = None;
    let mut pairwise = false;
    let mut casewise = false;
    let mut rhotype = PcseRhoType::Regress;
    let mut nmk = false;
    let mut noconstant = false;
    let mut np1 = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "correlation", 1) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("correlation() requires an argument"))?;
            let v = first_choice_word(v);
            if v.is_empty() || abbrev(v, "independent", 1) {
                corr = PcseCorr::Independent;
            } else if abbrev(v, "ar1", 1) {
                corr = PcseCorr::Ar1;
            } else if abbrev(v, "psar1", 1) {
                corr = PcseCorr::Psar1;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("correlation({v}) not allowed"),
                ));
            }
        } else if abbrev(&lower, "hetonly", 3) && arg.is_none() {
            if panels_opt.is_some_and(|p| p != PcsePanels::Heteroskedastic) {
                return Err(SessionError::runtime(
                    198,
                    "options hetonly and independent may not be combined",
                ));
            }
            panels_opt = Some(PcsePanels::Heteroskedastic);
        } else if abbrev(&lower, "independent", 1) && arg.is_none() {
            if panels_opt.is_some_and(|p| p != PcsePanels::Independent) {
                return Err(SessionError::runtime(
                    198,
                    "options hetonly and independent may not be combined",
                ));
            }
            panels_opt = Some(PcsePanels::Independent);
        } else if abbrev(&lower, "pairwise", 1) && arg.is_none() {
            pairwise = true;
        } else if abbrev(&lower, "casewise", 4) && arg.is_none() {
            casewise = true;
        } else if abbrev(&lower, "rhotype", 3) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("rhotype() requires an argument"))?
                .trim()
                .to_ascii_lowercase();
            if abbrev(&v, "regress", 3) {
                rhotype = PcseRhoType::Regress;
            } else if abbrev(&v, "freg", 4) {
                rhotype = PcseRhoType::Freg;
            } else if abbrev(&v, "tscorr", 3) {
                rhotype = PcseRhoType::Tscorr;
            } else if v == "dw" {
                rhotype = PcseRhoType::Dw;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("rhotype({v}) not allowed"),
                ));
            }
        } else if lower == "nmk" && arg.is_none() {
            nmk = true;
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            noconstant = true;
        } else if lower == "np1" && arg.is_none() {
            np1 = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
        } else if abbrev(&lower, "technique", 4) {
            return Err(SessionError::runtime(198, "option technique() not allowed"));
        } else if is_ignorable_ml_option(&lower) || lower == "detail" {
            // Display/iteration no-ops
        } else if abbrev(&lower, "constraints", 4) {
            return Err(SessionError::not_implemented("xtpcse constraints()"));
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    let panels_opt = panels_opt.unwrap_or(PcsePanels::Correlated);
    if pairwise && casewise {
        return Err(SessionError::runtime(
            198,
            "options pairwise and casewise may not be combined",
        ));
    }

    if try_replay_xt(session, "xtpcse", None, main_raw, level, display)? {
        return Ok(());
    }

    let panel_var = require_panel_var(session, None)?;
    let time_var_opt = session.dataset().ts_var().map(str::to_string);
    if corr != PcseCorr::Independent && time_var_opt.is_none() {
        return Err(SessionError::runtime(
            459,
            "time variable not set; use xtset varname timevar",
        ));
    }

    let extra_any = vec![panel_var.clone()];
    let mut extra_num = Vec::new();
    if let Some(ref tv) = time_var_opt {
        extra_num.push(tv.clone());
    }
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: !noconstant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[WeightKind::Analytic, WeightKind::Importance],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    // Normalize aweights to sum to N (Stata convention)
    let n = data.sample.n_kept();
    let mut w = data.w.clone();
    if data.weight.as_ref().map(|w| w.kind) == Some(WeightKind::Analytic) {
        let sum_w: f64 = w.iter().sum();
        if sum_w > 0.0 {
            let scale = (n as f64) / sum_w;
            for wi in &mut w {
                *wi *= scale;
            }
        }
    }

    let layout = build_panel_layout(session, &panel_var, time_var_opt.as_deref(), &data.sample)?;
    if panels_opt == PcsePanels::Correlated && layout.n_g > LARGEST_MATRIX {
        return Err(SessionError::runtime(
            915,
            "unable to allocate matrix; more than 11,000 panels",
        ));
    }
    let all_rows: Vec<usize> = (0..n).collect();
    let kept = screen_collinear(&mut data.expanded, &all_rows, &w, !noconstant);
    let px = kept.len();
    let x_orig = gather_x(&data.expanded, &all_rows, &kept);
    let y_orig = &data.y;

    // Scale `(X, y)` by `sqrt(w)` FIRST so both OLS and Prais-Winsten AR(1)/PSAR(1)
    // match Stata's exact weighted Prais-Winsten transform (`sqrt(w_t) y_t - rho sqrt(w_{t-1}) y_{t-1}`).
    let ones_n = vec![1.0; n];
    let has_w = data.weight.as_ref().map(|w| w.kind).is_some();
    let mut x_sw = x_orig.clone();
    let mut y_sw = y_orig.to_vec();
    if has_w {
        for i in 0..n {
            let swi = w[i].max(0.0).sqrt();
            y_sw[i] *= swi;
            for j in 0..px {
                x_sw[i * px + j] *= swi;
            }
        }
    }

    // Step 1: initial OLS on `(x_sw, y_sw)`
    let b_ols = weighted_ols(&x_sw, &y_sw, &ones_n, n, px)
        .ok_or_else(|| SessionError::runtime(498, "xtpcse: design matrix is singular"))?;
    let mut e_sw = vec![0.0; n];
    for i in 0..n {
        let mut fit = 0.0;
        for j in 0..px {
            fit += x_sw[i * px + j] * b_ols[j];
        }
        e_sw[i] = y_sw[i] - fit;
    }

    let is_iw = data.weight.as_ref().map(|wk| wk.kind) == Some(WeightKind::Importance);

    // Step 2: optional Prais-Winsten AR(1) / PSAR(1) transform.
    // For `[iw]`, Stata estimates `rho` from unweighted residuals `e_orig`, applies PW to
    // unweighted `(x_orig, y_orig)`, and scales the transformed rows by `sqrt(w)`.
    let mut rhos: Vec<f64> = Vec::new();
    let (x_w, y_w, b_hat, u_w) = match corr {
        PcseCorr::Independent => (x_sw, y_sw, b_ols, e_sw),
        PcseCorr::Ar1 | PcseCorr::Psar1 => {
            let e_rho: Vec<f64> = if is_iw {
                (0..n)
                    .map(|i| {
                        let fit: f64 = (0..px).map(|j| x_orig[i * px + j] * b_ols[j]).sum();
                        y_orig[i] - fit
                    })
                    .collect()
            } else {
                e_sw.clone()
            };
            let panel_rhos: Vec<f64> = layout
                .panels
                .iter()
                .map(|pg| estimate_ar1_rho_subset(&[pg], &e_rho, layout.delta, rhotype))
                .collect();
            if corr == PcseCorr::Ar1 {
                // Stata `xtpcse, corr(ar1)` averages per-panel clamped rhos weighted by
                // each panel's contiguous-pair count `P_i` (or `P_i + 1` with `np1`), skipping singletons.
                let mut num = 0.0;
                let mut den = 0.0;
                for (pg, &ri) in layout.panels.iter().zip(&panel_rhos) {
                    let pairs_i = (1..pg.rows.len())
                        .filter(|&k| is_contiguous(pg.times[k - 1], pg.times[k], layout.delta))
                        .count() as f64;
                    if pairs_i > 0.0 {
                        let wt = if np1 { pairs_i + 1.0 } else { pairs_i };
                        num += wt * ri;
                        den += wt;
                    }
                }
                let r_mean = if den > 0.0 { num / den } else { 0.0 };
                rhos = vec![r_mean; layout.n_g];
            } else {
                rhos = panel_rhos;
            }
            let (x_src, y_src): (&[f64], &[f64]) = if is_iw {
                (&x_orig, y_orig)
            } else {
                (&x_sw, &y_sw)
            };
            let mut x_tr = vec![0.0; n * px];
            let mut y_tr = vec![0.0; n];
            for (p_idx, pg) in layout.panels.iter().enumerate() {
                let rho_i = rhos[p_idx];
                let s0 = (1.0 - rho_i * rho_i).max(1e-12).sqrt();
                for k in 0..pg.rows.len() {
                    let row = pg.rows[k];
                    let has_prev =
                        k > 0 && is_contiguous(pg.times[k - 1], pg.times[k], layout.delta);
                    if !has_prev {
                        y_tr[row] = s0 * y_src[row];
                        for j in 0..px {
                            x_tr[row * px + j] = s0 * x_src[row * px + j];
                        }
                    } else {
                        let prev = pg.rows[k - 1];
                        y_tr[row] = y_src[row] - rho_i * y_src[prev];
                        for j in 0..px {
                            x_tr[row * px + j] = x_src[row * px + j] - rho_i * x_src[prev * px + j];
                        }
                    }
                }
            }
            if is_iw {
                for i in 0..n {
                    let swi = w[i].max(0.0).sqrt();
                    y_tr[i] *= swi;
                    for j in 0..px {
                        x_tr[i * px + j] *= swi;
                    }
                }
            }
            let b_pw = weighted_ols(&x_tr, &y_tr, &ones_n, n, px).ok_or_else(|| {
                SessionError::runtime(498, "xtpcse: transformed design matrix is singular")
            })?;
            let mut u_tr = vec![0.0; n];
            for i in 0..n {
                let mut fit = 0.0;
                for j in 0..px {
                    fit += x_tr[i * px + j] * b_pw[j];
                }
                u_tr[i] = y_tr[i] - fit;
            }
            (x_tr, y_tr, b_pw, u_tr)
        }
    };

    // Build time-period index (if timevar unset, use within-panel observation index 0..T_i)
    let mut obs_tkey: Vec<u64> = vec![0; n];
    for pg in &layout.panels {
        for (k, &row) in pg.rows.iter().enumerate() {
            let tv = if pg.times.is_empty() {
                k as f64
            } else {
                pg.times[k]
            };
            let norm = if tv == 0.0 { 0.0 } else { tv };
            obs_tkey[row] = norm.to_bits();
        }
    }
    let mut by_time: BTreeMap<u64, Vec<(usize, usize)>> = BTreeMap::new();
    for (p_idx, pg) in layout.panels.iter().enumerate() {
        for &row in &pg.rows {
            by_time.entry(obs_tkey[row]).or_default().push((p_idx, row));
        }
    }

    let n_g = layout.n_g;
    let sum_w_total: f64 = w.iter().sum();
    let n_eff = if is_iw { sum_w_total } else { n as f64 };
    let df_scale = if nmk {
        let denom = n_eff - (px as f64);
        if denom > 0.0 { n_eff / denom } else { 1.0 }
    } else {
        1.0
    };

    let xtx = cross(&x_w, &x_w, &vec![1.0; n], n, px, px);
    let bread = invert_sym(&xtx, px)
        .ok_or_else(|| SessionError::runtime(498, "xtpcse: X'X is singular"))?;

    let (mut v_act, sigma, n_cv) = match panels_opt {
        PcsePanels::Independent => {
            let rss_w: f64 = u_w.iter().map(|u| u * u).sum();
            let s2 = rss_w / n_eff.max(1.0);
            let v: Vec<f64> = bread.iter().map(|&b| b * s2).collect();
            (v, PanelCovariances::Diagonal(vec![s2; n_g]), 1)
        }
        PcsePanels::Heteroskedastic => {
            let variance = |pg: &PanelGroup| {
                let denom = if is_iw {
                    pg.rows.iter().map(|&r| w[r]).sum::<f64>().max(1e-15)
                } else {
                    pg.rows.len() as f64
                };
                pg.rows.iter().map(|&r| u_w[r] * u_w[r]).sum::<f64>() / denom
            };
            let variances: Vec<f64> = layout.panels.iter().map(variance).collect();
            // Each row only meets itself.
            let rows = layout.panels.iter().enumerate();
            let rows: Vec<(usize, usize)> = rows
                .flat_map(|(i, pg)| pg.rows.iter().map(move |&r| (i, r)))
                .collect();
            let meat = Arch::new().dispatch(PcseMeat {
                x: &x_w,
                px,
                periods: &rows.chunks(1).collect::<Vec<_>>(),
                sigma: &variances,
                step: 0,
            });
            let bm = matmul(&bread, &meat, px, px, px);
            let mut v = matmul(&bm, &bread, px, px, px);
            symmetrize(&mut v, px);
            (v, PanelCovariances::Diagonal(variances), n_g)
        }
        PcsePanels::Correlated => {
            let mut sigma = vec![0.0; n_g * n_g];
            if pairwise {
                // Pairwise intersection of time periods per panel pair (i, j).
                // For `[iw]`, Stata weights upper-triangle pair `(i, j)` (`i <= j`) by panel `j`'s
                // importance weight `w[rj]` on unweighted residuals `e = u_w / sqrt(w)` and symmetrizes.
                let mut denoms = vec![0.0; n_g * n_g];
                let mut sums = vec![0.0; n_g * n_g];
                for entries in by_time.values() {
                    for &(pi, ri) in entries {
                        let ui = if is_iw {
                            u_w[ri] / w[ri].max(1e-15).sqrt()
                        } else {
                            u_w[ri]
                        };
                        for &(pj, rj) in entries {
                            if pj < pi {
                                continue;
                            }
                            let uj = if is_iw {
                                u_w[rj] / w[rj].max(1e-15).sqrt()
                            } else {
                                u_w[rj]
                            };
                            let wij = if is_iw { w[rj] } else { 1.0 };
                            sums[pi * n_g + pj] += wij * ui * uj;
                            denoms[pi * n_g + pj] += wij;
                        }
                    }
                }
                for i in 0..n_g {
                    for j in i..n_g {
                        let d = denoms[i * n_g + j];
                        if d > 0.0 {
                            let val = sums[i * n_g + j] / d;
                            sigma[i * n_g + j] = val;
                            sigma[j * n_g + i] = val;
                        }
                    }
                }
            } else {
                // Casewise: time periods common to all N_g panels
                let common_times: Vec<&Vec<(usize, usize)>> = by_time
                    .values()
                    .filter(|entries| entries.len() == n_g)
                    .collect();
                if common_times.is_empty() {
                    return Err(SessionError::runtime(
                        459,
                        "no time periods are common to all panels, cannot estimate disturbance covariance matrix using casewise inclusion",
                    ));
                }
                let mut denoms = vec![0.0; n_g * n_g];
                for entries in common_times {
                    for &(pi, ri) in entries {
                        let ui = if is_iw {
                            u_w[ri] / w[ri].max(1e-15).sqrt()
                        } else {
                            u_w[ri]
                        };
                        for &(pj, rj) in entries {
                            if pj < pi {
                                continue;
                            }
                            let uj = if is_iw {
                                u_w[rj] / w[rj].max(1e-15).sqrt()
                            } else {
                                u_w[rj]
                            };
                            let wij = if is_iw { w[rj] } else { 1.0 };
                            sigma[pi * n_g + pj] += wij * ui * uj;
                            denoms[pi * n_g + pj] += wij;
                        }
                    }
                }
                for i in 0..n_g {
                    for j in i..n_g {
                        let d = denoms[i * n_g + j];
                        if d > 0.0 {
                            let val = sigma[i * n_g + j] / d;
                            sigma[i * n_g + j] = val;
                            sigma[j * n_g + i] = val;
                        }
                    }
                }
            }
            // Meat = sum_t (sum_{i in S_t} sum_{j in S_t} Sigma_{ij} x_{i,t} x_{j,t}')
            let meat = Arch::new().dispatch(PcseMeat {
                x: &x_w,
                px,
                periods: &by_time.values().map(Vec::as_slice).collect::<Vec<_>>(),
                sigma: &sigma,
                step: n_g,
            });
            let bm = matmul(&bread, &meat, px, px, px);
            let mut v = matmul(&bm, &bread, px, px, px);
            symmetrize(&mut v, px);
            (v, PanelCovariances::Full(sigma), n_g * (n_g + 1) / 2)
        }
    };
    if df_scale != 1.0 {
        for x in &mut v_act {
            *x *= df_scale;
        }
    }

    // R^2 on transformed estimation equation (matching Stata xtpcse)
    let rss: f64 = u_w.iter().map(|&u| u * u).sum();
    let tss = if noconstant {
        y_w.iter().map(|&y| y * y).sum::<f64>()
    } else if has_w && corr == PcseCorr::Independent {
        let sum_w: f64 = w.iter().sum();
        let y_mean = y_orig.iter().zip(&w).map(|(&y, &wi)| wi * y).sum::<f64>() / sum_w.max(1e-15);
        y_orig
            .iter()
            .zip(&w)
            .map(|(&y, &wi)| wi * (y - y_mean) * (y - y_mean))
            .sum::<f64>()
    } else if has_w {
        // Weighted Prais-Winsten `R^2` in Stata `xtpcse`:
        // `TSS = sum(y_w^2) - (sum(y_w * c_w))^2 / sum(w)`
        let sum_w: f64 = w.iter().sum();
        let c_col: Vec<f64> = if let Some(ci) = kept.iter().position(|&c| {
            matches!(
                data.expanded.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        }) {
            (0..n).map(|i| x_w[i * px + ci]).collect()
        } else {
            vec![1.0; n]
        };
        let yty: f64 = y_w.iter().map(|&y| y * y).sum();
        let cty: f64 = c_col.iter().zip(&y_w).map(|(&c, &y)| c * y).sum();
        yty - (cty * cty) / sum_w.max(1e-15)
    } else {
        let y_mean = y_w.iter().sum::<f64>() / (n.max(1) as f64);
        y_w.iter()
            .map(|&y| (y - y_mean) * (y - y_mean))
            .sum::<f64>()
    };
    let r2 = if tss.abs() > 1e-15 {
        1.0_f64 - rss / tss
    } else {
        0.0
    };

    let k_total = data.expanded.spec.n_cols();
    let (b_full, v_full) = embed(&b_hat, &v_act, &kept, k_total);
    let stripes: Vec<(String, String)> = data
        .expanded
        .spec
        .columns
        .iter()
        .map(|c| c.stripe.clone())
        .collect();
    let non_cons: Vec<usize> = kept
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                data.expanded.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_m, p_val) = wald_model_test(&b_full, &v_full, k_total, &non_cons, px, None);

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_g", n_g as f64);
    put(&mut scalars, "g_min", layout.g_min);
    put(&mut scalars, "g_avg", layout.g_avg);
    put(&mut scalars, "g_max", layout.g_max);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "r2", r2);
    put(&mut scalars, "rss", rss);
    put(
        &mut scalars,
        "rmse",
        (rss / (n_eff - (px as f64)).max(1.0)).sqrt(),
    );
    // The numbers of coefficients, covariances and autocorrelations that were estimated.
    let n_cr = match corr {
        PcseCorr::Independent => 0,
        PcseCorr::Ar1 => 1,
        PcseCorr::Psar1 => n_g,
    };
    put(&mut scalars, "n_cf", px as f64);
    put(&mut scalars, "n_cv", n_cv as f64);
    put(&mut scalars, "n_cr", n_cr as f64);
    put(&mut scalars, "rank", px as f64);
    put(&mut scalars, "rc", 0.0);

    let corr_str = match corr {
        PcseCorr::Independent => "independent",
        PcseCorr::Ar1 => "ar1",
        PcseCorr::Psar1 => "psar1",
    };
    let panels_str = match panels_opt {
        PcsePanels::Correlated => "correlated",
        PcsePanels::Heteroskedastic => "heteroskedastic",
        PcsePanels::Independent => "independent",
    };
    let title = match corr {
        PcseCorr::Independent => {
            "Linear regression, correlated panels corrected standard errors (PCSEs)"
        }
        PcseCorr::Ar1 | PcseCorr::Psar1 => {
            "Prais-Winsten regression, correlated panels corrected standard errors (PCSEs)"
        }
    };
    let vcetype_str = match panels_opt {
        PcsePanels::Correlated => "Panel-corrected",
        PcsePanels::Heteroskedastic => "Het-corrected",
        PcsePanels::Independent => "Indep-corrected",
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "xtpcse"),
            ("cmdline", &format!("xtpcse {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "xtpcse_p"),
            ("title", title),
            ("ivar", &panel_var),
            ("corr", corr_str),
            ("panels", panels_str),
            ("rhotype", rhotype.as_stata()),
            ("vcetype", vcetype_str),
            ("chi2type", "Wald"),
            ("properties", "b V"),
        ],
    );
    if let Some(ref tv) = time_var_opt {
        macros.insert("tvar".to_string(), tv.clone());
    }
    if corr != PcseCorr::Independent {
        if corr == PcseCorr::Ar1 {
            macros.insert("rho".to_string(), format!("{:.16}", rhos[0]));
        } else {
            let s: Vec<String> = rhos.iter().map(|r| format!("{r:.16}")).collect();
            macros.insert("rho".to_string(), s.join(" "));
        }
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    // Stata leaves out what does not fit into a matrix.
    let mut extra_matrices = BTreeMap::new();
    if n_g <= LARGEST_MATRIX {
        let r_names: Vec<String> = (1..=n_g).map(|i| format!("r{i}")).collect();
        let c_names: Vec<String> = if panels_opt == PcsePanels::Heteroskedastic {
            r_names.clone()
        } else {
            (1..=n_g).map(|i| format!("c{i}")).collect()
        };
        extra_matrices.insert("Sigma".to_string(), sigma.matrix(&r_names, &c_names));
    }
    if !rhos.is_empty() && n_cr <= LARGEST_MATRIX {
        let r_vals = if corr == PcseCorr::Ar1 {
            vec![rhos[0]]
        } else {
            rhos.clone()
        };
        let r_cols: Vec<String> = (1..=r_vals.len()).map(|i| format!("c{i}")).collect();
        extra_matrices.insert(
            "rhomat".to_string(),
            stata_matrix_from_vals(1, r_vals.len(), &["r1".to_string()], &r_cols, &r_vals),
        );
    }

    let res = EstimationResult {
        cmd: "xtpcse".to_string(),
        depvar: data.depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: data.sample.kept_mask(),
        design: data.expanded.spec,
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

// =============================================================================================
// 2. `xtgee` — Liang-Zeger Generalized Estimating Equations (also powers `xt*, pa`)
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum GeeFamily {
    Gaussian,
    Binomial(f64),
    Poisson,
    NBinomial(f64),
    Gamma,
    IGaussian,
}

impl GeeFamily {
    fn default_link(self) -> GeeLink {
        match self {
            Self::Gaussian => GeeLink::Identity,
            Self::Binomial(_) => GeeLink::Logit,
            Self::Poisson | Self::NBinomial(_) => GeeLink::Log,
            Self::Gamma => GeeLink::Reciprocal,
            Self::IGaussian => GeeLink::Power(-2.0),
        }
    }

    fn default_scale_is_one(self) -> bool {
        matches!(self, Self::Binomial(_) | Self::Poisson | Self::NBinomial(_))
    }

    fn variance(self, mu: f64) -> f64 {
        match self {
            Self::Gaussian => 1.0,
            Self::Binomial(m) => {
                let p = (mu / m).clamp(1e-10, 1.0 - 1e-10);
                m * p * (1.0 - p)
            }
            Self::Poisson => mu.max(1e-12),
            Self::NBinomial(k) => {
                let m = mu.max(1e-12);
                m + k * m * m
            }
            Self::Gamma => {
                let m = mu.max(1e-12);
                m * m
            }
            Self::IGaussian => {
                let m = mu.max(1e-12);
                m * m * m
            }
        }
    }

    /// Variance function used by Stata `xtgee` for Pearson residuals / working correlation `R`
    /// and `scale(x2)` dispersion `phi`. For `family(nb k)`, Stata uses `mu + mu^2 / k` here
    /// while using `mu + k * mu^2` for IRLS variance weights.
    fn pearson_variance(self, mu: f64) -> f64 {
        match self {
            Self::NBinomial(k) => {
                let m = mu.max(1e-12);
                m + m * m / k.max(1e-12)
            }
            other => other.variance(mu),
        }
    }

    fn stata_name(self) -> String {
        match self {
            Self::Gaussian => "Gaussian".to_string(),
            Self::Binomial(_) => "binomial".to_string(),
            Self::Poisson => "Poisson".to_string(),
            Self::NBinomial(alpha) => {
                // Stata `xtgee, family(nbinomial alpha)` displays `k = 1 / alpha`
                // formatted concisely without leading zero before `.` (e.g., `k=.5`, `k=.3333`).
                let k_disp = 1.0 / alpha.max(1e-12);
                let s = if (k_disp - k_disp.round()).abs() < 1e-9 {
                    format!("{}", k_disp.round() as i64)
                } else {
                    let raw = format!("{k_disp:.4}");
                    let trimmed = raw.trim_end_matches('0').trim_end_matches('.');
                    trimmed
                        .strip_prefix("0.")
                        .map_or_else(|| trimmed.to_string(), |rest| format!(".{rest}"))
                };
                format!("negative binomial(k={s})")
            }
            Self::Gamma => "gamma".to_string(),
            Self::IGaussian => "inverse Gaussian".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum GeeLink {
    Identity,
    Logit,
    Probit,
    Cloglog,
    Log,
    NBinomial(f64),
    Reciprocal,
    Power(f64),
}

impl GeeLink {
    /// Returns `(mu, dmu/deta)` given linear predictor `eta` and binomial denominator `m` (1.0 if non-binomial).
    fn inv_and_deriv(self, eta: f64, bin_m: f64) -> (f64, f64) {
        match self {
            Self::Identity => (eta, 1.0),
            Self::Logit => {
                let ec = eta.clamp(-30.0, 30.0);
                let p = 1.0 / (1.0 + (-ec).exp());
                (bin_m * p, (bin_m * p * (1.0 - p)).max(1e-15))
            }
            Self::Probit => {
                let ec = eta.clamp(-8.0, 8.0);
                let p = norm_cdf(ec);
                let d = norm_pdf(ec).max(1e-15);
                (bin_m * p, bin_m * d)
            }
            Self::Cloglog => {
                let ec = eta.clamp(-20.0, 3.5);
                let ex = ec.exp();
                let p = (-(-ex).exp_m1()).clamp(1e-15, 1.0 - 1e-15);
                let d = (ex * (-ex).exp()).max(1e-15);
                (bin_m * p, bin_m * d)
            }
            Self::Log => {
                let ec = eta.clamp(-25.0, 25.0);
                let mu = ec.exp();
                (mu, mu.max(1e-15))
            }
            Self::NBinomial(alpha) => {
                // Canonical link for `family(nb alpha)` with `V(mu) = mu + alpha*mu^2`:
                // `eta = ln(alpha*mu / (1 + alpha*mu)) = ln(mu / (mu + k))` where `k = 1/alpha`.
                let kv = 1.0 / alpha.max(1e-12);
                let ec = eta.clamp(-30.0, -1e-7);
                let e = ec.exp();
                let one_m_e = (1.0 - e).max(1e-12);
                let mu = kv * e / one_m_e;
                let dmu = (mu * (mu + kv) / kv).max(1e-15);
                (mu, dmu)
            }
            Self::Reciprocal => {
                let ec = if eta.abs() < 1e-8 { 1e-8 } else { eta };
                let mu = 1.0 / ec;
                (mu, -mu * mu)
            }
            Self::Power(a) => {
                if a.abs() < 1e-12 {
                    let ec = eta.clamp(-25.0, 25.0);
                    let mu = ec.exp();
                    (mu, mu.max(1e-15))
                } else {
                    let inv_a = 1.0 / a;
                    let is_odd_int =
                        |v: f64| (v - v.round()).abs() < 1e-9 && (v.round() as i64).abs() % 2 == 1;
                    if is_odd_int(inv_a) || is_odd_int(a) {
                        let ec = if inv_a < 1.0 && eta.abs() < 1e-10 {
                            if eta < 0.0 { -1e-10 } else { 1e-10 }
                        } else {
                            eta
                        };
                        let mu = if ec < 0.0 {
                            -(-ec).powf(inv_a)
                        } else {
                            ec.powf(inv_a)
                        };
                        let d = inv_a * ec.abs().max(1e-10).powf(inv_a - 1.0);
                        (mu, d)
                    } else {
                        let ec = eta.max(1e-10);
                        let mu = ec.powf(inv_a);
                        let d = inv_a * ec.powf(inv_a - 1.0);
                        (mu, d)
                    }
                }
            }
        }
    }

    fn init_eta(self, y: f64, bin_m: f64) -> f64 {
        match self {
            Self::Identity => y,
            Self::Logit => {
                let p = ((y + 0.5) / (bin_m + 1.0)).clamp(0.05, 0.95);
                (p / (1.0 - p)).ln()
            }
            Self::Probit => {
                let p = ((y + 0.5) / (bin_m + 1.0)).clamp(0.05, 0.95);
                // Approximate inverse normal for starting eta
                ((p / (1.0 - p)).ln()) * 0.625
            }
            Self::Cloglog => {
                let p = ((y + 0.5) / (bin_m + 1.0)).clamp(0.05, 0.95);
                (-(1.0 - p).ln()).ln()
            }
            Self::Log => y.max(0.1).ln(),
            Self::NBinomial(alpha) => {
                let kv = 1.0 / alpha.max(1e-12);
                let m0 = y.max(0.1);
                (m0 / (m0 + kv)).ln()
            }
            Self::Reciprocal => 1.0 / y.max(0.1),
            Self::Power(a) => {
                if a.abs() < 1e-12 {
                    y.max(0.1).ln()
                } else {
                    let is_odd_int =
                        |v: f64| (v - v.round()).abs() < 1e-9 && (v.round() as i64).abs() % 2 == 1;
                    if y < 0.0 && (is_odd_int(a) || is_odd_int(1.0 / a)) {
                        let yc = if a < 0.0 && y.abs() < 0.1 { -0.1 } else { y };
                        -(-yc).powf(a)
                    } else {
                        y.max(0.1).powf(a)
                    }
                }
            }
        }
    }

    fn stata_name(self) -> String {
        match self {
            Self::Identity => "identity".to_string(),
            Self::Logit => "logit".to_string(),
            Self::Probit => "probit".to_string(),
            Self::Cloglog => "complementary log-log".to_string(),
            Self::Log => "log".to_string(),
            Self::NBinomial(_) => "negative binomial".to_string(),
            Self::Reciprocal => "reciprocal".to_string(),
            Self::Power(a) => {
                let s = if (a - a.round()).abs() < 1e-9 {
                    format!("{}", a.round() as i64)
                } else {
                    let raw = format!("{a:.4}");
                    let trimmed = raw.trim_end_matches('0').trim_end_matches('.');
                    trimmed
                        .strip_prefix("0.")
                        .map_or_else(|| trimmed.to_string(), |rest| format!(".{rest}"))
                };
                format!("power({s})")
            }
        }
    }
}

/// Strict Cholesky positive-definiteness check for a symmetric `dim x dim` matrix.
fn is_pos_def_sym(a: &[f64], dim: usize) -> bool {
    if dim == 0 {
        return true;
    }
    let mut l = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            if !sum.is_finite() {
                return false;
            }
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                if sum <= 1e-10 {
                    return false;
                }
                l[i * dim + j] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }
    true
}

/// Inverses of the panels' working correlation matrices `R[tidxs, tidxs]` for one fixed `R`:
/// panels observed at the same times share one.
struct PanelCorrInverse<'a> {
    r_mat: &'a [f64],
    t_dim: usize,
    /// Whether `R` is positive definite. If not, observations that do not fit to the others count
    /// for nothing, as in Stata.
    is_sound: bool,
    /// What `R` is made of. Long panels need no matrix then.
    known_form: Option<PanelCorrelation>,
    /// The inverse for the panels that are observed at all times, if it is known already
    of_all: Option<Vec<f64>>,
    known: HashMap<&'a [usize], Vec<f64>>,
    stored: usize,
}

impl<'a> PanelCorrInverse<'a> {
    /// Most values kept at once (32 MiB).
    const MAX_STORED: usize = 1 << 22;

    fn new(
        r_mat: &'a [f64],
        t_dim: usize,
        known_form: Option<PanelCorrelation>,
        is_sound: bool,
    ) -> Self {
        Self {
            r_mat,
            t_dim,
            is_sound,
            known_form,
            of_all: None,
            known: HashMap::new(),
            stored: 0,
        }
    }

    /// `R^-1` for a panel observed at time indices `tidxs`, as [`Self::get`].
    fn of_panel(&mut self, tidxs: &'a [usize]) -> Result<PanelInverse<'_>, SessionError> {
        let is_long = tidxs.len() > LONGEST_AS_MATRIX;
        match self.known_form {
            Some(form) if is_long && self.is_sound => return Ok(PanelInverse::Known(form)),
            Some(PanelCorrelation::Ar1(rho)) if is_long && (rho.is_nan() || rho.abs() >= 1.0) => {
                return Ok(PanelInverse::OfFirst);
            }
            _ => {}
        }
        if self.of_all.is_some() && tidxs.iter().copied().eq(0..self.t_dim) {
            return Ok(PanelInverse::Matrix(self.of_all.as_deref().unwrap_or(&[])));
        }
        self.get(tidxs).map(PanelInverse::Matrix)
    }

    /// Inverse for a panel observed at time indices `tidxs`
    fn get(&mut self, tidxs: &'a [usize]) -> Result<&[f64], SessionError> {
        if !self.known.contains_key(tidxs) {
            let m = tidxs.len();
            let r_i: Vec<f64> = match self.known_form {
                Some(form) if m > LONGEST_AS_MATRIX => form.matrix(m),
                _ => tidxs
                    .iter()
                    .flat_map(|&a| tidxs.iter().map(move |&b| (a, b)))
                    .map(|(a, b)| self.r_mat[a * self.t_dim + b])
                    .collect(),
            };
            let r_inv = if self.is_sound {
                invert_sym(&r_i, m)
            } else {
                Some(sym_invsym_pivoted(&r_i, m).0)
            };
            let Some(r_inv) = r_inv else {
                return Err(SessionError::runtime(
                    430,
                    "estimates diverging (correlation matrix singular)",
                ));
            };
            if self.stored + r_inv.len() > Self::MAX_STORED {
                self.known.clear();
                self.stored = 0;
            }
            self.stored += r_inv.len();
            self.known.insert(tidxs, r_inv);
        }
        Ok(&self.known[tidxs])
    }
}

/// `R^-1` of a panel
#[derive(Clone, Copy)]
enum PanelInverse<'a> {
    Matrix(&'a [f64]),
    Known(PanelCorrelation),
    /// Only the first observation counts: no other fits to it.
    OfFirst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GeeCorr {
    Independent,
    Exchangeable,
    Ar1,
    Unstructured,
}

impl GeeCorr {
    fn stata_name(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Exchangeable => "exchangeable",
            Self::Ar1 => "AR(1)",
            Self::Unstructured => "unstructured",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum GeeScaleMode {
    Default,
    X2,
    Phi,
    Fixed(f64),
}

fn parse_gee_family(raw: &str) -> Result<GeeFamily, SessionError> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    let Some(first) = parts.first() else {
        return Err(SessionError::syntax("family() requires an argument"));
    };
    let lower = first.to_ascii_lowercase();
    if abbrev(&lower, "gaussian", 3) || abbrev(&lower, "normal", 3) {
        Ok(GeeFamily::Gaussian)
    } else if abbrev(&lower, "binomial", 3) {
        let m = if let Some(s) = parts.get(1) {
            s.parse::<f64>()
                .map_err(|_| SessionError::not_implemented(format!("xtgee family(binomial {s})")))?
        } else {
            1.0
        };
        Ok(GeeFamily::Binomial(m))
    } else if abbrev(&lower, "poisson", 3) {
        Ok(GeeFamily::Poisson)
    } else if abbrev(&lower, "nbinomial", 2) {
        let k = if let Some(s) = parts.get(1) {
            s.parse::<f64>()
                .map_err(|_| SessionError::runtime(198, format!("invalid nbinomial k: {s}")))?
        } else {
            1.0
        };
        if !k.is_finite() || k <= 0.0 {
            return Err(SessionError::runtime(
                198,
                "nbinomial dispersion parameter k must be strictly positive",
            ));
        }
        Ok(GeeFamily::NBinomial(k))
    } else if abbrev(&lower, "gamma", 3) {
        Ok(GeeFamily::Gamma)
    } else if abbrev(&lower, "igaussian", 3) {
        Ok(GeeFamily::IGaussian)
    } else {
        Err(SessionError::runtime(
            198,
            format!("family({raw}) not allowed"),
        ))
    }
}

fn parse_gee_link(raw: &str) -> Result<GeeLink, SessionError> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    let Some(first) = parts.first() else {
        return Err(SessionError::syntax("link() requires an argument"));
    };
    let lower = first.to_ascii_lowercase();
    if abbrev(&lower, "identity", 3) {
        Ok(GeeLink::Identity)
    } else if abbrev(&lower, "logit", 4) {
        Ok(GeeLink::Logit)
    } else if abbrev(&lower, "probit", 3) {
        Ok(GeeLink::Probit)
    } else if abbrev(&lower, "cloglog", 3) {
        Ok(GeeLink::Cloglog)
    } else if lower == "log" {
        Ok(GeeLink::Log)
    } else if abbrev(&lower, "nbinomial", 2) {
        Ok(GeeLink::NBinomial(1.0))
    } else if abbrev(&lower, "reciprocal", 3) {
        Ok(GeeLink::Reciprocal)
    } else if abbrev(&lower, "power", 3) {
        let a = parts
            .get(1)
            .ok_or_else(|| SessionError::syntax("link(power #) requires a number"))?
            .parse::<f64>()
            .map_err(|_| SessionError::runtime(198, format!("invalid power link: {raw}")))?;
        Ok(GeeLink::Power(a))
    } else {
        Err(SessionError::runtime(
            198,
            format!("link({raw}) not allowed"),
        ))
    }
}

fn parse_gee_corr(raw: &str) -> Result<GeeCorr, SessionError> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    let Some(first) = parts.first() else {
        return Err(SessionError::syntax("corr() requires an argument"));
    };
    let lower = first.to_ascii_lowercase();
    if abbrev(&lower, "independent", 3) {
        Ok(GeeCorr::Independent)
    } else if abbrev(&lower, "exchangeable", 3) {
        Ok(GeeCorr::Exchangeable)
    } else if lower == "ar1" || (lower == "ar" && parts.get(1).copied() == Some("1")) {
        Ok(GeeCorr::Ar1)
    } else if abbrev(&lower, "unstructured", 3) {
        Ok(GeeCorr::Unstructured)
    } else {
        Err(SessionError::not_implemented(format!("xtgee corr({raw})")))
    }
}

/// Execute `xtgee depvar [indepvars] [if] [in] [weight], [family() link() corr() vce() scale() nmp offset() exposure() noconstant eform iterate()]`.
pub fn exec_xtgee(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        run_xtgee_engine(session, rest, None, None, None, None)
    })
}

/// Largest number of rows of a matrix of results in Stata/SE, and so of `e(R)`.
const MOST_TIMES: usize = 11_000;

/// A panel in the estimating equations of `xtgee`. The rows of `S` are those of the regressors times
/// `facs`, and `z` are the standardized residuals.
#[derive(Clone, Copy)]
struct GeePanel<'a> {
    x: &'a [f64],
    px: usize,
    rows: &'a [usize],
    /// The columns that are not zero in the whole panel, and its rows with these columns only
    own: Option<(&'a [u32], &'a [f64])>,
    facs: &'a [f64],
    z: &'a [f64],
    weight: f64,
}

impl<'a> GeePanel<'a> {
    fn new(
        (x, px): (&'a [f64], usize),
        rows: &'a [usize],
        own: Option<(&'a [u32], &'a [f64])>,
        facs: &'a [f64],
        z: &'a [f64],
        weight: f64,
    ) -> Self {
        let own = own.filter(|_| small(facs) && small(&[weight]));
        Self {
            x,
            px,
            rows,
            own,
            facs,
            z,
            weight,
        }
    }

    /// The panel and the correlation with which it counts, if that takes no matrix.
    fn without_matrix<'r>(
        self,
        inverse: PanelInverse<'r>,
    ) -> Result<(Self, PanelCorrelation), &'r [f64]> {
        match inverse {
            PanelInverse::Matrix(r_inv) => Err(r_inv),
            PanelInverse::Known(corr) => Ok((self, corr)),
            PanelInverse::OfFirst => {
                let first = Self {
                    rows: &self.rows[..1],
                    own: None,
                    facs: &self.facs[..1],
                    z: &self.z[..1],
                    ..self
                };
                Ok((first, PanelCorrelation::Independent))
            }
        }
    }

    /// Adds `S' R^-1 S` to `h` and `S' R^-1 z` to `g`, both times the weight.
    fn add_equations(&self, inverse: PanelInverse<'_>, h: &mut [f64], g: &mut [f64]) {
        let (px, m, weight) = (self.px, self.rows.len(), self.weight);
        if px == 0 {
            return;
        }
        let r_inv = match self.without_matrix(inverse) {
            Ok((panel, corr)) => return panel.add_equations_of(corr, h, g),
            Err(r_inv) => r_inv,
        };
        let rinv_z = &mat_vec(r_inv, self.z, m);
        // Whole rows, because some processors round the product of narrow ones differently.
        let mut s = vec![0.0; m * px];
        if let Some((cols, values)) = self.own.filter(|_| small(rinv_z) && small(r_inv)) {
            let k = cols.len().max(1);
            let rows = s.chunks_exact_mut(px).zip(values.chunks_exact(k));
            for ((s, values), fac) in rows.zip(self.facs) {
                for (&c, x) in cols.iter().zip(values) {
                    s[c as usize] = fac * x;
                }
            }
            let rinv_s = matmul(r_inv, &s, m, m, px);
            let of_own = |all: &[f64]| -> Vec<f64> {
                let rows = all.chunks_exact(px);
                rows.flat_map(|row| cols.iter().map(|&c| row[c as usize]))
                    .collect()
            };
            let (s, rinv_s) = (of_own(&s), of_own(&rinv_s));
            for (s, rz) in s.chunks_exact(k).zip(rinv_z) {
                let rz = weight * rz;
                for (&c, s) in cols.iter().zip(s) {
                    g[c as usize] += s * rz;
                }
            }
            add_products(h, px, Some(cols), (&s, &rinv_s), |_| weight);
            return;
        }
        for ((s, &row), fac) in s.chunks_exact_mut(px).zip(self.rows).zip(self.facs) {
            let x = &self.x[row * px..][..px];
            s.iter_mut().zip(x).for_each(|(s, x)| *s = fac * x);
        }
        let rinv_s = matmul(r_inv, &s, m, m, px);
        for (s, rz) in s.chunks_exact(px).zip(rinv_z) {
            let rz = weight * rz;
            g.iter_mut().zip(s).for_each(|(g, s)| *g += s * rz);
        }
        add_products(h, px, None, (&s, &rinv_s), |_| weight);
    }

    /// [`Self::add_equations`] in one pass over the rows.
    fn add_equations_of(&self, corr: PanelCorrelation, h: &mut [f64], g: &mut [f64]) {
        let (cols, s, z) = self.whitened(corr, self.weight);
        let k = cols.map_or(self.px, <[u32]>::len);
        if k == 0 {
            return;
        }
        for (s, z) in s.chunks_exact(k).zip(&z) {
            let z = self.weight * z;
            match cols {
                Some(cols) => (cols.iter().zip(s)).for_each(|(&c, s)| g[c as usize] += s * z),
                None => g.iter_mut().zip(s).for_each(|(g, s)| *g += s * z),
            }
        }
        add_products(h, self.px, cols, (&s, &s), |_| self.weight);
    }

    /// The rows of `S`, with the returned columns only, and `z`, so that the products of the two
    /// add up to `S' R^-1 z`. The products get `factor`.
    fn whitened(
        &self,
        corr: PanelCorrelation,
        factor: f64,
    ) -> (Option<&'a [u32]>, Vec<f64>, Vec<f64>) {
        let own = self.own.filter(|_| small(self.z) && small(&[factor]));
        let cols = own.map(|(cols, _)| cols);
        let k = cols.map_or(self.px, <[u32]>::len);
        // An exchangeable correlation adds a row.
        let mut s = Vec::with_capacity((self.rows.len() + 1) * k);
        if k == 0 {
            return (cols, s, Vec::new());
        }
        if let Some((_, values)) = own {
            for (values, fac) in values.chunks_exact(k).zip(self.facs) {
                s.extend(values.iter().map(|x| fac * x));
            }
        } else {
            for (&row, fac) in self.rows.iter().zip(self.facs) {
                s.extend(self.x[row * k..][..k].iter().map(|x| fac * x));
            }
        }
        corr.whiten(&mut s, k);
        let mut z = self.z.to_vec();
        corr.whiten(&mut z, 1);
        (cols, s, z)
    }

    /// Adds `factor u u'` to `meat`, where `u` is `S' R^-1 z`.
    fn add_outer_score(&self, inverse: PanelInverse<'_>, factor: f64, meat: &mut [f64]) {
        let r_inv = match self.without_matrix(inverse) {
            Ok((panel, corr)) => {
                let (cols, s, z) = panel.whitened(corr, factor);
                let k = cols.map_or(self.px, <[u32]>::len);
                let mut u = vec![0.0; k];
                for (s, z) in s.chunks_exact(k.max(1)).zip(&z) {
                    u.iter_mut().zip(s).for_each(|(u, s)| *u += s * z);
                }
                return add_products(meat, self.px, cols, (&u, &u), |_| factor);
            }
            Err(r_inv) => r_inv,
        };
        let rinv_z = &mat_vec(r_inv, self.z, self.z.len());
        let own = self.own.filter(|_| small(rinv_z) && small(&[factor]));
        let cols = own.map(|(cols, _)| cols);
        let mut u = vec![0.0; cols.map_or(self.px, <[u32]>::len)];
        for (at, (&row, (fac, rz))) in (self.rows.iter())
            .zip(self.facs.iter().zip(rinv_z))
            .enumerate()
        {
            let x = match own {
                Some((cols, values)) => &values[at * cols.len()..][..cols.len()],
                None => &self.x[row * self.px..][..self.px],
            };
            u.iter_mut().zip(x).for_each(|(u, x)| *u += fac * x * rz);
        }
        add_products(meat, self.px, cols, (&u, &u), |_| factor);
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn run_xtgee_engine(
    session: &mut StataSession,
    rest: &str,
    default_family: Option<GeeFamily>,
    default_link: Option<GeeLink>,
    default_corr: Option<GeeCorr>,
    cmd2_override: Option<&str>,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut family = default_family.unwrap_or(GeeFamily::Gaussian);
    let mut link_opt = default_link;
    let mut corr = default_corr.unwrap_or(GeeCorr::Exchangeable);
    let mut scale_mode = GeeScaleMode::Default;
    let mut nmp = false;
    let mut rgf = false;
    let mut noconstant = false;
    let mut offset_var: Option<String> = None;
    let mut exposure_var: Option<String> = None;
    let mut max_iter = 100usize;
    let mut force_opt = false;
    let mut i_override: Option<String> = None;
    let mut t_override: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::<String, String>::default();
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "family", 1) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("family() requires an argument"))?;
            family = parse_gee_family(v)?;
        } else if abbrev(&lower, "link", 1) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("link() requires an argument"))?;
            link_opt = Some(parse_gee_link(v)?);
        } else if abbrev(&lower, "corr", 1) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("corr() requires an argument"))?;
            corr = parse_gee_corr(v)?;
        } else if abbrev(&lower, "scale", 2) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("scale() requires an argument"))?
                .trim()
                .to_ascii_lowercase();
            if v == "x2" {
                scale_mode = GeeScaleMode::X2;
            } else if v == "phi" {
                scale_mode = GeeScaleMode::Phi;
            } else if let Ok(val) = v.parse::<f64>()
                && val > 0.0
            {
                scale_mode = GeeScaleMode::Fixed(val);
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("scale({v}) not allowed"),
                ));
            }
        } else if lower == "nmp" && arg.is_none() {
            nmp = true;
        } else if lower == "rgf" && arg.is_none() {
            rgf = true;
        } else if lower == "force" && arg.is_none() {
            force_opt = true;
        } else if lower == "pa" && arg.is_none() && cmd2_override.is_some() {
            // Accepted pass-through when dispatched from `xt*, pa`
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            noconstant = true;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?
                .trim();
            offset_var = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "exposure", 3) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("exposure() requires a variable"))?
                .trim();
            exposure_var = Some(resolve_single_var(session, v));
        } else if lower == "i" && arg.is_some() {
            i_override = arg.clone();
        } else if lower == "t" && arg.is_some() {
            t_override = arg.clone();
        } else if lower == "vce" {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            vce_builder.set_vce(a.to_string())?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
        } else if (lower == "eform" || lower == "or" || lower == "irr") && arg.is_none() {
            display.eform = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
        } else if abbrev(&lower, "technique", 4) {
            return Err(SessionError::runtime(198, "option technique() not allowed"));
        } else if is_ignorable_ml_option(&lower) || lower == "nodisplay" || lower == "asis" {
        } else if abbrev(&lower, "constraints", 4) {
            return Err(SessionError::not_implemented("xtgee constraints()"));
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if offset_var.is_some() && exposure_var.is_some() {
        return Err(SessionError::runtime(
            198,
            "options offset() and exposure() may not be combined",
        ));
    }

    if try_replay_xt(session, "xtgee", cmd2_override, main_raw, level, display)? {
        return Ok(());
    }

    let link = match link_opt.unwrap_or_else(|| family.default_link()) {
        GeeLink::NBinomial(_) => match family {
            GeeFamily::NBinomial(k) => GeeLink::NBinomial(k),
            _ => {
                return Err(SessionError::runtime(
                    198,
                    "link(nbinomial) requires family(nbinomial)",
                ));
            }
        },
        other => other,
    };
    let panel_var = require_panel_var(session, i_override.as_deref())?;
    // Black-box Stata 19.5: other correlations neither read the time nor declare that of `t()`. So
    // rows without a time stay, and the time may be lost.
    let needs_time = matches!(corr, GeeCorr::Ar1 | GeeCorr::Unstructured);
    let time_var_opt = match &t_override {
        Some(raw) if !needs_time => match resolve_varlist(session.dataset(), raw, false)?.len() {
            0 => return Err(SessionError::runtime(100, "varlist required")),
            1 => None,
            _ => return Err(SessionError::runtime(103, "too many variables specified")),
        },
        Some(raw) => Some(require_time_var(session, Some(raw))?),
        None => session
            .dataset()
            .ts_var()
            .filter(|_| needs_time)
            .map(str::to_string),
    };
    if needs_time && time_var_opt.is_none() && !force_opt {
        return Err(SessionError::runtime(
            459,
            "time variable not set; use xtset varname timevar",
        ));
    }

    let raw_vce = vce_builder.finish(|| "robust".to_string(), |c| format!("cluster {c}"));
    let mut is_robust = false;
    if let Some(ref v_str) = raw_vce {
        let low = v_str.trim().to_ascii_lowercase();
        if abbrev(&low, "conventional", 4) {
            is_robust = false;
        } else if abbrev(&low, "robust", 1) {
            is_robust = true;
        } else {
            return Err(SessionError::runtime(
                198,
                format!("vce({v_str}) not allowed"),
            ));
        }
    }

    let mut extra_num = Vec::new();
    if let Some(ref o) = offset_var {
        extra_num.push(o.clone());
    }
    if let Some(ref e) = exposure_var {
        extra_num.push(e.clone());
    }
    if let Some(ref tv) = time_var_opt {
        extra_num.push(tv.clone());
    }
    let extra_any = vec![panel_var.clone()];

    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: !noconstant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[
                WeightKind::Frequency,
                WeightKind::Importance,
                WeightKind::Probability,
            ],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    if data.weight.as_ref().map(|w| w.kind) == Some(WeightKind::Probability) {
        if let Some(ref v_str) = raw_vce
            && abbrev(&v_str.trim().to_ascii_lowercase(), "conventional", 4)
        {
            return Err(SessionError::runtime(
                198,
                "vce(conventional) not allowed with pweights",
            ));
        }
        is_robust = true;
    }

    let n_full = data.sample.n_kept();
    let mut layout =
        build_panel_layout(session, &panel_var, time_var_opt.as_deref(), &data.sample)?;
    check_panel_weights_constant(
        &layout,
        &data.w,
        data.weight.as_ref().map(|w| w.kind).is_some(),
    )?;

    // For `corr(ar1)`: drop singleton panels (`T_i < 2`) both with and without `force`. Without
    // `force` also drop panels with a spacing other than the most frequent one, whatever `delta()`
    // is. Of equally frequent spacings Stata takes the smallest.
    let mut esample_mask = data.sample.kept_mask();
    let active_rows: Vec<usize> = if matches!(corr, GeeCorr::Ar1) {
        let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
        for pair in layout.panels.iter().flat_map(|pg| pg.times.windows(2)) {
            *counts.entry((pair[1] - pair[0]).to_bits()).or_default() += 1;
        }
        let spacing = counts
            .iter()
            .rev()
            .max_by_key(|&(_, count)| count)
            .map(|(&bits, _)| bits);
        let mut kept_panels = Vec::with_capacity(layout.panels.len());
        let mut rows_out = Vec::new();
        for pg in layout.panels {
            let ok_len = pg.rows.len() >= 2;
            let equally_spaced = force_opt
                || pg
                    .times
                    .windows(2)
                    .all(|pair| Some((pair[1] - pair[0]).to_bits()) == spacing);
            if ok_len && equally_spaced {
                let mut new_rows = Vec::with_capacity(pg.rows.len());
                for &old_r in &pg.rows {
                    let new_r = rows_out.len();
                    rows_out.push(old_r);
                    new_rows.push(new_r);
                }
                kept_panels.push(PanelGroup {
                    key: pg.key,
                    label: pg.label,
                    rows: new_rows,
                    times: pg.times,
                });
            } else {
                for &old_r in &pg.rows {
                    esample_mask[data.sample.kept_rows()[old_r]] = false;
                }
            }
        }
        if kept_panels.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        let n_g_new = kept_panels.len();
        let g_min_new = kept_panels.iter().map(|p| p.rows.len()).min().unwrap_or(0) as f64;
        let g_max_new = kept_panels.iter().map(|p| p.rows.len()).max().unwrap_or(0) as f64;
        let g_avg_new = (rows_out.len() as f64) / (n_g_new.max(1) as f64);
        layout.panels = kept_panels;
        layout.n_g = n_g_new;
        layout.g_min = g_min_new;
        layout.g_max = g_max_new;
        layout.g_avg = g_avg_new;
        rows_out
    } else {
        (0..n_full).collect()
    };
    let n = active_rows.len();

    let mut off = vec![0.0; n];
    if let Some(ref ov) = offset_var {
        let full_off = extract_numeric_vec(session.dataset(), ov, data.sample.kept_rows())?;
        for (i, &r) in active_rows.iter().enumerate() {
            off[i] = full_off[r];
        }
    } else if let Some(ref ev) = exposure_var {
        let evs = extract_numeric_vec(session.dataset(), ev, data.sample.kept_rows())?;
        for (i, &r) in active_rows.iter().enumerate() {
            if evs[r] <= 0.0 {
                return Err(SessionError::runtime(
                    459,
                    format!("exposure variable {ev} must be strictly positive"),
                ));
            }
            off[i] = evs[r].ln();
        }
    }

    let kept = screen_collinear(&mut data.expanded, &active_rows, &data.w, !noconstant);
    let px = kept.len();
    let x = gather_x(&data.expanded, &active_rows, &kept);
    let x_rows = DesignRows::of(&x[..], n, px, likelihood_threads(n, session));
    let panel_rows = layout.panels.iter().map(|pg| &pg.rows[..]);
    let x_columns = PanelColumns::of(&x_rows, px, panel_rows);
    let y: Vec<f64> = active_rows.iter().map(|&r| data.y[r]).collect();
    let w_act: Vec<f64> = active_rows.iter().map(|&r| data.w[r]).collect();
    let bin_m = match family {
        GeeFamily::Binomial(m) => {
            if m <= 0.0 {
                return Err(SessionError::runtime(
                    198,
                    "binomial denominator must be positive",
                ));
            }
            for &yv in &y {
                if yv < 0.0 || yv > m {
                    return Err(SessionError::runtime(
                        499,
                        format!(
                            "values of {} must be between 0 and {m} for binomial({m}) family",
                            data.depvar
                        ),
                    ));
                }
            }
            m
        }
        GeeFamily::Poisson | GeeFamily::NBinomial(_) => {
            for &yv in &y {
                if yv < 0.0 {
                    return Err(SessionError::runtime(
                        499,
                        format!("dependent variable {} must be nonnegative", data.depvar),
                    ));
                }
            }
            1.0
        }
        GeeFamily::Gamma | GeeFamily::IGaussian => {
            for &yv in &y {
                if yv < 0.0 {
                    return Err(SessionError::runtime(
                        499,
                        format!("dependent variable {} must be nonnegative", data.depvar),
                    ));
                }
            }
            1.0
        }
        GeeFamily::Gaussian => 1.0,
    };

    // `e(R)` of `unstructured` has a row for each time in the data. The other structures index a
    // panel's observations by position: `independent` and `exchangeable` do not depend on time,
    // and `ar1` keeps only equally spaced panels without `force`.
    let mut time_grid: Vec<f64> = Vec::new();
    let mut panel_tidx: Vec<Vec<usize>> = Vec::with_capacity(layout.n_g);
    if matches!(corr, GeeCorr::Unstructured) && time_var_opt.is_some() {
        let mut tset: BTreeSet<u64> = BTreeSet::new();
        for pg in &layout.panels {
            for &t in &pg.times {
                let norm = if t == 0.0 { 0.0 } else { t };
                if tset.insert(norm.to_bits()) {
                    time_grid.push(norm);
                }
            }
        }
        time_grid.sort_by(|a, b| a.total_cmp(b));
        for pg in &layout.panels {
            let idxs = pg
                .times
                .iter()
                .map(|&t| {
                    let norm = if t == 0.0 { 0.0 } else { t };
                    time_grid
                        .iter()
                        .position(|&g| g.to_bits() == norm.to_bits())
                        .unwrap_or(0)
                })
                .collect();
            panel_tidx.push(idxs);
        }
    } else {
        let tmax = layout
            .panels
            .iter()
            .map(|p| p.rows.len())
            .max()
            .unwrap_or(1);
        time_grid = (0..tmax).map(|k| k as f64).collect();
        for pg in &layout.panels {
            panel_tidx.push((0..pg.rows.len()).collect());
        }
    }
    let t_dim = time_grid.len().max(1);
    if t_dim > MOST_TIMES {
        return Err(SessionError::runtime(
            915,
            format!("unable to allocate matrix: the working correlation has {t_dim} rows"),
        ));
    }

    // Starting values: for canonical NB link (`eta < 0` strictly required), start at the
    // valid constant-only intercept so no observation crosses `eta >= 0`; otherwise link OLS.
    let mut beta = if let GeeLink::NBinomial(alpha) = link {
        let mut b0 = vec![0.0; px];
        let y_bar = (y.iter().sum::<f64>() / (n.max(1) as f64)).max(0.1);
        let kv = 1.0 / alpha.max(1e-12);
        let eta0 = (y_bar / (y_bar + kv)).ln();
        if let Some(ci) = kept.iter().position(|&c| {
            matches!(
                data.expanded.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        }) {
            b0[ci] = eta0;
        }
        b0
    } else {
        let y_eta0: Vec<f64> = (0..n)
            .map(|i| link.init_eta(y[i], bin_m) - off[i])
            .collect();
        weighted_ols(&x, &y_eta0, &w_act, n, px).unwrap_or_else(|| vec![0.0; px])
    };

    // Helper: damp step so `eta < -1e-5` everywhere when `GeeLink::NBinomial` is active
    let damp_nb_step = |cur_b: &[f64], step: &[f64], mut damp: f64| -> f64 {
        if matches!(link, GeeLink::NBinomial(_)) {
            for _ in 0..30 {
                let all_neg = (0..n).all(|i| {
                    let mut eta = off[i];
                    for j in 0..px {
                        eta += x[i * px + j] * (cur_b[j] + damp * step[j]);
                    }
                    eta < -1e-5
                });
                if all_neg {
                    break;
                }
                damp *= 0.5;
            }
        }
        damp
    };

    // Step 1: Fit independent GLM first (gives exact clean starting point for GEE)
    for _ in 0..40 {
        let mut h = vec![0.0; px * px];
        let mut g = vec![0.0; px];
        let index = x_rows.index(&beta);
        let mut products = x_rows.products(&x_rows, ordered_products::Cells::All);
        for i in 0..n {
            let eta = index.at(i, off[i]);
            let (mu, dmu) = link.inv_and_deriv(eta, bin_m);
            let var = family.variance(mu).max(1e-12);
            let wi = w_act[i];
            let wt = wi * (dmu * dmu) / var;
            let gr = wi * dmu * (y[i] - mu) / var;
            x_rows.add_row(i, gr, 1.0, &mut g);
            products.add(i, wt);
        }
        products.finish(&mut h, px);
        let Some(h_inv) = invert_sym(&h, px) else {
            break;
        };
        let step = mat_vec(&h_inv, &g, px);
        let max_s = step.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);
        let init_damp = if matches!(link, GeeLink::Identity) {
            1.0
        } else if max_s > 5.0 {
            5.0 / max_s
        } else {
            1.0
        };
        let damp = damp_nb_step(&beta, &step, init_damp);
        for j in 0..px {
            beta[j] += damp * step[j];
        }
        let beta_scale = beta
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-30);
        let rel_step = (0..px)
            .map(|j| (damp * step[j]).abs() / beta[j].abs().max(1e-6 * beta_scale).max(1e-30))
            .fold(0.0_f64, f64::max);
        if rel_step < 1e-10 {
            break;
        }
    }

    // Step 2: Full GEE IRLS with working correlation matrix R
    let wkind = data.weight.as_ref().map(|w| w.kind);
    let sum_w_act: f64 = w_act.iter().sum();
    let n_posted = if wkind == Some(WeightKind::Frequency) {
        sum_w_act
    } else {
        n as f64
    };
    let n_g_posted: f64 = if wkind == Some(WeightKind::Frequency)
        || (wkind == Some(WeightKind::Importance) && !is_robust)
    {
        layout
            .panels
            .iter()
            .map(|pg| w_act[pg.rows[0]])
            .sum::<f64>()
    } else {
        layout.n_g as f64
    };
    // The part of `R` that is needed as a matrix. All of it is posted at the end.
    let r_dim = match corr {
        GeeCorr::Unstructured => t_dim,
        _ => t_dim.min(LONGEST_AS_MATRIX),
    };
    let mut r_mat = Vec::new();
    let mut known_form = None;
    let mut h_final = vec![0.0; px * px];
    let mut converged = false;
    // Whether there is a correlation matrix with the last estimates. Stata goes on without one,
    // since later steps may have one, and gives up if there is still none at the end.
    let mut is_possible = true;
    let mut iters = 0usize;

    for iter in 0..max_iter.max(1) {
        iters = iter + 1;
        is_possible = true;
        // Compute mu, dmu, sqrt(V(mu)), Pearson residuals
        let mut mu_v = vec![0.0; n];
        let mut dmu_v = vec![0.0; n];
        let mut sd_v = vec![0.0; n];
        let mut r_gee = vec![0.0; n];
        let mut r_pear = vec![0.0; n];
        let mut sum_r2 = 0.0;
        let index = x_rows.index(&beta);
        for i in 0..n {
            let eta = index.at(i, off[i]);
            let (mu, dmu) = link.inv_and_deriv(eta, bin_m);
            let var = family.variance(mu).max(1e-12);
            let sd = var.sqrt();
            let rg = (y[i] - mu) / sd;
            let mu_p = match link {
                GeeLink::NBinomial(alpha) => {
                    let e = eta.clamp(-30.0, -1e-7).exp();
                    alpha.max(1e-12) * e / (1.0 - e).max(1e-12)
                }
                _ => mu,
            };
            let pvar = family.pearson_variance(mu_p).max(1e-12);
            let rp = (y[i] - mu_p) / pvar.sqrt();
            mu_v[i] = mu;
            dmu_v[i] = dmu;
            sd_v[i] = sd;
            r_gee[i] = rg;
            r_pear[i] = rp;
            sum_r2 += w_act[i] * rp * rp;
        }

        // Dispersion phi: Stata divides weighted Pearson chi2 by `sum(w)` (or `sum(w) - px` with `nmp`).
        let phi_denom = if nmp {
            (sum_w_act - px as f64).max(1.0)
        } else {
            sum_w_act.max(1.0)
        };
        let phi_x2 = (sum_r2 / phi_denom).max(1e-300);
        // The squares of such residuals are too large for a number.
        if !sum_r2.is_finite() {
            return Err(SessionError::runtime(430, "estimates diverging"));
        }

        // Estimate working correlation R (Stata normalizes cross-products by `phi_x2`)
        known_form = match corr {
            GeeCorr::Independent => Some(PanelCorrelation::Independent),
            GeeCorr::Exchangeable => {
                let mut num = 0.0;
                let mut pairs = 0.0;
                for pg in &layout.panels {
                    let wp = w_act[pg.rows[0]];
                    let m = pg.rows.len();
                    if m < 2 {
                        continue;
                    }
                    let mut sr = 0.0;
                    let mut sr2 = 0.0;
                    for &row in &pg.rows {
                        sr += r_pear[row];
                        sr2 += r_pear[row] * r_pear[row];
                    }
                    num += wp * 0.5 * (sr * sr - sr2);
                    pairs += wp * 0.5 * (m * (m - 1)) as f64;
                }
                if pairs <= 0.0 {
                    return Err(SessionError::runtime(
                        430,
                        "estimates diverging (insufficient within-panel pairs for exchangeable correlation)",
                    ));
                }
                let denom_p = if nmp {
                    (pairs - px as f64).max(1.0)
                } else {
                    pairs.max(1.0)
                };
                let alpha = num / (phi_x2 * denom_p);
                // No later step finds a way back from here.
                if alpha.is_nan() || alpha >= 1.0 {
                    return Err(SessionError::runtime(
                        430,
                        "estimates diverging (correlation matrix not positive definite)",
                    ));
                }
                // The lowest correlation that all pairs of so many observations can have.
                let least = -1.0 / t_dim.saturating_sub(1).max(1) as f64;
                is_possible = alpha > least;
                let alpha = if is_possible { alpha } else { 0.99 * least };
                Some(PanelCorrelation::Exchangeable(alpha))
            }
            GeeCorr::Ar1 => {
                // Stata xtgee corr(ar1): `rho = sum(w_i * r_{t} * r_{t-1}) / (phi_x2 * (pairs - nmp*px))`
                let mut num = 0.0;
                let mut pairs = 0.0;
                for pg in &layout.panels {
                    let wp = w_act[pg.rows[0]];
                    for k in 1..pg.rows.len() {
                        let ra = r_pear[pg.rows[k - 1]];
                        let rb = r_pear[pg.rows[k]];
                        num += wp * ra * rb;
                        pairs += wp;
                    }
                }
                let denom_p = if nmp {
                    (pairs - px as f64).max(1.0)
                } else {
                    pairs.max(1.0)
                };
                Some(PanelCorrelation::Ar1(num / (phi_x2 * denom_p)))
            }
            GeeCorr::Unstructured => {
                let mut num = vec![0.0; t_dim * t_dim];
                let mut cnt = vec![0.0; t_dim * t_dim];
                for (p_idx, pg) in layout.panels.iter().enumerate() {
                    let wp = w_act[pg.rows[0]];
                    let tidxs = &panel_tidx[p_idx];
                    for a in 0..pg.rows.len() {
                        let ta = tidxs[a];
                        let ra = r_pear[pg.rows[a]];
                        for b in (a + 1)..pg.rows.len() {
                            let tb = tidxs[b];
                            let rb = r_pear[pg.rows[b]];
                            num[ta * t_dim + tb] += wp * ra * rb;
                            cnt[ta * t_dim + tb] += wp;
                        }
                    }
                }
                r_mat = PanelCorrelation::Independent.matrix(t_dim);
                for a in 0..t_dim {
                    for b in (a + 1)..t_dim {
                        let c = cnt[a * t_dim + b];
                        if c > 0.0 {
                            let denom_c = if nmp { (c - px as f64).max(1.0) } else { c };
                            let v = (num[a * t_dim + b] / (phi_x2 * denom_c)).clamp(-1.0, 1.0);
                            r_mat[a * t_dim + b] = v;
                            r_mat[b * t_dim + a] = v;
                        }
                    }
                }
                None
            }
        };
        if let Some(form) = known_form {
            r_mat = form.matrix(r_dim);
        }
        let mut of_all = None;
        let is_sound = if let Some(form) = known_form {
            form.is_positive_definite(t_dim)
        } else {
            let (inverse, rank) = sym_invsym_pivoted(&r_mat, r_dim);
            of_all = (rank < r_dim).then_some(inverse);
            of_all.is_none()
        };
        is_possible &= is_sound;

        // Accumulate GEE Fisher information H and score g
        let mut h = vec![0.0; px * px];
        let mut g = vec![0.0; px];
        let mut panel_corr = PanelCorrInverse::new(&r_mat, r_dim, known_form, is_sound);
        panel_corr.of_all = of_all;
        for (p_idx, pg) in layout.panels.iter().enumerate() {
            let wp = w_act[pg.rows[0]];
            let r_inv = panel_corr.of_panel(&panel_tidx[p_idx])?;
            let facs: Vec<f64> = pg.rows.iter().map(|&row| dmu_v[row] / sd_v[row]).collect();
            let z_i: Vec<f64> = pg.rows.iter().map(|&row| r_gee[row]).collect();
            let own = x_columns.as_ref().map(|x| x.panel(p_idx));
            GeePanel::new((&x, px), &pg.rows, own, &facs, &z_i, wp)
                .add_equations(r_inv, &mut h, &mut g);
        }
        symmetrize(&mut h, px);
        h_final = h.clone();
        let h_inv = if is_pos_def_sym(&h, px) {
            invert_sym(&h, px)
        } else if is_sound {
            None
        } else {
            // The observations that count need not vary in all regressors.
            Some(sym_invsym_pivoted(&h, px).0)
        };
        let Some(h_inv) = h_inv else {
            return Err(SessionError::runtime(430, "convergence not achieved"));
        };
        let step = mat_vec(&h_inv, &g, px);
        let max_s = step.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);
        let init_damp = if matches!(link, GeeLink::Identity) {
            1.0
        } else if max_s > 3.0 {
            3.0 / max_s
        } else {
            1.0
        };
        let damp = damp_nb_step(&beta, &step, init_damp);
        for j in 0..px {
            beta[j] += damp * step[j];
        }
        let beta_scale = beta
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-30);
        let rel_step = (0..px)
            .map(|j| (damp * step[j]).abs() / beta[j].abs().max(1e-6 * beta_scale).max(1e-30))
            .fold(0.0_f64, f64::max);
        if rel_step < 1e-8 {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    if !is_possible {
        return Err(SessionError::runtime(
            430,
            "estimates diverging (correlation matrix not positive definite)",
        ));
    }

    // Re-evaluate final phi, R, H, and per-panel scores U_i at converged beta
    let mut dmu_v = vec![0.0; n];
    let mut sd_v = vec![0.0; n];
    let mut r_gee = vec![0.0; n];
    let mut sum_r2 = 0.0;
    let index = x_rows.index(&beta);
    for i in 0..n {
        let eta = index.at(i, off[i]);
        let (mu, dmu) = link.inv_and_deriv(eta, bin_m);
        let var = family.variance(mu).max(1e-12);
        let sd = var.sqrt();
        let rg = (y[i] - mu) / sd;
        let mu_p = match link {
            GeeLink::NBinomial(alpha) => {
                let e = eta.clamp(-30.0, -1e-7).exp();
                alpha.max(1e-12) * e / (1.0 - e).max(1e-12)
            }
            _ => mu,
        };
        let pvar = family.pearson_variance(mu_p).max(1e-12);
        let rp = (y[i] - mu_p) / pvar.sqrt();
        dmu_v[i] = dmu;
        sd_v[i] = sd;
        r_gee[i] = rg;
        sum_r2 += w_act[i] * rp * rp;
    }
    let phi_denom = if nmp {
        (sum_w_act - px as f64).max(1.0)
    } else {
        sum_w_act.max(1.0)
    };
    let phi_x2 = (sum_r2 / phi_denom).max(1e-300);
    let phi = match scale_mode {
        GeeScaleMode::Fixed(v) => v,
        GeeScaleMode::X2 | GeeScaleMode::Phi => phi_x2,
        GeeScaleMode::Default => {
            if family.default_scale_is_one() {
                1.0
            } else {
                phi_x2
            }
        }
    };

    let (bread, rank_act) = match invert_sym(&h_final, px) {
        Some(inv) => (inv, px),
        None => sym_invsym_pivoted(&h_final, px),
    };
    let v_act = if is_robust {
        let mut meat = vec![0.0; px * px];
        let mut panel_corr = PanelCorrInverse::new(&r_mat, r_dim, known_form, true);
        for (p_idx, pg) in layout.panels.iter().enumerate() {
            let wp = w_act[pg.rows[0]];
            let r_inv = panel_corr.of_panel(&panel_tidx[p_idx])?;
            let facs: Vec<f64> = pg.rows.iter().map(|&row| dmu_v[row] / sd_v[row]).collect();
            let z_i: Vec<f64> = pg.rows.iter().map(|&row| r_gee[row]).collect();
            let w_fac = if wkind == Some(WeightKind::Frequency) {
                wp
            } else {
                wp * wp
            };
            let own = x_columns.as_ref().map(|x| x.panel(p_idx));
            GeePanel::new((&x, px), &pg.rows, own, &facs, &z_i, wp)
                .add_outer_score(r_inv, w_fac, &mut meat);
        }
        let g_scale_n = if wkind == Some(WeightKind::Frequency) {
            n_g_posted
        } else {
            layout.n_g as f64
        };
        let mut scale_r = if g_scale_n > 1.0 {
            g_scale_n / (g_scale_n - 1.0)
        } else {
            1.0
        };
        if rgf && n_posted > (px as f64) {
            scale_r *= (n_posted - 1.0) / (n_posted - px as f64);
        }
        let bm = matmul(&bread, &meat, px, px, px);
        let mut v = matmul(&bm, &bread, px, px, px);
        for x in &mut v {
            *x *= scale_r;
        }
        symmetrize(&mut v, px);
        v
    } else {
        bread.iter().map(|&b| b * phi).collect()
    };

    let k_total = data.expanded.spec.n_cols();
    let (b_full, v_full) = embed(&beta, &v_act, &kept, k_total);
    let stripes: Vec<(String, String)> = data
        .expanded
        .spec
        .columns
        .iter()
        .map(|c| c.stripe.clone())
        .collect();
    let non_cons: Vec<usize> = kept
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                data.expanded.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_m, p_val) = wald_model_test(&b_full, &v_full, k_total, &non_cons, rank_act, None);

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_posted);
    put(&mut scalars, "N_g", n_g_posted);
    put(&mut scalars, "g_min", layout.g_min);
    put(&mut scalars, "g_avg", layout.g_avg);
    put(&mut scalars, "g_max", layout.g_max);
    put(&mut scalars, "phi", phi);
    if matches!(scale_mode, GeeScaleMode::X2)
        || (matches!(scale_mode, GeeScaleMode::Default) && !family.default_scale_is_one())
    {
        put(&mut scalars, "disp", phi);
    }
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "ic", iters as f64);
    put(&mut scalars, "rc", 0.0);

    let invoked = cmd2_override.unwrap_or("xtgee");
    let mut macros = BTreeMap::new();
    let family_name = family.stata_name();
    let link_name = link.stata_name();
    put_macros(
        &mut macros,
        &[
            ("cmd", "xtgee"),
            ("cmdline", &format!("{invoked} {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "xtgee_p"),
            ("title", "GEE population-averaged model"),
            ("model", "pa"),
            ("ivar", &panel_var),
            ("family", &family_name),
            ("link", &link_name),
            ("corr", corr.stata_name()),
            ("vce", if is_robust { "robust" } else { "conventional" }),
            ("chi2type", "Wald"),
            ("properties", "b V"),
        ],
    );
    if let GeeLink::Power(a) = link {
        let ps = if (a - a.round()).abs() < 1e-9 {
            format!("{}", a.round() as i64)
        } else {
            format!("{a}")
        };
        macros.insert("power".to_string(), ps);
    }
    if let GeeFamily::Binomial(m) = family
        && (m - 1.0).abs() > 1e-12
    {
        let ms = if (m - m.round()).abs() < 1e-9 {
            format!("{}", m.round() as i64)
        } else {
            format!("{m}")
        };
        macros.insert("denom".to_string(), ms);
    }
    if let Some(c2) = cmd2_override {
        macros.insert("cmd2".to_string(), c2.to_string());
    }
    if is_robust {
        macros.insert("vcetype".to_string(), "Robust".to_string());
        macros.insert("clustvar".to_string(), panel_var.clone());
    }
    if let Some(ref ov) = offset_var {
        macros.insert("offset".to_string(), ov.clone());
    } else if let Some(ref ev) = exposure_var {
        macros.insert("offset".to_string(), format!("ln({ev})"));
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let r_all = known_form.map_or(r_mat, |form| form.matrix(t_dim));
    let r_cols: Vec<String> = (1..=t_dim).map(|k| format!("c{k}")).collect();
    let r_rows: Vec<String> = (1..=t_dim).map(|k| format!("r{k}")).collect();
    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert(
        "R".to_string(),
        stata_matrix_from_vals(t_dim, t_dim, &r_rows, &r_cols, &r_all),
    );

    let pred_link = match link {
        GeeLink::Identity => PredictionLink::Linear,
        GeeLink::Logit => PredictionLink::Logistic,
        GeeLink::Probit => PredictionLink::Probit,
        GeeLink::Log => PredictionLink::PoissonExp,
        _ => PredictionLink::Unsupported,
    };

    let res = EstimationResult {
        cmd: "xtgee".to_string(),
        depvar: data.depvar,
        title: "GEE population-averaged model".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: esample_mask,
        design: data.expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: pred_link,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)
}

// =============================================================================================
// 3. `xtlogit` & `xtprobit` (RE 12-pt adaptive GH, FE via clogit, PA via xtgee)
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XtBinaryKind {
    Logit,
    Probit,
}

/// A fit of `xtlogit, re` or `xtprobit, re`: its variance or, for a robust one, the outer parts of
/// that, the rank, and the scores of the panels.
struct ReFit {
    fit: MlFit,
    bread: Vec<f64>,
    rank: usize,
    scores: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XtQuadMethod {
    Mvaghermite,
    Aghermite,
    Ghermite,
}

impl XtQuadMethod {
    fn stata_name(self) -> &'static str {
        match self {
            Self::Mvaghermite => "mvaghermite",
            Self::Aghermite => "aghermite",
            Self::Ghermite => "ghermite",
        }
    }
}

fn parse_xt_intmethod(raw: &str) -> Result<XtQuadMethod, SessionError> {
    let low = raw.trim().to_ascii_lowercase();
    if abbrev(&low, "mvaghermite", 4) {
        Ok(XtQuadMethod::Mvaghermite)
    } else if abbrev(&low, "aghermite", 3) || abbrev(&low, "mcaghermite", 4) {
        Ok(XtQuadMethod::Aghermite)
    } else if abbrev(&low, "ghermite", 3) {
        Ok(XtQuadMethod::Ghermite)
    } else {
        Err(SessionError::runtime(
            198,
            format!("intmethod({raw}) not allowed"),
        ))
    }
}

/// `off[r] + x_r' beta` for each of `rows`, written over `out`. Every row is summed in column order;
/// four rows go side by side because a single running sum waits for each addition to finish.
fn linear_index(x: &[f64], off: &[f64], rows: &[usize], beta: &[f64], out: &mut Vec<f64>) {
    let row = |r: usize| x[r * beta.len()..(r + 1) * beta.len()].iter();
    out.clear();
    let (blocks, rest) = rows.as_chunks::<4>();
    for block in blocks {
        let [x0, x1, x2, x3] = block.map(row);
        let mut sums = [-0.0; 4];
        for (((&b, a0), a1), (a2, a3)) in beta.iter().zip(x0).zip(x1).zip(x2.zip(x3)) {
            sums[0] += a0 * b;
            sums[1] += a1 * b;
            sums[2] += a2 * b;
            sums[3] += a3 * b;
        }
        out.extend(block.iter().zip(sums).map(|(&r, sum)| off[r] + sum));
    }
    for &r in rest {
        out.push(off[r] + row(r).zip(beta).map(|(&xj, &bj)| xj * bj).sum::<f64>());
    }
}

/// `rho^gap` and the scale that gives the innovation of an AR(1) error over a gap the variance of
/// one period. Most steps in time equal the one before, so the last result is kept.
struct Ar1Gaps {
    rho: f64,
    delta: f64,
    last: (f64, [f64; 2]),
}

impl Ar1Gaps {
    fn new(rho: f64, delta: f64) -> Self {
        let last = (f64::NAN, [0.0; 2]);
        Self { rho, delta, last }
    }

    fn between(&mut self, prev: f64, curr: f64) -> [f64; 2] {
        let step = curr - prev;
        if step != self.last.0 {
            let gap = (step / self.delta).round().max(1.0);
            let rg = self.rho.powf(gap);
            let scale = ((1.0 - self.rho * self.rho) / (1.0 - rg * rg).max(1e-12))
                .max(0.0)
                .sqrt();
            self.last = (step, [rg, scale]);
        }
        self.last.1
    }
}

/// `scale * (x[curr] - lag * x[prev])` for the rows of `k` columns, written to row `curr` of `out`.
fn quasi_difference(
    x: &[f64],
    k: usize,
    [prev, curr]: [usize; 2],
    [lag, scale]: [f64; 2],
    out: &mut [f64],
) {
    let row = |r: usize| r * k..(r + 1) * k;
    let cells = x[row(curr)].iter().zip(&x[row(prev)]);
    for (out, (c, p)) in out[row(curr)].iter_mut().zip(cells) {
        *out = scale * (c - lag * p);
    }
}

struct XtBinaryReMl<'a> {
    kind: XtBinaryKind,
    x: &'a [f64],
    y: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    panels: &'a [PanelGroup],
    px: usize,
    gh_z: Vec<f64>,
    gh_lnw: Vec<f64>,
    intmethod: XtQuadMethod,
    shares: PanelShares,
    last: Mutex<Option<LastNodes>>,
}

/// What [`XtBinaryReMl::eval_all_ll_grad_neg_h`] adds up, for the panels of a share: `p` numbers
/// are the coefficients and `lnsig2u`.
#[derive(Default)]
struct BinaryReParts {
    adapts: Vec<(f64, f64)>,
    ll: Vec<f64>,
    /// `p` for each panel.
    grad: Vec<f64>,
    /// `lnsig2u` by itself.
    h_ls: Vec<f64>,
    /// For each row, the coefficients by themselves, and with `lnsig2u` where the nodes do not
    /// follow the panel.
    h_bb: Vec<f64>,
    h_bl: Vec<f64>,
    /// For each node the factor of its deviation from the mean gradient, and the deviation.
    node: Vec<f64>,
    dev: Vec<f64>,
}

impl XtBinaryReMl<'_> {
    fn link(&self) -> Link {
        match self.kind {
            XtBinaryKind::Logit => Link::Logit,
            XtBinaryKind::Probit => Link::Probit,
        }
    }

    /// 1 for each success of the panel, -1 for each failure.
    fn signs(&self, pg: &PanelGroup) -> Vec<f64> {
        let sign = |&r: &usize| if self.y[r] > 0.5 { 1.0 } else { -1.0 };
        pg.rows.iter().map(sign).collect()
    }

    fn eval_panel_inner(
        &self,
        pg: &PanelGroup,
        b: &[f64],
        fixed_adapt: Option<(f64, f64)>,
    ) -> Option<(f64, (f64, f64))> {
        let beta = &b[..self.px];
        let lnsig2u = b[self.px].clamp(-28.0, 12.0);
        let sig_u = (0.5 * lnsig2u).exp();
        let sig2u = lnsig2u.exp();
        let inv_sig2 = (-lnsig2u).exp();
        let wp = self.w[pg.rows[0]];

        // Precompute fixed xb_i for each row in this panel
        let mut xbs = Vec::with_capacity(pg.rows.len());
        linear_index(self.x, self.off, &pg.rows, beta, &mut xbs);
        let signs = self.signs(pg);
        let panel = PanelRows {
            link: self.link(),
            signs: &signs,
            index: &xbs,
        };

        // Non-adaptive standard Gauss-Hermite (`ghermite`) OR true vanishing-RE regime
        // (`sig2u * T_i * max_obs_curv < 1e-5`, independent of `xb` so large `|xb|` at high
        // `sigma_u` never falsely disables adaptive quadrature, while vanishing `sigma_u` uses
        // direct `u_q = sig_u * z_q` without `u^2/sig^2 - 1` cancellation down to lnsig2u=-28):
        let max_obs_curv = match self.kind {
            XtBinaryKind::Logit => 0.25,
            XtBinaryKind::Probit => 1.0,
        };
        let use_direct_prior = self.intmethod == XtQuadMethod::Ghermite
            || matches!(fixed_adapt, Some((_, ta)) if ta <= 0.0)
            || (fixed_adapt.is_none() && sig2u * (pg.rows.len() as f64) * max_obs_curv < 1e-5);
        if use_direct_prior {
            let mut log_terms = Vec::with_capacity(self.gh_z.len());
            let mut max_lt = f64::NEG_INFINITY;
            let u_nodes: Vec<f64> = self.gh_z.iter().map(|zq| sig_u * zq).collect();
            let mut ll_nodes = vec![0.0; u_nodes.len()];
            panel.add_lls(&u_nodes, &mut ll_nodes);
            for (&lnw, ll_y) in self.gh_lnw.iter().zip(ll_nodes) {
                let lt = lnw + ll_y;
                if lt > max_lt {
                    max_lt = lt;
                }
                log_terms.push(lt);
            }
            if !max_lt.is_finite() {
                return None;
            }
            let sum_e: f64 = log_terms.iter().map(|&lt| (lt - max_lt).exp()).sum();
            if !(sum_e > 0.0 && sum_e.is_finite()) {
                return None;
            }
            let panel_ll = max_lt + sum_e.ln();
            if !panel_ll.is_finite() || panel_ll > 1e-7 {
                return None;
            }
            return Some((wp * panel_ll, (0.0, 0.0)));
        }

        // Fast path: evaluate 1D quadrature with frozen `(mu_a, tau_a)` during line search / VCE
        if let Some((mu_a, tau_a)) = fixed_adapt {
            let log_scale = (tau_a / sig_u).ln();
            let mut log_terms = Vec::with_capacity(self.gh_z.len());
            let mut max_lt = f64::NEG_INFINITY;
            let u_nodes: Vec<f64> = self.gh_z.iter().map(|zq| mu_a + tau_a * zq).collect();
            let mut ll_nodes = vec![0.0; u_nodes.len()];
            panel.add_lls(&u_nodes, &mut ll_nodes);
            let nodes = self.gh_z.iter().zip(&self.gh_lnw);
            for ((&zq, &lnw), (uq, ll_y)) in nodes.zip(u_nodes.into_iter().zip(ll_nodes)) {
                let lt = lnw + log_scale + 0.5 * zq * zq - 0.5 * uq * uq * inv_sig2 + ll_y;
                if lt > max_lt {
                    max_lt = lt;
                }
                log_terms.push(lt);
            }
            if !max_lt.is_finite() {
                return None;
            }
            let sum_e: f64 = log_terms.iter().map(|&lt| (lt - max_lt).exp()).sum();
            if !(sum_e > 0.0 && sum_e.is_finite()) {
                return None;
            }
            let panel_ll = max_lt + sum_e.ln();
            if !panel_ll.is_finite() || panel_ll > 1e-7 {
                return None;
            }
            return Some((wp * panel_ll, (mu_a, tau_a)));
        }

        // Find posterior mode u_hat via safeguarded (bracketed + Armijo-backtracked) 1D Newton on
        // the strictly concave posterior log-density f(u) = -u^2/(2*sig_u^2) + sum_t ll(y_t, xb_t+u).
        // Because f''(u) <= -1/sig_u^2 < 0 everywhere, g(u) > 0 strictly bounds u* from below and
        // g(u) < 0 strictly bounds u* from above; bracketing + Armijo backtracking guarantees
        // monotonic global convergence without period-2 limit cycles (even on symmetric panels).
        let eval_post = |u: f64| -> (f64, f64, f64) {
            let mut sums = [-0.5 * u * u * inv_sig2, -u * inv_sig2, inv_sig2];
            panel.add_derivs(u, &mut sums);
            sums.into()
        };
        let mut u_hat = 0.0_f64;
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        let (mut f0, mut g, mut neg_h) = eval_post(u_hat);
        for _ in 0..50 {
            if g > 0.0 {
                lo = lo.max(u_hat);
            } else if g < 0.0 {
                hi = hi.min(u_hat);
            } else {
                break;
            }
            if g.abs() <= 1e-11 * (1.0 + neg_h) || (hi - lo) <= 1e-12 * (1.0 + u_hat.abs()) {
                break;
            }
            if !neg_h.is_finite() || neg_h <= 1e-15 {
                if lo.is_finite() && hi.is_finite() {
                    u_hat = 0.5 * (lo + hi);
                    let next = eval_post(u_hat);
                    f0 = next.0;
                    g = next.1;
                    neg_h = next.2;
                    continue;
                }
                break;
            }
            let max_step = 10.0 * sig_u.max(1.0);
            let raw_step = g / neg_h;
            let mut cand = u_hat + raw_step.clamp(-max_step, max_step);
            if cand <= lo || cand >= hi {
                cand = if lo.is_finite() && hi.is_finite() {
                    0.5 * (lo + hi)
                } else {
                    u_hat + raw_step.clamp(-6.0, 6.0)
                };
            }
            let mut step = cand - u_hat;
            let mut accepted = false;
            for _ in 0..20 {
                let u_try = u_hat + step;
                let (f_try, g_try, nh_try) = eval_post(u_try);
                let armijo = f_try.is_finite()
                    && (f_try >= f0 + 1e-4 * g * step
                        || (step.abs() <= 1e-10 * (1.0 + u_hat.abs()) && g_try.abs() < g.abs()));
                if armijo {
                    u_hat = u_try;
                    f0 = f_try;
                    g = g_try;
                    neg_h = nh_try;
                    accepted = true;
                    break;
                }
                if g_try > 0.0 {
                    lo = lo.max(u_try);
                } else if g_try < 0.0 {
                    hi = hi.min(u_try);
                }
                step *= 0.5;
            }
            if !accepted {
                if lo.is_finite() && hi.is_finite() {
                    u_hat = 0.5 * (lo + hi);
                    let next = eval_post(u_hat);
                    f0 = next.0;
                    g = next.1;
                    neg_h = next.2;
                } else {
                    break;
                }
            }
            if step.abs() < 1e-12 * (1.0 + u_hat.abs()) && g.abs() < 1e-9 * (1.0 + neg_h) {
                break;
            }
        }
        let tau = (1.0 / neg_h.max(1e-15)).sqrt();

        // Mean-variance adaptive (`mvaghermite`) vs mode-curvature (`aghermite`, 1 pass).
        // For extreme heterogeneity (`sigma_u >= 10`), all-0/all-1 half-normal posteriors have a
        // negative fixed-point Jacobian eigenvalue `lam < -1`, causing undamped updates to enter a
        // period-2 limit cycle. Exact 1D secant damping (`alpha = 1 / (1 - lam)` whenever `lam < 0`)
        // keeps `damp = 1.0` on monotone panels (zero overhead) while converging oscillating
        // high-`sigma_u` half-normals smoothly; if `mvaghermite` still fails to reach a fixed point
        // within `max_adapt`, fail closed (`None`) rather than returning chaotic unconverged iterates.
        let max_adapt = if self.intmethod == XtQuadMethod::Aghermite {
            1
        } else {
            60
        };
        let mut adapt_converged = self.intmethod == XtQuadMethod::Aghermite;
        let mut mu_a = u_hat;
        let mut tau_a = tau.max(1e-15);
        let mut ll_out = f64::NEG_INFINITY;
        let mut used_adapt = (mu_a, tau_a);
        let nq = self.gh_z.len();
        let mut log_terms = vec![0.0; nq];
        let mut exps = vec![0.0; nq];
        let mut u_nodes = vec![0.0; nq];
        let mut ll_nodes = vec![0.0; nq];
        let mut prev_mu: Option<(f64, f64)> = None;
        let mut prev_tau: Option<(f64, f64)> = None;
        let mut damp_m = 1.0_f64;
        let mut damp_t = 1.0_f64;
        for _adapt in 0..max_adapt {
            used_adapt = (mu_a, tau_a);
            let log_scale = (tau_a / sig_u).ln();
            let mut max_lt = f64::NEG_INFINITY;
            for (uq, zq) in u_nodes.iter_mut().zip(&self.gh_z) {
                *uq = mu_a + tau_a * zq;
            }
            ll_nodes.fill(0.0);
            panel.add_lls(&u_nodes, &mut ll_nodes);
            for q in 0..nq {
                let (zq, uq, ll_y) = (self.gh_z[q], u_nodes[q], ll_nodes[q]);
                let lt =
                    self.gh_lnw[q] + log_scale + 0.5 * zq * zq - 0.5 * uq * uq * inv_sig2 + ll_y;
                if lt > max_lt {
                    max_lt = lt;
                }
                log_terms[q] = lt;
            }
            if !max_lt.is_finite() {
                return None;
            }
            for (em, lt) in exps.iter_mut().zip(&log_terms) {
                *em = lt - max_lt;
            }
            vmath::exp(&mut exps);
            let mut sum_e = 0.0;
            let mut sum_ue = 0.0;
            for (em, uq) in exps.iter().zip(&u_nodes) {
                sum_e += em;
                sum_ue += uq * em;
            }
            if !(sum_e > 0.0 && sum_e.is_finite()) {
                return None;
            }
            let panel_ll = max_lt + sum_e.ln();
            if !panel_ll.is_finite() || panel_ll > 1e-7 {
                return None;
            }
            let mu_new = sum_ue / sum_e;
            let mut sum_u2 = 0.0;
            for q in 0..nq {
                let d = u_nodes[q] - mu_new;
                sum_u2 += d * d * exps[q];
            }
            let tau_new = (sum_u2 / sum_e).max(1e-30).sqrt();
            ll_out = wp * panel_ll;
            let diff = (mu_new - mu_a).abs() + (tau_new - tau_a).abs();
            let scale = 1.0 + mu_a.abs() + tau_a;
            if diff < 1e-10 * scale {
                adapt_converged = true;
                break;
            }
            if let Some((pm, pmn)) = prev_mu {
                let dm = mu_a - pm;
                if dm.abs() > 1e-12 {
                    let lam = (mu_new - pmn) / dm;
                    if lam < 0.0 {
                        damp_m = (1.0 / (1.0 - lam)).clamp(0.12, 1.0);
                    } else if lam < 0.8 {
                        damp_m = 1.0;
                    }
                }
            }
            if let Some((pt, ptn)) = prev_tau {
                let dt = tau_a - pt;
                if dt.abs() > 1e-12 {
                    let lam = (tau_new - ptn) / dt;
                    if lam < 0.0 {
                        damp_t = (1.0 / (1.0 - lam)).clamp(0.12, 1.0);
                    } else if lam < 0.8 {
                        damp_t = 1.0;
                    }
                }
            }
            prev_mu = Some((mu_a, mu_new));
            prev_tau = Some((tau_a, tau_new));
            mu_a += damp_m * (mu_new - mu_a);
            tau_a = (tau_a + damp_t * (tau_new - tau_a)).max(1e-15);
        }
        if !adapt_converged {
            return None;
        }
        Some((ll_out, used_adapt))
    }

    /// Evaluate one panel's log-likelihood AND exact analytic gradient (at frozen `(mu_a, tau_a)`
    /// if provided, else adapting `(mu_a, tau_a)` first) in a single quadrature pass!
    fn eval_panel_ll_and_grad(
        &self,
        pg: &PanelGroup,
        b: &[f64],
        fixed_adapt: Option<(f64, f64)>,
    ) -> Option<(f64, Vec<f64>, (f64, f64))> {
        let p = self.px + 1;
        let adapt = match fixed_adapt {
            Some(ad) => ad,
            None => self.eval_panel_inner(pg, b, None)?.1,
        };
        let (mu_a, tau_a) = adapt;
        let beta = &b[..self.px];
        let lnsig2u = b[self.px].clamp(-28.0, 12.0);
        let sig_u = (0.5 * lnsig2u).exp();
        let inv_sig2 = (-lnsig2u).exp();
        let wp = self.w[pg.rows[0]];
        let is_non_adapt = self.intmethod == XtQuadMethod::Ghermite || tau_a <= 0.0;
        let log_scale = if is_non_adapt {
            0.0
        } else {
            (tau_a / sig_u).ln()
        };

        let mut xbs = Vec::with_capacity(pg.rows.len());
        for &r in &pg.rows {
            let xb: f64 = self.off[r]
                + self.x[r * self.px..(r + 1) * self.px]
                    .iter()
                    .zip(beta.iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            xbs.push(xb);
        }

        let (nq, ti) = (self.gh_z.len(), pg.rows.len());
        let mut log_terms = Vec::with_capacity(nq);
        let node = |zq: &f64| match is_non_adapt {
            true => sig_u * zq,
            false => mu_a + tau_a * zq,
        };
        let u_nodes: Vec<f64> = self.gh_z.iter().map(node).collect();
        let mut ll_nodes = vec![0.0; nq];
        let (mut d1_nodes, mut d2_nodes) = (vec![0.0; nq * ti], vec![0.0; nq * ti]);
        let panel = PanelRows {
            link: self.link(),
            signs: &self.signs(pg),
            index: &xbs,
        };
        let derivs = [&mut d1_nodes[..], &mut d2_nodes[..]];
        panel.add_lls_with_derivs(&u_nodes, &mut ll_nodes, derivs);
        let mut max_lt = f64::NEG_INFINITY;
        for (q, (&zq, &lnw)) in self.gh_z.iter().zip(&self.gh_lnw).enumerate() {
            let (uq, ll_y) = (u_nodes[q], ll_nodes[q]);
            let lt = if is_non_adapt {
                lnw + ll_y
            } else {
                lnw + log_scale + 0.5 * zq * zq - 0.5 * uq * uq * inv_sig2 + ll_y
            };
            if lt > max_lt {
                max_lt = lt;
            }
            log_terms.push(lt);
        }
        if !max_lt.is_finite() {
            return None;
        }
        let exps: Vec<f64> = log_terms.iter().map(|&lt| (lt - max_lt).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        if !(sum_e > 0.0 && sum_e.is_finite()) {
            return None;
        }
        let panel_ll = max_lt + sum_e.ln();
        if !panel_ll.is_finite() || panel_ll > 1e-7 {
            return None;
        }
        let ll_out = wp * panel_ll;
        let inv_sum = 1.0 / sum_e;
        let mut g = vec![0.0; p];
        let mut d1_bar = vec![0.0; pg.rows.len()];
        let mut d_ls = 0.0;
        for q in 0..nq {
            let pi_q = exps[q] * inv_sum;
            let uq = u_nodes[q];
            let d1_q = &d1_nodes[q * ti..][..ti];
            if is_non_adapt {
                let sum_d1: f64 = d1_q.iter().sum();
                d_ls += pi_q * 0.5 * uq * sum_d1;
            } else {
                d_ls += pi_q * (-0.5 + 0.5 * uq * uq * inv_sig2);
            }
            for (k, &d1) in d1_q.iter().enumerate() {
                d1_bar[k] += pi_q * d1;
            }
        }
        for (k, &r) in pg.rows.iter().enumerate() {
            let fac = wp * d1_bar[k];
            for (gj, &xij) in g[..self.px]
                .iter_mut()
                .zip(&self.x[r * self.px..(r + 1) * self.px])
            {
                *gj += fac * xij;
            }
        }
        g[self.px] = wp * d_ls;
        Some((ll_out, g, adapt))
    }

    /// Evaluate total log-likelihood, exact analytic frozen-grid gradient, AND exact analytic
    /// frozen-grid negative Hessian (`-H = -E_pi[H_q] - Cov_pi(g_q)` via Louis's identity) in a
    /// single pass over all panels, eliminating `2p` numerical-Hessian gradient sweeps.
    #[allow(clippy::type_complexity)]
    fn eval_all_ll_grad_neg_h(
        &self,
        b: &[f64],
    ) -> Option<(f64, Vec<f64>, Vec<f64>, Vec<(f64, f64)>)> {
        let p = self.px + 1;
        let px = self.px;
        let lnsig2u_raw = b[px];
        // Near the `clamp(-28.0, 12.0)` boundary, preserve exact FD behavior wrt `lnsig2u`.
        if !lnsig2u_raw.is_finite() || !(-27.99..=11.99).contains(&lnsig2u_raw) {
            let mut ll = 0.0;
            let mut grad = vec![0.0; p];
            let mut adapts = Vec::with_capacity(self.panels.len());
            self.shares.for_each(
                |i| self.eval_panel_ll_and_grad(&self.panels[i], b, None),
                |(li, gi, ad)| {
                    ll += li;
                    for (dst, &src) in grad.iter_mut().zip(&gi) {
                        *dst += src;
                    }
                    adapts.push(ad);
                },
            )?;
            let grad_fn = |x: &[f64]| -> Vec<f64> {
                self.total_grad_with_adapts(x, &adapts)
                    .unwrap_or_else(|| vec![0.0; p])
            };
            let neg_h = self.shares.neg_hessian(b, grad_fn);
            return Some((ll, grad, neg_h, adapts));
        }

        // The nodes that the log likelihood at the same parameters has found.
        let found = self.last.lock().ok().and_then(|mut last| last.take());
        let found = found.filter(|(at, _)| same_bits(at, b));
        let found = found.as_ref().map(|(_, adapts)| adapts.as_slice());

        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let mut adapts = Vec::with_capacity(self.panels.len());
        self.shares.for_each_group(
            |share| self.eval_share(share, b, found),
            |parts| {
                for part in &parts {
                    part.ll.iter().for_each(|li| ll += li);
                    for own in part.grad.chunks_exact(p) {
                        grad.iter_mut().zip(own).for_each(|(sum, g)| *sum += g);
                    }
                    adapts.extend(&part.adapts);
                }
                self.add_neg_h(&parts, &mut neg_h, adapts.len());
            },
        )?;
        for a in 0..p {
            for j in (a + 1)..p {
                neg_h[j * p + a] = neg_h[a * p + j];
            }
        }
        Some((ll, grad, neg_h, adapts))
    }

    /// The parts of the panels `share`, at the nodes `found` if there are any.
    fn eval_share(
        &self,
        share: Range<usize>,
        b: &[f64],
        found: Option<&[(f64, f64)]>,
    ) -> Option<BinaryReParts> {
        let (px, p, nq) = (self.px, self.px + 1, self.gh_z.len());
        let beta = &b[..px];
        let sig_u = (0.5 * b[px]).exp();
        let inv_sig2 = (-b[px]).exp();
        let mut parts = BinaryReParts::default();

        // Reusable panel scratch buffers (zero per-panel heap churn).
        let mut xbs = Vec::new();
        let mut log_terms = vec![0.0; nq];
        let mut exps = vec![0.0; nq];
        let mut u_nodes = vec![0.0; nq];
        let mut ll_nodes = vec![0.0; nq];
        let mut h_ls_nodes = vec![0.0; nq];
        let mut d1_nodes = Vec::new();
        let mut d2_nodes = Vec::new();
        let mut d2_bar = Vec::new();
        let mut d2u_bar = Vec::new();
        let mut g_panel = vec![0.0; p];

        for i in share {
            let pg = &self.panels[i];
            let adapt = match found {
                Some(adapts) => adapts[i],
                None => self.eval_panel_inner(pg, b, None)?.1,
            };
            let (mu_a, tau_a) = adapt;
            let wp = self.w[pg.rows[0]];
            let is_non_adapt = self.intmethod == XtQuadMethod::Ghermite || tau_a <= 0.0;
            let log_scale = if is_non_adapt {
                0.0
            } else {
                (tau_a / sig_u).ln()
            };

            let ti = pg.rows.len();
            xbs.clear();
            for &r in &pg.rows {
                let xrow = &self.x[r * px..(r + 1) * px];
                let mut xb = self.off[r];
                for j in 0..px {
                    xb += xrow[j] * beta[j];
                }
                xbs.push(xb);
            }
            d1_nodes.resize(nq * ti, 0.0);
            d2_nodes.resize(nq * ti, 0.0);
            d2_bar.resize(ti, 0.0);
            d2_bar.fill(0.0);
            d2u_bar.resize(ti, 0.0);
            d2u_bar.fill(0.0);
            let start = parts.dev.len();
            parts.dev.resize(start + nq * p, 0.0);
            let g_nodes = &mut parts.dev[start..];

            for (uq, zq) in u_nodes.iter_mut().zip(&self.gh_z) {
                *uq = if is_non_adapt {
                    sig_u * zq
                } else {
                    mu_a + tau_a * zq
                };
            }
            let panel = PanelRows {
                link: self.link(),
                signs: &self.signs(pg),
                index: &xbs,
            };
            ll_nodes.fill(0.0);
            let derivs = [&mut d1_nodes[..nq * ti], &mut d2_nodes[..nq * ti]];
            panel.add_lls_with_derivs(&u_nodes, &mut ll_nodes, derivs);

            let mut max_lt = f64::NEG_INFINITY;
            for q in 0..nq {
                let zq = self.gh_z[q];
                let lnw = self.gh_lnw[q];
                let (uq, ll_y) = (u_nodes[q], ll_nodes[q]);
                let g_ls = &mut g_nodes[q * p + px];
                let lt = if is_non_adapt {
                    let d1_q = &d1_nodes[q * ti..][..ti];
                    let d2_q = &d2_nodes[q * ti..][..ti];
                    let mut sum_d1 = 0.0;
                    let mut sum_d1_ud2 = 0.0;
                    for (d1, d2) in d1_q.iter().zip(d2_q) {
                        sum_d1 += d1;
                        sum_d1_ud2 += d1 + uq * d2;
                    }
                    *g_ls = 0.5 * uq * sum_d1;
                    h_ls_nodes[q] = 0.25 * uq * sum_d1_ud2;
                    lnw + ll_y
                } else {
                    let u2_inv = uq * uq * inv_sig2;
                    *g_ls = -0.5 + 0.5 * u2_inv;
                    h_ls_nodes[q] = -0.5 * u2_inv;
                    lnw + log_scale + 0.5 * zq * zq - 0.5 * u2_inv + ll_y
                };
                if lt > max_lt {
                    max_lt = lt;
                }
                log_terms[q] = lt;
            }
            if !max_lt.is_finite() {
                return None;
            }
            for (em, lt) in exps.iter_mut().zip(&log_terms) {
                *em = lt - max_lt;
            }
            vmath::exp(&mut exps);
            let mut sum_e = 0.0;
            for em in &exps {
                sum_e += em;
            }
            if !(sum_e > 0.0 && sum_e.is_finite()) {
                return None;
            }
            let panel_ll = max_lt + sum_e.ln();
            if !panel_ll.is_finite() || panel_ll > 1e-7 {
                return None;
            }
            parts.ll.push(wp * panel_ll);
            parts.adapts.push(adapt);
            add_rows_by_node(g_nodes, p, &d1_nodes, (self.x, px), &pg.rows);

            let inv_sum = 1.0 / sum_e;
            g_panel.fill(0.0);
            let mut h_ls_bar = 0.0;
            for q in 0..nq {
                let pi_q = exps[q] * inv_sum;
                parts.node.push(-wp * pi_q);
                if pi_q == 0.0 {
                    continue;
                }
                let g_q = &g_nodes[q * p..(q + 1) * p];
                for j in 0..p {
                    g_panel[j] += pi_q * g_q[j];
                }
                h_ls_bar += pi_q * h_ls_nodes[q];
                let d2_q = &d2_nodes[q * ti..(q + 1) * ti];
                if is_non_adapt {
                    let half_uq = 0.5 * u_nodes[q];
                    for k in 0..ti {
                        let w_d2 = pi_q * d2_q[k];
                        d2_bar[k] += w_d2;
                        d2u_bar[k] += w_d2 * half_uq;
                    }
                } else {
                    for k in 0..ti {
                        d2_bar[k] += pi_q * d2_q[k];
                    }
                }
            }
            parts.grad.extend(g_panel.iter().map(|g| wp * g));
            parts.h_ls.push(-wp * h_ls_bar);
            parts.h_bb.extend(d2_bar.iter().map(|d2| -wp * d2));
            parts.h_bl.extend(d2u_bar.iter().map(|d2u| -wp * d2u));
            for g_q in g_nodes.chunks_exact_mut(p) {
                g_q.iter_mut()
                    .zip(&g_panel)
                    .for_each(|(g, mean)| *g -= mean);
            }
        }
        Some(parts)
    }

    /// Adds the panels up to `end` to the upper triangle of the negative Hessian: for each its
    /// complete-data part `-wp * E_pi[H_q]`, then the missing information `-wp * Cov_pi(g_q)`.
    fn add_neg_h(&self, parts: &[BinaryReParts], neg_h: &mut [f64], end: usize) {
        let (px, p, nq) = (self.px, self.px + 1, self.gh_z.len());
        let start = end - parts.iter().map(|part| part.ll.len()).sum::<usize>();
        let mut panels = &self.panels[start..end];
        let mut terms = Outers::new(self.shares.threads(), px, p, Cells::Upper);
        for part in parts {
            let own;
            (own, panels) = panels.split_at(part.ll.len());
            let mut factors_x = part.h_bb.iter().zip(&part.h_bl);
            let nodes = part
                .node
                .chunks_exact(nq)
                .zip(part.dev.chunks_exact(nq * p));
            for ((pg, (factors, devs)), h_ls) in own.iter().zip(nodes).zip(&part.h_ls) {
                for (&r, (fac_bb, fac_bl)) in pg.rows.iter().zip(&mut factors_x) {
                    let xrow = &self.x[r * px..(r + 1) * px];
                    if *fac_bb != 0.0 {
                        terms.push(neg_h, *fac_bb, xrow);
                    }
                    if *fac_bl != 0.0 {
                        for (a, xa) in xrow.iter().enumerate() {
                            neg_h[a * p + px] += fac_bl * xa;
                        }
                    }
                }
                neg_h[px * p + px] += h_ls;
                for (&f, dev) in factors.iter().zip(devs.chunks_exact(p)) {
                    if f == 0.0 {
                        continue;
                    }
                    terms.push(neg_h, f, dev);
                    for (a, &da) in dev.iter().enumerate() {
                        if da != 0.0 {
                            neg_h[a * p + px] += f * da * dev[px];
                        }
                    }
                }
            }
        }
        terms.finish(neg_h);
    }

    /// Two-phase adaptive-GH optimizer for `xtlogit, re` / `xtprobit, re`:
    ///
    /// - **Phase 1 (fast frozen-grid Newton on `L_adapt`):** While frozen-grid Newton steps
    ///   strictly ascend the re-adapted log-likelihood `L_adapt(b)` (covering all moderate
    ///   `sigma_u <= 4` models such as `union`, `msp`, and `union78` in 6–9 iterations), use
    ///   exact analytic frozen-grid gradients and Hessians.
    /// - **Phase 2 (pure `L_adapt(b)` BFGS + exact `L_adapt` OIM Hessian):** Whenever
    ///   high heterogeneity (`sigma_u >= 5..20`, e.g. `c_city`, `not_smsa`, `nev_mar`, `south80`,
    ///   `coll80`) makes frozen-grid derivatives or Hessians disagree with `L_adapt(b)` (where
    ///   frozen-grid `-H` can even lose positive definiteness on steep all-0/all-1 cliffs),
    ///   optimize the smooth damped `L_adapt(b)` directly via BFGS + central-FD Newton polish
    ///   and compute the exact SPD observed information `-H(L_adapt)` at convergence. Never
    ///   optimizes on stale frozen nodes, so `L_adapt` stays strictly physical and SPD.
    #[allow(clippy::too_many_lines)]
    fn maximize_adaptive_gh(
        &self,
        b0: Vec<f64>,
        max_iter: usize,
        cancel: &crate::session::CancelToken,
    ) -> Result<(MlFit, bool), SessionError> {
        type AdaptiveEval = (f64, Vec<f64>, Vec<f64>, Vec<(f64, f64)>);
        let p = self.px + 1;

        let eval_adaptive =
            |bv: &[f64]| -> Option<AdaptiveEval> { self.eval_all_ll_grad_neg_h(bv) };

        let grad_adapt = |bv: &[f64]| -> Option<Vec<f64>> {
            let mut g = vec![0.0; p];
            for j in 0..p {
                let h = 1e-4 * bv[j].abs().max(1.0);
                let mut bp = bv.to_vec();
                bp[j] += h;
                let mut bm = bv.to_vec();
                bm[j] -= h;
                let lp = self.loglik(&bp);
                let lm = self.loglik(&bm);
                if !(lp.is_finite() && lm.is_finite()) {
                    return None;
                }
                g[j] = (lp - lm) / (2.0 * h);
            }
            Some(g)
        };

        // O(h^2) 4-point central-difference negative Hessian of `L_adapt(b)`.
        let neg_hessian_adapt = |bv: &[f64], ll0: f64| -> Option<Vec<f64>> {
            let hs: Vec<f64> = bv.iter().map(|&v| 2e-3 * v.abs().max(0.5)).collect();
            let mut nh = vec![0.0; p * p];
            for i in 0..p {
                let mut bp = bv.to_vec();
                bp[i] += hs[i];
                let mut bm = bv.to_vec();
                bm[i] -= hs[i];
                let fp = self.loglik(&bp);
                let fm = self.loglik(&bm);
                if !(fp.is_finite() && fm.is_finite()) {
                    return None;
                }
                nh[i * p + i] = -(fp - 2.0 * ll0 + fm) / (hs[i] * hs[i]);
                for j in (i + 1)..p {
                    let mut bpp = bv.to_vec();
                    bpp[i] += hs[i];
                    bpp[j] += hs[j];
                    let mut bpm = bv.to_vec();
                    bpm[i] += hs[i];
                    bpm[j] -= hs[j];
                    let mut bmp = bv.to_vec();
                    bmp[i] -= hs[i];
                    bmp[j] += hs[j];
                    let mut bmm = bv.to_vec();
                    bmm[i] -= hs[i];
                    bmm[j] -= hs[j];
                    let fpp = self.loglik(&bpp);
                    let fpm = self.loglik(&bpm);
                    let fmp = self.loglik(&bmp);
                    let fmm = self.loglik(&bmm);
                    if !(fpp.is_finite() && fpm.is_finite() && fmp.is_finite() && fmm.is_finite()) {
                        return None;
                    }
                    let hij = (fpp - fpm - fmp + fmm) / (4.0 * hs[i] * hs[j]);
                    nh[i * p + j] = -hij;
                    nh[j * p + i] = -hij;
                }
            }
            Some(nh)
        };

        let compute_step =
            |g: &[f64], nh: &[f64], max_step: f64, max_ls_step: f64| -> (Vec<f64>, f64) {
                let gn: f64 = g.iter().map(|x| x.abs()).fold(0.0, f64::max);
                let mut step = vec![0.0; p];
                let mut got_step = false;
                for damp in [0.0_f64, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0] {
                    let mut h_reg = nh.to_vec();
                    if damp > 0.0 {
                        for j in 0..p {
                            h_reg[j * p + j] += damp;
                        }
                    }
                    if let Some(inv) = invert_sym(&h_reg, p) {
                        let s = mat_vec(&inv, g, p);
                        let dir: f64 = g.iter().zip(&s).map(|(a, c)| a * c).sum();
                        if dir > 0.0 && dir.is_finite() && s.iter().all(|v| v.is_finite()) {
                            step = s;
                            got_step = true;
                            break;
                        }
                    }
                }
                if !got_step {
                    let scale_g = (1.0 / gn.max(1.0)).min(1.0);
                    step = g.iter().map(|&gi| gi * scale_g).collect();
                }
                let mut sn: f64 = step.iter().map(|x| x.abs()).fold(0.0, f64::max);
                if sn > max_step {
                    let sc = max_step / sn;
                    for x in &mut step {
                        *x *= sc;
                    }
                    sn = max_step;
                }
                if max_ls_step > 0.0 && step[self.px].abs() > max_ls_step {
                    let sc = max_ls_step / step[self.px].abs();
                    for x in &mut step {
                        *x *= sc;
                    }
                    sn *= sc;
                }
                (step, sn)
            };

        let mut b = b0;
        let mut converged = false;
        let mut iters = 0usize;
        let (mut ll, mut grad, mut neg_h, _) = eval_adaptive(&b)
            .ok_or_else(|| SessionError::runtime(1400, "initial values not feasible"))?;
        let mut enter_bfgs = false;

        let is_spd = |mat: &[f64]| -> bool {
            let mut l = vec![0.0; p * p];
            for i in 0..p {
                for j in 0..=i {
                    let mut sum = mat[i * p + j];
                    for k in 0..j {
                        sum -= l[i * p + k] * l[j * p + k];
                    }
                    if i == j {
                        if !(sum > 0.0 && sum.is_finite()) {
                            return false;
                        }
                        l[i * p + j] = sum.sqrt();
                    } else {
                        l[i * p + j] = sum / l[j * p + j];
                    }
                }
            }
            true
        };

        // Phase 1: fast analytic frozen-grid Newton while steps strictly ascend `L_adapt(b)`.
        while iters < max_iter {
            cancel.check()?;
            let gnorm: f64 = grad.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if gnorm < 1e-8 {
                converged = true;
                break;
            }
            if b[self.px] > 1.5 && !is_spd(&neg_h) {
                enter_bfgs = true;
                break;
            }
            let prev_b = b.clone();
            let prev_ll = ll;

            let (step, step_norm) = compute_step(&grad, &neg_h, 4.0, 1.2);
            let strict_tol = if gnorm > 1e-4 {
                0.0
            } else {
                1e-10 * ll.abs().max(1.0)
            };
            let mut alpha = 1.0;
            let mut moved = false;
            for _ in 0..10 {
                let cand: Vec<f64> = b
                    .iter()
                    .zip(&step)
                    .map(|(&bi, &si)| bi + alpha * si)
                    .collect();
                let lc = self.loglik(&cand);
                if lc.is_finite() && lc >= ll - strict_tol {
                    b = cand;
                    moved = true;
                    break;
                }
                alpha *= 0.5;
            }

            if !moved {
                let g_beta = grad[..self.px]
                    .iter()
                    .map(|g| g.abs())
                    .fold(0.0_f64, f64::max);
                if gnorm < 1e-6 || (b[self.px] <= -10.0 && g_beta < 1e-5 && grad[self.px] <= 1e-5) {
                    converged = true;
                } else {
                    enter_bfgs = true;
                }
                break;
            }

            iters += 1;
            let Some((nll, ngrad, nnh, _)) = eval_adaptive(&b) else {
                break;
            };
            ll = nll;
            grad = ngrad;
            neg_h = nnh;

            let new_gnorm: f64 = grad.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let g_beta: f64 = grad[..self.px]
                .iter()
                .map(|g| g.abs())
                .fold(0.0_f64, f64::max);
            let rel_ll = (ll - prev_ll).abs() / (prev_ll.abs() + 1.0);
            let rel_b = b
                .iter()
                .zip(&prev_b)
                .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
                .fold(0.0_f64, f64::max);
            let nrtol_q = invert_sym(&neg_h, p).and_then(|inv| {
                let v = mat_vec(&inv, &grad, p);
                let q: f64 = grad.iter().zip(&v).map(|(a, c)| a * c).sum();
                q.is_finite().then_some(q.abs())
            });
            let at_zero_re =
                b[self.px] <= -10.0 && rel_ll < 1e-8 && g_beta < 1e-5 && grad[self.px] <= 1e-5;
            let at_opt = (new_gnorm < 1e-7 && alpha * step_norm < 1e-7)
                || (rel_ll < 1e-8 && rel_b < 1e-6 && nrtol_q.is_some_and(|q| q < 1e-5))
                || (new_gnorm < 1e-6 && rel_ll < 1e-11 && nrtol_q.is_some_and(|q| q < 1e-5));
            if at_opt || at_zero_re {
                converged = true;
                break;
            }
        }

        // Phase 2: pure `L_adapt(b)` BFGS + exact `L_adapt` Newton polish & SPD OIM Hessian.
        if enter_bfgs && !converged && iters < max_iter {
            // Initialize inverse Hessian `inv_h` cleanly from diagonal curvature of `L_adapt`
            let mut inv_h = vec![0.0; p * p];
            let mut g_cur = grad_adapt(&b).unwrap_or_else(|| grad.clone());
            for j in 0..p {
                let h = 1e-3 * b[j].abs().max(1.0);
                let mut bp = b.clone();
                bp[j] += h;
                let mut bm = b.clone();
                bm[j] -= h;
                let lp = self.loglik(&bp);
                let lm = self.loglik(&bm);
                let d_jj = if lp.is_finite() && lm.is_finite() {
                    (-(lp - 2.0 * ll + lm) / (h * h)).clamp(1.0, 1e6)
                } else {
                    1.0
                };
                inv_h[j * p + j] = 1.0 / d_jj;
            }

            let mut flat_ll_iters = 0usize;
            while iters < max_iter {
                cancel.check()?;
                let gnorm: f64 = g_cur.iter().map(|x| x.abs()).fold(0.0, f64::max);
                if gnorm < 1e-6 && ll.is_finite() && ll <= 1e-6 {
                    converged = true;
                    break;
                }
                let mut step = mat_vec(&inv_h, &g_cur, p);
                let dir: f64 = g_cur.iter().zip(&step).map(|(a, c)| a * c).sum();
                if !(dir > 0.0 && dir.is_finite() && step.iter().all(|v| v.is_finite())) {
                    // Reset BFGS metric to identity scaled by gradient norm
                    inv_h.fill(0.0);
                    let sc = 1.0 / gnorm.max(1.0);
                    for j in 0..p {
                        inv_h[j * p + j] = sc;
                    }
                    step = mat_vec(&inv_h, &g_cur, p);
                }
                let sn: f64 = step.iter().map(|x| x.abs()).fold(0.0, f64::max);
                if sn > 4.0 {
                    let sc = 4.0 / sn;
                    for x in &mut step {
                        *x *= sc;
                    }
                }
                if step[self.px].abs() > 1.2 {
                    let sc = 1.2 / step[self.px].abs();
                    for x in &mut step {
                        *x *= sc;
                    }
                }

                let prev_b = b.clone();
                let prev_ll = ll;
                let prev_g = g_cur.clone();
                let mut alpha = 1.0;
                let mut moved = false;
                let mut best_ll = ll;
                let mut best_cand = b.clone();
                for _ in 0..18 {
                    let cand: Vec<f64> = b
                        .iter()
                        .zip(&step)
                        .map(|(&bi, &si)| bi + alpha * si)
                        .collect();
                    let lc = self.loglik(&cand);
                    if lc.is_finite() && lc > best_ll {
                        best_ll = lc;
                        best_cand = cand;
                        moved = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !moved {
                    // One final steepest-ascent probe in case BFGS metric drifted
                    let sc = 1.0 / gnorm.max(1.0);
                    let mut a_s = 0.5;
                    for _ in 0..16 {
                        let cand: Vec<f64> = b
                            .iter()
                            .zip(&g_cur)
                            .map(|(&bi, &gi)| bi + a_s * sc * gi)
                            .collect();
                        let lc = self.loglik(&cand);
                        if lc.is_finite() && lc > best_ll {
                            best_ll = lc;
                            best_cand = cand;
                            moved = true;
                            break;
                        }
                        a_s *= 0.5;
                    }
                    if !moved {
                        // Only declare convergence on `!moved` if actually at a stationary point
                        // (small gradient) or the sigma_u -> 0 boundary; stalling against an
                        // infeasible high-sigma_u wall leaves `converged = false` (honest r(430)).
                        let g_beta: f64 = g_cur[..self.px]
                            .iter()
                            .map(|g| g.abs())
                            .fold(0.0_f64, f64::max);
                        let at_zero_re =
                            b[self.px] <= -10.0 && g_beta < 1e-5 && g_cur[self.px] <= 1e-5;
                        if (gnorm < 1e-4 || at_zero_re) && ll.is_finite() && ll <= 1e-6 {
                            converged = true;
                        }
                        break;
                    }
                }
                iters += 1;
                b = best_cand;
                ll = best_ll;
                let Some(ng) = grad_adapt(&b) else {
                    break;
                };
                g_cur = ng;

                // Standard BFGS inverse-Hessian update on `-L_adapt` (s = b - prev_b, y = prev_g - g_cur)
                let s_vec: Vec<f64> = b.iter().zip(&prev_b).map(|(n, o)| n - o).collect();
                let y_vec: Vec<f64> = prev_g.iter().zip(&g_cur).map(|(o, n)| o - n).collect();
                let sy: f64 = s_vec.iter().zip(&y_vec).map(|(a, c)| a * c).sum();
                let s_norm2: f64 = s_vec.iter().map(|v| v * v).sum();
                let y_norm2: f64 = y_vec.iter().map(|v| v * v).sum();
                if sy > 1e-12 * (s_norm2 * y_norm2).sqrt().max(1e-20) && sy.is_finite() {
                    let hy = mat_vec(&inv_h, &y_vec, p);
                    let yhy: f64 = y_vec.iter().zip(&hy).map(|(a, c)| a * c).sum();
                    if yhy.is_finite() {
                        let rho = 1.0 / sy;
                        let fac = rho * (1.0 + rho * yhy);
                        for i in 0..p {
                            for j in 0..p {
                                inv_h[i * p + j] += fac * s_vec[i] * s_vec[j]
                                    - rho * (hy[i] * s_vec[j] + s_vec[i] * hy[j]);
                            }
                        }
                    }
                }

                let rel_ll = (ll - prev_ll).abs() / (prev_ll.abs() + 1.0);
                let rel_b = b
                    .iter()
                    .zip(&prev_b)
                    .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
                    .fold(0.0_f64, f64::max);
                let new_gnorm: f64 = g_cur.iter().map(|x| x.abs()).fold(0.0, f64::max);
                if rel_ll < 1e-9 {
                    flat_ll_iters += 1;
                } else {
                    flat_ll_iters = 0;
                }
                let g_beta: f64 = g_cur[..self.px]
                    .iter()
                    .map(|g| g.abs())
                    .fold(0.0_f64, f64::max);
                let at_zero_re =
                    b[self.px] <= -10.0 && rel_ll < 1e-8 && g_beta < 1e-5 && g_cur[self.px] <= 1e-5;
                if (new_gnorm < 1e-5
                    || (rel_ll < 1e-9 && rel_b < 1e-5 && new_gnorm < 1e-3)
                    || (flat_ll_iters >= 3 && new_gnorm < 1e-3)
                    || at_zero_re)
                    && ll.is_finite()
                    && ll <= 1e-6
                {
                    converged = true;
                    break;
                }
                if flat_ll_iters >= 6 {
                    // Repeated zero-progress steps with large gradient: exit BFGS without claiming
                    // convergence so Newton polish can try or we fail honestly with r(430).
                    break;
                }
            }

            // Up to 3 exact `L_adapt` Newton polish steps so `g_adapt` & `-H(L_adapt)` are tight
            for _ in 0..3 {
                if iters >= max_iter {
                    break;
                }
                let gnorm: f64 = g_cur.iter().map(|x| x.abs()).fold(0.0, f64::max);
                if gnorm < 1e-5 {
                    break;
                }
                let Some(nh_ad) = neg_hessian_adapt(&b, ll) else {
                    break;
                };
                let (step, _) = compute_step(&g_cur, &nh_ad, 2.0, 0.8);
                let mut alpha = 1.0;
                let mut moved = false;
                for _ in 0..10 {
                    let cand: Vec<f64> = b
                        .iter()
                        .zip(&step)
                        .map(|(&bi, &si)| bi + alpha * si)
                        .collect();
                    let lc = self.loglik(&cand);
                    if lc.is_finite() && lc > ll {
                        b = cand;
                        ll = lc;
                        moved = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !moved {
                    break;
                }
                iters += 1;
                if let Some(ng) = grad_adapt(&b) {
                    g_cur = ng;
                }
            }
            grad = g_cur;
            if let Some(nh_ad) = neg_hessian_adapt(&b, ll) {
                neg_h = nh_ad;
                if !converged && ll.is_finite() && ll <= 1e-6 {
                    let g_end: f64 = grad.iter().map(|x| x.abs()).fold(0.0, f64::max);
                    let nrtol_q = invert_sym(&neg_h, p).and_then(|inv| {
                        let v = mat_vec(&inv, &grad, p);
                        let q: f64 = grad.iter().zip(&v).map(|(a, c)| a * c).sum();
                        q.is_finite().then_some(q.abs())
                    });
                    if g_end < 1e-5 || (g_end < 1e-3 && nrtol_q.is_some_and(|q| q < 1e-4)) {
                        converged = true;
                    }
                }
            } else {
                // Adaptation failed on a finite-difference perturbation around `b`:
                // never keep a stale Phase-1 Hessian and claim convergence.
                converged = false;
            }
        }
        if !ll.is_finite() || ll > 1e-6 {
            converged = false;
        }

        Ok((
            MlFit {
                b,
                derivs: MlDerivs { ll, grad, neg_h },
                converged,
                iterations: iters,
            },
            enter_bfgs,
        ))
    }

    fn total_grad_with_adapts(&self, b: &[f64], adapts: &[(f64, f64)]) -> Option<Vec<f64>> {
        let sum = self.shares.sum(self.px + 1, |i| {
            let own = self.eval_panel_ll_and_grad(&self.panels[i], b, Some(adapts[i]))?;
            Some((own.0, own.1))
        })?;
        Some(sum.1)
    }

    fn panel_lls_and_adapts(&self, b: &[f64]) -> Option<PanelLlsAdapts> {
        let own = |i| self.eval_panel_inner(&self.panels[i], b, None);
        Some(self.shares.map(own)?.into_iter().unzip())
    }

    fn panel_lls_with_adapts(&self, b: &[f64], adapts: &[(f64, f64)]) -> Option<Vec<f64>> {
        let own = |i| {
            Some(
                self.eval_panel_inner(&self.panels[i], b, Some(adapts[i]))?
                    .0,
            )
        };
        self.shares.map(own)
    }

    fn panel_lls(&self, b: &[f64]) -> Option<Vec<f64>> {
        let (lls, _) = self.panel_lls_and_adapts(b)?;
        Some(lls)
    }

    /// `intmethod(aghermite)`: the nodes follow the mode of the effect.
    fn fit_at_modes(
        &self,
        (pooled, ll_c): (&[f64], f64),
        max_iter: usize,
        robust: bool,
        cancel: &crate::session::CancelToken,
    ) -> Result<ReFit, SessionError> {
        let (px, p) = (self.px, self.px + 1);
        let from = |lnsig2u: f64| {
            let mut b = pooled.to_vec();
            b.push(lnsig2u);
            b
        };
        let mut best = (self.loglik(&from(-1.0)), from(-1.0));
        for start in [-16.0, -10.0, -4.0, -2.0, -0.5, 0.5, 1.5, 2.5].map(from) {
            let ll = self.loglik(&start);
            if ll.is_finite() && ll > best.0 {
                best = (ll, start);
            }
        }
        let (mut fit, mut adapted) = self.maximize_adaptive_gh(best.1, max_iter, cancel)?;
        if max_iter >= 10
            && fit.derivs.ll < ll_c - 1e-6
            && let Ok(other) = self.maximize_adaptive_gh(from(-20.0), max_iter, cancel)
            && other.0.derivs.ll > fit.derivs.ll
        {
            (fit, adapted) = other;
        }
        // When `sigma_u -> 0`, Stata treats the boundary optimum as converged.
        let flat = fit.derivs.grad[..px].iter().all(|g| g.abs() < 1e-4);
        if max_iter >= 10 && fit.b[px] <= -13.0 && flat && fit.derivs.grad[px] <= 1e-4 {
            fit.converged |= (fit.derivs.ll - ll_c).abs() <= 1e-3;
        }
        let mut boundary = vec![false; p];
        boundary[px] = fit.b[px] <= -12.0;
        let (bread, rank) = invert_oim_psd(&fit.derivs.neg_h, p, &boundary, px);
        // Stata still counts a variance that is left out of the inverse.
        let rank = (rank + usize::from(bread[px * (p + 1)] == 0.0)).min(p);
        let mut scores = vec![0.0; if robust { self.panels.len() * p } else { 0 }];
        let nodes = self.panel_lls_and_adapts(&fit.b).filter(|_| !adapted);
        for j in 0..if robust { p } else { 0 } {
            let h = 1e-5 * fit.b[j].abs().max(1.0);
            let at = |h: f64| {
                let mut b = fit.b.clone();
                b[j] += h;
                match &nodes {
                    Some((_, nodes)) => self.panel_lls_with_adapts(&b, nodes),
                    None => self.panel_lls(&b),
                }
            };
            if let (Some(above), Some(below)) = (at(h), at(-h)) {
                let cells = scores[j..].iter_mut().step_by(p);
                for (score, (above, below)) in cells.zip(above.iter().zip(&below)) {
                    *score = (above - below) / (2.0 * h);
                }
            }
        }
        Ok(ReFit {
            fit,
            bread,
            rank,
            scores,
        })
    }
}

impl MlProblem for XtBinaryReMl<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let Some((lls, adapts)) = self.panel_lls_and_adapts(b) else {
            return f64::NEG_INFINITY;
        };
        if let Ok(mut last) = self.last.lock() {
            *last = Some((b.to_vec(), adapts));
        }
        lls.iter().fold(0.0, |total, v| total + v)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        match self.eval_all_ll_grad_neg_h(b) {
            Some((ll, grad, neg_h, _)) => MlDerivs { ll, grad, neg_h },
            None => MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; p],
                neg_h: vec![0.0; p * p],
            },
        }
    }
}

/// The derivatives of a likelihood with an index, from log likelihood, score and curvature of each
/// row.
fn pooled_derivs(
    shares: &PanelShares,
    x: &[f64],
    px: usize,
    own: impl Fn(usize) -> [f64; 3] + Sync,
) -> MlDerivs {
    let mut ll = 0.0;
    let mut grad = vec![0.0; px];
    let mut neg_h = vec![0.0; px * px];
    let mut done = 0;
    let _ = shares.for_each_group(
        |share| Some(share.map(&own).collect::<Vec<_>>()),
        |rows| {
            let mut terms = Outers::new(shares.threads(), px, px, Cells::All);
            for [li, d1, d2] in rows.into_iter().flatten() {
                let v = &x[done * px..(done + 1) * px];
                done += 1;
                ll += li;
                grad.iter_mut().zip(v).for_each(|(g, x)| *g += d1 * x);
                terms.push(&mut neg_h, d2, v);
            }
            terms.finish(&mut neg_h);
        },
    );
    MlDerivs { ll, grad, neg_h }
}

/// Execute `xtlogit depvar [indepvars] [if] [in] [weight], [re|fe|pa ...]`.
pub fn exec_xtlogit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_xt_binary_inner(session, XtBinaryKind::Logit, rest)
    })
}

/// Execute `xtprobit depvar [indepvars] [if] [in] [weight], [re|pa ...]`.
pub fn exec_xtprobit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_xt_binary_inner(session, XtBinaryKind::Probit, rest)
    })
}

#[allow(clippy::too_many_lines)]
fn exec_xt_binary_inner(
    session: &mut StataSession,
    kind: XtBinaryKind,
    rest: &str,
) -> Result<(), SessionError> {
    let cmd_name = match kind {
        XtBinaryKind::Logit => "xtlogit",
        XtBinaryKind::Probit => "xtprobit",
    };
    let (main_raw, opts_raw) = split_options(rest);
    let mut mode: Option<&str> = None;
    let mut noconstant = false;
    let mut offset_var: Option<String> = None;
    let mut n_quad = 12usize;
    let mut intmethod = XtQuadMethod::Mvaghermite;
    let mut nonest = false;
    let mut max_iter = 300usize;
    let mut stop = DEFAULT_STOP;
    let mut explicit_iterate = false;
    let mut i_override: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::<VceSpec, String>::default();
    let mut technique = Technique::default();
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    // First pass: check if `pa` is selected (if so, delegate full option string directly to `xtgee`)
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "pa" && arg.is_none() {
            let link = match kind {
                XtBinaryKind::Logit => GeeLink::Logit,
                XtBinaryKind::Probit => GeeLink::Probit,
            };
            return run_xtgee_engine(
                session,
                rest,
                Some(GeeFamily::Binomial(1.0)),
                Some(link),
                Some(GeeCorr::Exchangeable),
                Some(cmd_name),
            );
        }
    }

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "re" && arg.is_none() {
            if mode.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one of re, fe, or pa may be specified",
                ));
            }
            mode = Some("re");
        } else if lower == "fe" && arg.is_none() {
            if kind == XtBinaryKind::Probit {
                return Err(SessionError::runtime(198, "option fe not allowed"));
            }
            if mode.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one of re, fe, or pa may be specified",
                ));
            }
            mode = Some("fe");
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            noconstant = true;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?
                .trim();
            offset_var = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "intpoints", 4) || lower == "quad" {
            let k = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("intpoints() requires an integer"))?
                .trim()
                .parse::<usize>()
                .map_err(|_| SessionError::runtime(198, "invalid intpoints()"))?;
            if !(4..=195).contains(&k) {
                return Err(SessionError::runtime(
                    198,
                    "intpoints() must be between 4 and 195",
                ));
            }
            n_quad = k;
        } else if abbrev(&lower, "intmethod", 4) {
            let raw_m = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("intmethod() requires an argument"))?;
            intmethod = parse_xt_intmethod(raw_m)?;
        } else if lower == "nonest" && arg.is_none() {
            nonest = true;
        } else if lower == "i" && arg.is_some() {
            i_override = arg.clone();
        } else if lower == "vce" {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            vce_builder.set_vce(parse_vce(a)?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?
                .trim();
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            explicit_iterate = true;
        } else if lower == "or" && kind == XtBinaryKind::Logit && arg.is_none() {
            display.eform = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
        } else if stop_option(&mut stop, &lower, arg.as_deref())? {
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower)
            || lower == "asis"
            || lower == "noskip"
            || lower == "quadchk"
        {
        } else if abbrev(&lower, "constraints", 4) {
            return Err(SessionError::not_implemented(format!(
                "{cmd_name} constraints()"
            )));
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if mode != Some("fe") {
        technique.refuse_bhhh()?;
    } else if technique.vce(None, None).is_some() {
        return Err(SessionError::not_implemented("xtlogit, fe technique(bhhh)"));
    }

    if try_replay_xt(session, cmd_name, Some(cmd_name), main_raw, level, display)? {
        return Ok(());
    }

    let panel_var = require_panel_var(session, i_override.as_deref())?;
    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);

    // Conditional FE logit delegates directly to `selection_multi::run_clogit_engine`
    if mode == Some("fe") {
        if let Some(ref v) = vce_opt
            && !matches!(v, VceSpec::Oim | VceSpec::Unadjusted)
        {
            return Err(SessionError::runtime(
                198,
                format!("vce({}) not allowed with xtlogit, fe", v.stata_name()),
            ));
        }
        let (_, w_check) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
        if let Some(ref wc) = w_check
            && wc.kind == WeightKind::Frequency
        {
            return Err(SessionError::runtime(101, "fweight not allowed"));
        }
        run_clogit_engine(
            session,
            "clogit",
            rest,
            main_raw,
            &panel_var,
            offset_var.as_deref(),
            vce_opt,
            nonest,
            max_iter,
            level,
            display,
            "Conditional fixed-effects logistic regression",
            "xtlogit_fe_p",
            true,
        )?;

        return Ok(());
    }

    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
        if matches!(v, VceSpec::Opg) {
            return Err(SessionError::runtime(198, "vce(opg) not allowed"));
        }
    }

    let mut extra_num = Vec::new();
    if let Some(ref ov) = offset_var {
        extra_num.push(ov.clone());
    }
    let mut extra_any = vec![panel_var.clone()];
    if let Some(VceSpec::Cluster(ref cv)) = vce_opt {
        extra_any.push(cv.clone());
    }

    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant: !noconstant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[WeightKind::Importance],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    let vce = resolve_ml_vce(vce_opt, data.weight.as_ref().map(|w| w.kind))?;
    let robust = !matches!(vce, VceSpec::Oim | VceSpec::Unadjusted);
    if robust && (data.weight.is_some() || explicit_iterate) {
        let text = "vce(robust) and vce(cluster) not allowed with weights or iterate()";
        return Err(SessionError::runtime(198, text));
    }
    let n_orig = data.sample.n_kept();
    let full_layout = build_panel_layout(session, &panel_var, None, &data.sample)?;
    check_panel_weights_constant(
        &full_layout,
        &data.w,
        data.weight.as_ref().map(|w| w.kind).is_some(),
    )?;

    let y_bin_all: Vec<f64> = data
        .y
        .iter()
        .take(n_orig)
        .map(|&v| if v != 0.0 { 1.0 } else { 0.0 })
        .collect();
    if y_bin_all.iter().all(|&v| v == 0.0) || y_bin_all.iter().all(|&v| v == 1.0) {
        return Err(SessionError::runtime(
            2000,
            "outcome does not vary; remember: 0 = negative outcome, all other nonmissing values = positive outcome",
        ));
    }

    let off_all = if let Some(ref ov) = offset_var {
        extract_numeric_vec(session.dataset(), ov, data.sample.kept_rows())?
    } else {
        vec![0.0; n_orig]
    };

    let mut active_rows: Vec<usize> = (0..n_orig).collect();
    screen_binary_separation(
        session.dataset(),
        data.sample.kept_rows(),
        &y_bin_all,
        &mut data.expanded,
        &mut active_rows,
    )?;
    let kept = screen_collinear(&mut data.expanded, &active_rows, &data.w, !noconstant);
    if active_rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let mut esample_mask = data.sample.kept_mask();
    let mut old_to_new: Vec<Option<usize>> = vec![None; n_orig];
    for (new_idx, &old_idx) in active_rows.iter().enumerate() {
        old_to_new[old_idx] = Some(new_idx);
    }
    for (old_idx, slot) in old_to_new.iter().enumerate() {
        if slot.is_none() {
            esample_mask[data.sample.kept_rows()[old_idx]] = false;
        }
    }
    let mut kept_panels: Vec<PanelGroup> = Vec::with_capacity(full_layout.panels.len());
    for pg in full_layout.panels {
        let mut new_rows = Vec::with_capacity(pg.rows.len());
        for &old_r in &pg.rows {
            if let Some(nr) = old_to_new[old_r] {
                new_rows.push(nr);
            }
        }
        if !new_rows.is_empty() {
            kept_panels.push(PanelGroup {
                key: pg.key,
                label: pg.label,
                rows: new_rows,
                times: Vec::new(),
            });
        }
    }
    if kept_panels.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let n = active_rows.len();
    let n_g_new = kept_panels.len();
    let layout = PanelLayout {
        g_min: kept_panels.iter().map(|p| p.rows.len()).min().unwrap_or(0) as f64,
        g_max: kept_panels.iter().map(|p| p.rows.len()).max().unwrap_or(0) as f64,
        g_avg: (n as f64) / (n_g_new.max(1) as f64),
        n_g: n_g_new,
        panels: kept_panels,
        delta: full_layout.delta,
    };

    let y_bin: Vec<f64> = active_rows.iter().map(|&r| y_bin_all[r]).collect();
    if y_bin.iter().all(|&v| v == 0.0) || y_bin.iter().all(|&v| v == 1.0) {
        return Err(SessionError::runtime(
            2000,
            "outcome does not vary; remember: 0 = negative outcome, all other nonmissing values = positive outcome",
        ));
    }
    let off: Vec<f64> = active_rows.iter().map(|&r| off_all[r]).collect();
    let w_act: Vec<f64> = active_rows.iter().map(|&r| data.w[r]).collect();
    // Normalize iweights so `mean(|w_panel|) == 1.0` during optimization and OIM/sandwich
    // inversion. This guarantees exact scale invariance of convergence, step lengths, gradient
    // stopping tests, `b`, and `sigma_u` across survey-scale (`1e2..1e6`) and fractional
    // (`1e-6..1e-2`) weights while leaving unweighted fits (`w_scale == 1.0`) bit-identical.
    let w_mean_abs = layout
        .panels
        .iter()
        .map(|pg| w_act[pg.rows[0]].abs())
        .sum::<f64>()
        / (layout.panels.len().max(1) as f64);
    let w_scale = if w_mean_abs.is_finite() && w_mean_abs > 0.0 {
        w_mean_abs
    } else {
        1.0
    };
    let w_norm: Vec<f64> = if (w_scale - 1.0).abs() == 0.0 {
        w_act.clone()
    } else {
        w_act.iter().map(|&wi| wi / w_scale).collect()
    };

    let px = kept.len();
    let x_orig = gather_x(&data.expanded, &active_rows, &kept);
    let x_has_const = kept.last().is_some_and(|&c| {
        matches!(
            data.expanded.spec.columns[c].components.as_slice(),
            [FittedComponent::Constant]
        )
    });
    let (x_scale, x) = DesignScale::fit(&x_orig, &w_norm, n, px, x_has_const);
    let cancel = session.cancel_token().clone();

    // The comparison model without effects, from which the fit starts.
    let threads = session.processors();
    let link = match kind {
        XtBinaryKind::Logit => BinaryLink::Logit,
        XtBinaryKind::Probit => BinaryLink::Probit,
    };
    let at_modes = intmethod == XtQuadMethod::Aghermite;
    let (design, weights) = if at_modes {
        (&x, &w_norm)
    } else {
        (&x_orig, &w_act)
    };
    let design = (&design[..], px, x_has_const);
    let (pooled, ll) = fit_pooled(link, design, &y_bin, (weights, &off), threads, &cancel)?;
    let ll_c = if at_modes { ll * w_scale } else { ll };
    let p_act = px + 1;
    let ReFit {
        mut fit,
        bread,
        rank: rank_act,
        scores,
    } = if at_modes {
        let (gh_z, gh_lnw) = gauss_hermite_normal_log(n_quad);
        let sizes = layout.panels.iter().map(|pg| pg.rows.len());
        let numbers = |rows| 2 * rows + n_quad * (px + 2);
        let re_prob = XtBinaryReMl {
            kind,
            x: &x,
            y: &y_bin,
            w: &w_norm,
            off: &off,
            panels: &layout.panels,
            px,
            gh_z,
            gh_lnw,
            intmethod,
            shares: PanelShares::new(threads, sizes, n_quad, numbers),
            last: Mutex::new(None),
        };
        re_prob.fit_at_modes((&pooled, ll), max_iter, robust, &cancel)?
    } else {
        let panels: Vec<Vec<usize>> = layout.panels.iter().map(|pg| pg.rows.clone()).collect();
        let weight: Vec<f64> = panels.iter().map(|rows| w_act[rows[0]]).collect();
        let rows = BinaryPanels {
            x: &x_orig,
            px,
            y: &y_bin,
            off: &off,
            link: match kind {
                XtBinaryKind::Logit => Link::Logit,
                XtBinaryKind::Probit => Link::Probit,
            },
            panels: &panels,
            weight: data.weight.is_some().then_some(&weight[..]),
        };
        let nodes = (n_quad, intmethod == XtQuadMethod::Mvaghermite);
        let stop = Stop {
            iterate: max_iter,
            ..stop
        };
        let (fit, parts) = fit_binary(&rows, &pooled, nodes, stop, robust, threads, &cancel)?;
        let (mut bread, rank) = sym_invsym_pivoted(&fit.derivs.neg_h, p_act);
        let mut scores = Vec::new();
        if let Some((derivs, of_panels)) = parts {
            bread = sym_invsym_pivoted(&derivs.neg_h, p_act).0;
            scores = of_panels;
        }
        ReFit {
            fit,
            bread,
            rank,
            scores,
        }
    };
    let (mut v_act, n_clust_out) = if robust {
        let ones = vec![1.0; layout.n_g];
        let clusters = if let VceSpec::Cluster(cv) = &vce {
            let (obs_cids, n_cl) = cluster_groups(session, cv, &data.sample, &active_rows)?;
            let pcids = validate_panel_cluster_nesting(&layout, &obs_cids, cv, nonest)?;
            Some((pcids, n_cl))
        } else {
            None
        };
        let by = clusters.as_ref().map(|(ids, n_cl)| (&ids[..], *n_cl));
        let n_g = layout.n_g as f64;
        let v = sandwich(&bread, p_act, &scores, &ones, None, by, n_g);
        (v, Some(by.map_or(layout.n_g, |by| by.1)))
    } else {
        (bread, None)
    };
    if at_modes {
        let lnsig2u = fit.b[px];
        fit.b = x_scale.beta_to_orig(&fit.b[..px]);
        fit.b.push(lnsig2u);
        v_act = x_scale.unscale_vce(&v_act, p_act);
        if !robust {
            v_act.iter_mut().for_each(|v| *v /= w_scale);
        }
        fit.derivs.ll *= w_scale;
    }
    let b_act_orig = &fit.b;

    let lnsig2u = b_act_orig[px];
    let sig2u = lnsig2u.exp();
    let sigma_u = sig2u.sqrt();
    let base_var = match kind {
        XtBinaryKind::Logit => PI * PI / 3.0,
        XtBinaryKind::Probit => 1.0,
    };
    let rho = sig2u / (sig2u + base_var);
    let ll_posted = fit.derivs.ll;
    let chi2_c = (2.0 * (ll_posted - ll_c)).max(0.0);
    let p_c = if chi2_c == 0.0 {
        1.0
    } else {
        0.5 * chi2_tail(1.0, chi2_c)
    };

    let kx = data.expanded.spec.n_cols();
    let k_total = kx + 1;
    let mut act_cols = kept.clone();
    act_cols.push(kx);
    let (b_full, v_full) = embed(b_act_orig, &v_act, &act_cols, k_total);
    let mut design = data.expanded.spec;
    design.columns.push(aux_column_spec("/", "lnsig2u"));
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons: Vec<usize> = kept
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
        &non_cons,
        non_cons.len(),
        n_clust_out.map(|g| (&[][..], g)),
    );

    let n_eff = effective_n(&data.w, &active_rows, data.weight.as_ref().map(|w| w.kind));
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_g", layout.n_g as f64);
    put(&mut scalars, "g_min", layout.g_min);
    put(&mut scalars, "g_avg", layout.g_avg);
    put(&mut scalars, "g_max", layout.g_max);
    put(&mut scalars, "ll", ll_posted);
    put(&mut scalars, "ll_c", ll_c);
    put(&mut scalars, "chi2_c", chi2_c);
    put(&mut scalars, "p_c", p_c);
    put(&mut scalars, "sigma_u", sigma_u);
    put(&mut scalars, "rho", rho);
    put(&mut scalars, "n_quad", n_quad as f64);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", 2.0);
    put(&mut scalars, "k_aux", 1.0);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(
        &mut scalars,
        "rc",
        if fit.converged || explicit_iterate {
            0.0
        } else {
            430.0
        },
    );

    let title = match kind {
        XtBinaryKind::Logit => "Random-effects logistic regression",
        XtBinaryKind::Probit => "Random-effects probit regression",
    };
    let predict_prog = match kind {
        XtBinaryKind::Logit => "xtlogit_re_p",
        XtBinaryKind::Probit => "xtprobit_re_p",
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", cmd_name),
            ("cmdline", &format!("{cmd_name} {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", predict_prog),
            ("title", title),
            ("model", "re"),
            ("ivar", &panel_var),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            ("intmethod", intmethod.stata_name()),
            ("opt", "moptimize"),
            ("properties", "b V"),
        ],
    );
    if let Some(ref ov) = offset_var {
        macros.insert("offset".to_string(), ov.clone());
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), panel_var.clone());
            put(&mut scalars, "N_clust", layout.n_g as f64);
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some(g) = n_clust_out {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        _ => {}
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let res = EstimationResult {
        cmd: cmd_name.to_string(),
        depvar: data.depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: esample_mask,
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: match kind {
            XtBinaryKind::Logit => PredictionLink::Logistic,
            XtBinaryKind::Probit => PredictionLink::Probit,
        },
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)?;
    // Black-box: that is no error, only `e(rc)` tells.
    if !fit.converged {
        session.write_output_line("Warning: convergence not achieved.");
    }
    Ok(())
}

// =============================================================================================
// 4. `xtnbreg` & `xtpoisson` (HHG Beta-NB RE/FE, Gamma RE, Normal GH RE, Cond FE Poisson, PA)
// =============================================================================================

struct PooledPoissonMl<'a> {
    x: &'a [f64],
    /// The rows of `x`, without their zeros if there are many.
    rows: &'a DesignRows<'a>,
    y: &'a [f64],
    /// `ln(y!)`
    ln_factorial: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    px: usize,
    /// Of the rows.
    shares: PanelShares,
}

impl PooledPoissonMl<'_> {
    /// The mean and the log likelihood of a row.
    fn at(&self, b: &[f64]) -> impl Fn(usize) -> (f64, f64) {
        let threads = self.shares.threads();
        let etas = row_indexes(self.rows, self.off, b, 30.0, threads);
        let means = exps(&etas, threads);
        move |i| {
            let (ec, mu) = (etas[i], means[i]);
            let ll = self.w[i] * (self.y[i] * ec - mu - self.ln_factorial[i]);
            (mu, ll)
        }
    }
}

/// `off_i + x_i b` of each row `i`, but not beyond `most` on either side.
fn row_indexes(x: &DesignRows<'_>, off: &[f64], b: &[f64], most: f64, threads: usize) -> Vec<f64> {
    let mut etas = vec![no_products(); off.len()];
    let tasks = etas.chunks_mut(TASK_ROWS).enumerate().collect();
    for_each_task(threads, tasks, |(task, etas): (usize, &mut [f64])| {
        let start = task * TASK_ROWS;
        let rows = start..start + etas.len();
        x.add_dots(rows.clone(), b, etas);
        for (eta, off) in etas.iter_mut().zip(&off[rows]) {
            *eta = (off + *eta).clamp(-most, most);
        }
    });
    etas
}

/// `exp` of each number.
fn exps(etas: &[f64], threads: usize) -> Vec<f64> {
    let mut means = etas.to_vec();
    for_each_task(threads, means.chunks_mut(TASK_ROWS).collect(), vmath::exp);
    means
}

impl MlProblem for PooledPoissonMl<'_> {
    fn dim(&self) -> usize {
        self.px
    }
    fn loglik(&self, b: &[f64]) -> f64 {
        let mut ll = 0.0;
        let at = self.at(b);
        let _ = self.shares.for_each(|i| Some(at(i).1), |li| ll += li);
        ll
    }
    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let at = self.at(b);
        let own = |i: usize| {
            let (mu, li) = at(i);
            let wi = self.w[i];
            [li, wi * (self.y[i] - mu), wi * mu]
        };
        if !self.rows.leaves_out_zeros() {
            return pooled_derivs(&self.shares, self.x, self.px, own);
        }
        let (mut ll, mut grad) = (0.0, vec![0.0; self.px]);
        let mut neg_h = vec![0.0; self.px * self.px];
        let mut i = 0;
        let _ = self.shares.for_each(
            |i| Some(own(i)),
            |[li, d1, d2]| {
                ll += li;
                self.rows.add_row(i, d1, 1.0, &mut grad);
                self.rows.add_outer(i, d2, &mut neg_h, self.px);
                i += 1;
            },
        );
        MlDerivs { ll, grad, neg_h }
    }
}

/// Pooled NB1 (`dispersion(constant)`) comparison likelihood for `xtnbreg, re`.
struct PooledNb1Ml<'a> {
    x: &'a [f64],
    y: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    n: usize,
    px: usize,
    /// Of the rows.
    shares: PanelShares,
    /// Precomputed `sum_i w_i * ln_gamma(y_i + 1)` constant term hoisted out of `loglik` & `derivs`.
    const_y_sum: f64,
}

impl<'a> PooledNb1Ml<'a> {
    fn new([x, y, w, off]: [&'a [f64]; 4], n: usize, px: usize, threads: usize) -> Self {
        let const_y_sum: f64 = (0..n).map(|i| w[i] * ln_gamma(y[i] + 1.0)).sum();
        Self {
            x,
            y,
            w,
            off,
            n,
            px,
            shares: PanelShares::rows(threads, n),
            const_y_sum,
        }
    }

    fn derivs_fd(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        let ll = self.loglik(b);
        let grad_fn = |v: &[f64]| -> Vec<f64> {
            let mut g = vec![0.0; p];
            for j in 0..p {
                let h = 1e-6 * v[j].abs().max(1.0);
                let mut vp = v.to_vec();
                vp[j] += h;
                let mut vm = v.to_vec();
                vm[j] -= h;
                g[j] = (self.loglik(&vp) - self.loglik(&vm)) / (2.0 * h);
            }
            g
        };
        let grad = grad_fn(b);
        let neg_h = neg_hessian_from_grad(b, grad_fn);
        MlDerivs { ll, grad, neg_h }
    }
}

impl MlProblem for PooledNb1Ml<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }
    fn loglik(&self, b: &[f64]) -> f64 {
        let lndelta = b[self.px].clamp(-20.0, 12.0);
        let delta = lndelta.exp();
        let ln1pd = delta.ln_1p();
        let lnp_fail = lndelta - ln1pd;
        let own = |i: usize| {
            let eta: f64 = self.off[i]
                + self.x[i * self.px..(i + 1) * self.px]
                    .iter()
                    .zip(b[..self.px].iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            let ec = eta.clamp(-25.0, 25.0);
            let mu = ec.exp();
            let m = mu / delta;
            let yi = self.y[i];
            let li = ln_gamma_diff(yi, m) - m * ln1pd + yi * lnp_fail;
            Some(self.w[i] * li)
        };
        let mut ll = -self.const_y_sum;
        let _ = self.shares.for_each(own, |li| ll += li);
        ll
    }
    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let s = b[self.px];
        if s <= -19.99 || s >= 11.99 {
            return self.derivs_fd(b);
        }
        let p = self.px + 1;
        let delta = s.exp();
        let ln1pd = delta.ln_1p();
        let lnp_fail = s - ln1pd;
        let inv_1pd = 1.0 / (1.0 + delta);
        let pf = delta * inv_1pd;
        let pf_q = pf * inv_1pd;

        let mut ll = -self.const_y_sum;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let mut h_row_w = Vec::with_capacity(self.n);
        // The log likelihood, the gradient by index and by `lndelta`, and minus the second derivatives.
        let own = |i: usize| {
            let row = &self.x[i * self.px..(i + 1) * self.px];
            let mut eta = self.off[i];
            for (xij, &bj) in row.iter().zip(b[..self.px].iter()) {
                eta += xij * bj;
            }
            if eta.abs() >= 24.99 {
                return None;
            }
            let mu = eta.exp();
            let m = mu / delta;
            let yi = self.y[i];
            let wi = self.w[i];
            let li = wi * (ln_gamma_diff(yi, m) - m * ln1pd + yi * lnp_fail);

            let d1 = digamma_diff(yi, m) - ln1pd;
            let d2 = trigamma_diff(yi, m);
            let md1 = m * d1;
            let m2d2 = m * m * d2;
            let h_ee = md1 + m2d2;
            let g_eta = md1;
            let g_s = -md1 - m * pf + yi * inv_1pd;
            let nh_ee = -h_ee;
            let nh_es = h_ee + m * pf;
            let nh_ss = -(h_ee + 2.0 * m * pf - (m + yi) * pf_q);
            let first = [wi * g_eta, wi * g_s];
            Some((li, first, [wi * nh_ee, wi * nh_es, wi * nh_ss]))
        };
        let all = self
            .shares
            .for_each(own, |(li, [wg, wgs], [hw, wes, wss])| {
                let i = h_row_w.len();
                ll += li;
                grad[self.px] += wgs;
                neg_h[self.px * p + self.px] += wss;
                h_row_w.push(hw);
                let row = &self.x[i * self.px..(i + 1) * self.px];
                for (a, &xa) in row.iter().enumerate() {
                    grad[a] += wg * xa;
                    neg_h[a * p + self.px] += wes * xa;
                }
            });
        if all.is_none() {
            return self.derivs_fd(b);
        }
        accumulate_weighted_xtx(self.x, self.n, self.px, &h_row_w, &mut neg_h, p);
        for a in 0..self.px {
            neg_h[self.px * p + a] = neg_h[a * p + self.px];
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Hausman-Hall-Griliches (1984) Random-Effects Negative Binomial (`xtnbreg, re`), whose last two
/// parameters are `ln r` and `ln s`, or Conditional Fixed-Effects Negative Binomial (`xtnbreg, fe`).
struct XtNbregMl<'a> {
    random: bool,
    x: &'a [f64],
    y: &'a [f64],
    /// `ln(y!)`
    ln_factorial: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    panels: &'a [PanelGroup],
    px: usize,
    shares: PanelShares,
}

impl XtNbregMl<'_> {
    /// The mean of each row.
    fn means(&self, b: &[f64], threads: usize) -> Vec<f64> {
        let x = DesignRows::all(self.x, self.y.len(), self.px);
        exps(&row_indexes(&x, self.off, b, 25.0, threads), threads)
    }

    /// A function of the outcome and the mean of each row.
    fn of_rows(
        &self,
        means: &[f64],
        threads: usize,
        of: impl Fn(&[f64], &mut [f64]) + Sync,
    ) -> Vec<f64> {
        let mut found = means.to_vec();
        let tasks = found.chunks_mut(TASK_ROWS).zip(self.y.chunks(TASK_ROWS));
        for_each_task(threads, tasks.collect(), |(found, y)| {
            let blocks = found.chunks_mut(ROWS).zip(y.chunks(ROWS));
            blocks.for_each(|(found, y)| of(y, found));
        });
        found
    }

    fn panel_lls(&self, b: &[f64]) -> Vec<f64> {
        let threads = self.shares.threads();
        let lams = self.means(b, threads);
        let rising = self.of_rows(&lams, threads, ln_gamma_diffs);
        let shape = self.random.then(|| {
            let [r, s] = self.r_and_s(b);
            (r, s, ln_beta(r, s))
        });
        let own = |i: usize| {
            let rows = &self.panels[i].rows;
            let [mut sum_lam, mut sum_y, mut inner] = [0.0; 3];
            for &row in rows {
                sum_lam += lams[row];
                sum_y += self.y[row];
                inner += rising[row] - self.ln_factorial[row];
            }
            let ll_i = if let Some((r, s, ln_beta_rs)) = shape {
                ln_beta(r + sum_lam, s + sum_y) - ln_beta_rs + inner
            } else {
                ln_gamma(sum_y + 1.0) - ln_gamma_diff(sum_y, sum_lam) + inner
            };
            Some(self.w[rows[0]] * ll_i)
        };
        self.shares.map(own).unwrap_or_default()
    }

    fn r_and_s(&self, b: &[f64]) -> [f64; 2] {
        [b[self.px], b[self.px + 1]].map(|ln| ln.clamp(-25.0, 25.0).exp())
    }

    /// The first derivatives of the log likelihood of a panel by the sum of its means, and by `r` and
    /// `s`; then the second ones, in the order of [`PanelBends`].
    ///
    /// The part that the rows do not share out is `ln B(r + sum_lam, s + sum_y) - ln B(r, s)`. With
    /// fixed effects, `r` and `s` are zero, and only the derivatives by the sum count.
    fn of_panel(&self, [r, s]: [f64; 2], sum_lam: f64, sum_y: f64) -> ([f64; 3], PanelBends) {
        let by_sum = -digamma_diff(s + sum_y, r + sum_lam);
        let sum_sum = -trigamma_diff(s + sum_y, r + sum_lam);
        if !self.random {
            let bends = PanelBends {
                sum_sum,
                ..PanelBends::default()
            };
            return ([by_sum, 0.0, 0.0], bends);
        }
        let all = sum_lam + sum_y;
        let by_r = digamma_diff(s, r) + by_sum;
        let by_s = digamma_diff(sum_y, s) - digamma_diff(all, r + s);
        let r_s = -trigamma_diff(all, r + s);
        let bends = PanelBends {
            sum_sum,
            sum_r: sum_sum,
            sum_s: -trigamma(r + s + all),
            r_r: trigamma_diff(s, r) + sum_sum,
            s_s: trigamma_diff(sum_y, s) + r_s,
            r_s,
        };
        ([by_sum, by_r, by_s], bends)
    }
}

/// Second derivatives of the log likelihood of a panel of [`XtNbregMl`] by the sum of its means, `r`
/// and `s`.
#[derive(Default)]
struct PanelBends {
    sum_sum: f64,
    sum_r: f64,
    sum_s: f64,
    r_r: f64,
    s_s: f64,
    r_s: f64,
}

impl MlProblem for XtNbregMl<'_> {
    fn dim(&self) -> usize {
        self.px + if self.random { 2 } else { 0 }
    }
    fn loglik(&self, b: &[f64]) -> f64 {
        self.panel_lls(b).iter().sum()
    }
    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let (px, p, threads) = (self.px, self.dim(), self.shares.threads());
        let (mut grad, mut neg_h) = (vec![0.0; p], vec![0.0; p * p]);
        let lams = self.means(b, threads);
        let by_lam = self.of_rows(&lams, threads, digamma_diffs_of);
        let bends = self.of_rows(&lams, threads, trigamma_diffs_of);
        let (shape, moves) = if self.random {
            // `r` and `s` stay where they are beyond the limits of their logarithms.
            let moves = [b[px], b[px + 1]].map(|ln| f64::from(u8::from(ln.abs() < 25.0)));
            (self.r_and_s(b), moves)
        } else {
            ([0.0; 2], [0.0; 2])
        };
        let mut terms = Outers::new(threads, px, p, Cells::Upper);
        // For each panel, the sums of its rows, weighted with their means.
        let mut sums = vec![0.0; px * self.panels.len()];
        let mut factors = Vec::with_capacity(self.panels.len());
        for (g, pg) in self.panels.iter().enumerate() {
            let (mut sum_lam, mut sum_y) = (0.0, 0.0);
            for &row in &pg.rows {
                sum_lam += lams[row];
                sum_y += self.y[row];
            }
            let wp = self.w[pg.rows[0]];
            let ([by_sum, by_r, by_s], bent) = self.of_panel(shape, sum_lam, sum_y);
            let own = &mut sums[g * px..][..px];
            for &row in &pg.rows {
                let (lam, x) = (lams[row], &self.x[row * px..][..px]);
                let d_eta = wp * lam * (by_sum + by_lam[row]);
                for ((g, own), x) in grad.iter_mut().zip(&mut *own).zip(x) {
                    *g += d_eta * x;
                    *own += lam * x;
                }
                terms.push(&mut neg_h, -(d_eta + wp * lam * lam * bends[row]), x);
            }
            factors.push(-wp * bent.sum_sum);
            if self.random {
                let [r, s] = shape;
                let [move_r, move_s] = moves;
                grad[px] += wp * r * by_r;
                grad[px + 1] += wp * s * by_s;
                let (with_r, with_s) = (wp * r * move_r, wp * s * move_s);
                for (j, own) in own.iter().enumerate() {
                    neg_h[j * p + px] -= with_r * bent.sum_r * own;
                    neg_h[j * p + px + 1] -= with_s * bent.sum_s * own;
                }
                neg_h[px * p + px] -= with_r * (r * bent.r_r + by_r);
                neg_h[px * p + px + 1] -= with_r * move_s * s * bent.r_s;
                neg_h[(px + 1) * p + px + 1] -= with_s * (s * bent.s_s + by_s);
            }
        }
        if px > 0 {
            for (own, f) in sums.chunks_exact(px).zip(factors) {
                terms.push(&mut neg_h, f, own);
            }
        }
        terms.finish(&mut neg_h);
        for a in 0..p {
            for c in a + 1..p {
                neg_h[c * p + a] = neg_h[a * p + c];
            }
        }
        MlDerivs {
            ll: self.loglik(b),
            grad,
            neg_h,
        }
    }
}

/// Accurate `ln(1 + t) - t` with zero cancellation for small `|t|`.
#[inline]
fn ln_1p_minus_x(t: f64) -> f64 {
    if t.abs() < 1e-3 {
        -t * t * (0.5 - t * (1.0 / 3.0 - t * (0.25 - t * (0.2 - t / 6.0))))
    } else {
        t.ln_1p() - t
    }
}

/// Cancellation-free Stirling-difference evaluation of the Gamma-RE Poisson panel term
/// `A(Y, L, a) = lnGamma(a+Y) - lnGamma(a) - Y*ln(a+L) + a*ln(a/(a+L))` and its first two
/// derivatives `(A, dA/da, d^2 A/da^2)` valid for ALL `a > 100` and ALL `Y >= 0, L > 0`
/// (with no `Y << a` restriction) to ~1e-15 accuracy.
#[inline]
fn gamma_pois_stirling_ll_d1_d2(sum_y: f64, sum_lam: f64, a: f64) -> (f64, f64, f64) {
    let denom = a + sum_lam;
    let apy = a + sum_y;
    let diff_yl = sum_y - sum_lam;
    let w_yl = diff_yl / denom;
    let a2 = a * a;
    let apy2 = apy * apy;
    let (sdiff, d2s, ts) = if sum_y == 0.0 {
        (0.0, 0.0, 0.0)
    } else {
        let a3 = a2 * a;
        let a4 = a2 * a2;
        let a5 = a4 * a;
        let apy3 = apy2 * apy;
        let apy4 = apy2 * apy2;
        let apy5 = apy4 * apy;
        let y2 = sum_y * sum_y;
        let y3 = y2 * sum_y;
        let y4 = y2 * y2;
        let p3 = 3.0 * a2 + 3.0 * a * sum_y + y2;
        let p5 = 5.0 * a4 + 10.0 * a3 * sum_y + 10.0 * a2 * y2 + 5.0 * a * y3 + y4;
        let s1 = -sum_y / (12.0 * a * apy);
        let s3 = sum_y * p3 / (360.0 * a3 * apy3);
        let s5 = -sum_y * p5 / (1260.0 * a5 * apy5);
        let d1 = 0.5 * sum_y / (a * apy);
        let d2 = sum_y * (2.0 * a + sum_y) / (12.0 * a2 * apy2);
        let d4 =
            -sum_y * (2.0 * a + sum_y) * (2.0 * a2 + 2.0 * a * sum_y + y2) / (120.0 * a4 * apy4);
        let t1 = -0.5 * sum_y * (2.0 * a + sum_y) / (a2 * apy2);
        let t2 = -sum_y * p3 / (6.0 * a3 * apy3);
        let t4 = sum_y * p5 / (30.0 * a5 * apy5);
        (s1 + s3 + s5, d1 + d2 + d4, t1 + t2 + t4)
    };
    let ll = -sum_lam + (diff_yl * diff_yl) / denom + apy * ln_1p_minus_x(w_yl)
        - 0.5 * (sum_y / a).ln_1p()
        + sdiff;
    let d1 = ln_1p_minus_x(w_yl) + d2s;
    let d2 = (diff_yl * diff_yl) / (apy * denom * denom) + ts;
    (ll, d1, d2)
}

/// Gamma Random-Effects Poisson (`xtpoisson, re`, default).
///
/// Uses cancellation-free log-likelihood, analytical gradient, and analytical negative Hessian
/// stable for all count magnitudes (`Y = 0 .. 1e9`) and into the Poisson boundary `alpha -> 0`.
struct XtPoissonGammaReMl<'a> {
    x: &'a [f64],
    y: &'a [f64],
    /// `ln(y!)`
    ln_factorial: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    panels: &'a [PanelGroup],
    px: usize,
    shares: PanelShares,
}

/// What [`XtPoissonGammaReMl::derivs`] adds up for some panels.
#[derive(Default)]
struct GammaReParts {
    panels: Vec<GammaRePanel>,
    /// Score and curvature of each row.
    rows: Vec<[f64; 2]>,
    /// `sum lambda x` of each panel.
    s: Vec<f64>,
}

struct GammaRePanel {
    ll: f64,
    /// The factors of `sum lambda x` with itself and with `lnalpha`.
    by_s: [f64; 2],
    /// First and second derivative by `lnalpha`.
    alpha: [f64; 2],
}

impl XtPoissonGammaReMl<'_> {
    /// The linear index of each row, and its mean.
    fn row_means(&self, b: &[f64]) -> [Vec<f64>; 2] {
        let threads = self.shares.threads();
        let x = DesignRows::all(self.x, self.y.len(), self.px);
        let etas = row_indexes(&x, self.off, b, 25.0, threads);
        let means = exps(&etas, threads);
        [etas, means]
    }

    fn panel_ll(&self, pg: &PanelGroup, b: &[f64], [etas, means]: &[Vec<f64>; 2]) -> f64 {
        let lnalpha = b[self.px].clamp(-28.0, 12.0);
        let a = (-lnalpha).exp();
        let wp = self.w[pg.rows[0]];
        let mut sum_lam = 0.0;
        let mut sum_y = 0.0;
        let mut sum_y_eta = 0.0;
        let mut sum_lng_y = 0.0;
        for &row in &pg.rows {
            let yi = self.y[row];
            sum_lam += means[row];
            sum_y += yi;
            sum_y_eta += yi * etas[row];
            sum_lng_y += self.ln_factorial[row];
        }
        let gamma_part = if a > 100.0 {
            gamma_pois_stirling_ll_d1_d2(sum_y, sum_lam, a).0
        } else {
            let denom = a + sum_lam;
            let u = sum_lam / denom;
            ln_gamma_diff(sum_y, a) + a * (-u).ln_1p() - sum_y * denom.ln()
        };
        let ll_i = sum_y_eta - sum_lng_y + gamma_part;
        wp * ll_i
    }

    fn panel_lls(&self, b: &[f64]) -> Vec<f64> {
        let means = self.row_means(b);
        let own = |i: usize| Some(self.panel_ll(&self.panels[i], b, &means));
        self.shares.map(own).unwrap_or_default()
    }
}

impl MlProblem for XtPoissonGammaReMl<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }
    fn loglik(&self, b: &[f64]) -> f64 {
        self.panel_lls(b).iter().sum()
    }
    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        let px = self.px;
        let lnalpha = b[px].clamp(-28.0, 12.0);
        let a = (-lnalpha).exp();
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let [etas, means] = self.row_means(b);
        let own = |pg: &PanelGroup, parts: &mut GammaReParts| {
            let (first, at) = (parts.rows.len(), parts.s.len());
            parts.s.resize(at + px, 0.0);
            let s_vec = &mut parts.s[at..];
            let wp = self.w[pg.rows[0]];
            let mut sum_lam = 0.0;
            let mut sum_y = 0.0;
            let mut sum_y_eta = 0.0;
            let mut sum_lng_y = 0.0;
            for &row in &pg.rows {
                let xrow = &self.x[row * px..(row + 1) * px];
                let (lam, yi) = (means[row], self.y[row]);
                parts.rows.push([yi, lam]);
                sum_lam += lam;
                sum_y += yi;
                sum_y_eta += yi * etas[row];
                sum_lng_y += self.ln_factorial[row];
                for (sj, &xij) in s_vec.iter_mut().zip(xrow.iter()) {
                    *sj += lam * xij;
                }
            }
            let denom = a + sum_lam;
            let d2 = denom * denom;
            let ratio = (a + sum_y) / denom;
            let (gamma_part, dll_da, d2ll_da2) = if a > 100.0 {
                gamma_pois_stirling_ll_d1_d2(sum_y, sum_lam, a)
            } else {
                let u = sum_lam / denom;
                let gp = ln_gamma_diff(sum_y, a) + a * (-u).ln_1p() - sum_y * denom.ln();
                let d1 = digamma_diff(sum_y, a) + (-u).ln_1p() + (sum_lam - sum_y) / denom;
                let d2v = trigamma_diff(sum_y, a) + sum_y / d2 + (sum_lam * sum_lam) / (a * d2);
                (gp, d1, d2v)
            };
            // Gradient and exact analytical negative Hessian for beta-beta block
            for row in &mut parts.rows[first..] {
                let [yi, lam] = *row;
                *row = [wp * (yi - ratio * lam), wp * ratio * lam];
            }
            parts.panels.push(GammaRePanel {
                ll: wp * (sum_y_eta - sum_lng_y + gamma_part),
                by_s: [wp * ratio / denom, wp * a * (sum_y - sum_lam) / d2],
                alpha: [wp * (-a * dll_da), wp * (-a * dll_da - a * a * d2ll_da2)],
            });
        };
        let mut panels = self.panels.iter();
        let _ = self.shares.for_each_group(
            |share| {
                let mut parts = GammaReParts::default();
                self.panels[share].iter().for_each(|pg| own(pg, &mut parts));
                Some(parts)
            },
            |group| {
                let mut terms = Outers::new(self.shares.threads(), px, p, Cells::Upper);
                for parts in &group {
                    let mut rows = parts.rows.iter();
                    for (at, (part, pg)) in parts.panels.iter().zip(&mut panels).enumerate() {
                        let s = &parts.s[at * px..][..px];
                        ll += part.ll;
                        for (&row, &[d_eta, h_wt]) in pg.rows.iter().zip(&mut rows) {
                            let v = &self.x[row * px..(row + 1) * px];
                            grad.iter_mut().zip(v).for_each(|(g, x)| *g += d_eta * x);
                            terms.push(&mut neg_h, h_wt, v);
                        }
                        let [rank1_wt, h_ba_fac] = part.by_s;
                        terms.push(&mut neg_h, -rank1_wt, s);
                        grad[px] += part.alpha[0];
                        neg_h[px * p + px] += part.alpha[1];
                        for (j, &sj) in s.iter().enumerate() {
                            neg_h[j * p + px] += h_ba_fac * sj;
                        }
                    }
                }
                terms.finish(&mut neg_h);
            },
        );
        for j in 0..p {
            for c in (j + 1)..p {
                neg_h[c * p + j] = neg_h[j * p + c];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Normal-RE Poisson via 12-point adaptive Gauss-Hermite quadrature (`xtpoisson, re normal`).
struct XtPoissonNormalReMl<'a> {
    x: &'a [f64],
    y: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    panels: &'a [PanelGroup],
    px: usize,
    shares: PanelShares,
    gh_z: Vec<f64>,
    gh_lnw: Vec<f64>,
    intmethod: XtQuadMethod,
}

impl XtPoissonNormalReMl<'_> {
    fn eval_panel_inner(
        &self,
        pg: &PanelGroup,
        b: &[f64],
        frozen: Option<(f64, f64)>,
    ) -> Option<(f64, (f64, f64))> {
        let lnsig2u = b[self.px].clamp(-28.0, 12.0);
        let sig_u = (0.5 * lnsig2u).exp();
        let sig2u = lnsig2u.exp();
        let inv_sig2 = (-lnsig2u).exp();
        let wp = self.w[pg.rows[0]];
        let mut sum_y = 0.0;
        let mut sum_y_xb = 0.0;
        let mut sum_lng_y = 0.0;
        let mut sum_exp_xb = 0.0;
        for &r in &pg.rows {
            let xb: f64 = self.off[r]
                + self.x[r * self.px..(r + 1) * self.px]
                    .iter()
                    .zip(b[..self.px].iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            let xbc = xb.clamp(-25.0, 25.0);
            let yi = self.y[r];
            sum_y += yi;
            sum_y_xb += yi * xbc;
            sum_lng_y += ln_gamma(yi + 1.0);
            sum_exp_xb += xbc.exp();
        }
        let use_direct_prior = self.intmethod == XtQuadMethod::Ghermite
            || matches!(frozen, Some((_, ta)) if ta <= 0.0)
            || (frozen.is_none() && sig2u * sum_exp_xb < 1e-5);
        if use_direct_prior {
            let mut log_terms = Vec::with_capacity(self.gh_z.len());
            let mut max_lt = f64::NEG_INFINITY;
            for (&zq, &lnw) in self.gh_z.iter().zip(&self.gh_lnw) {
                let uq = sig_u * zq;
                let uc = uq.clamp(-25.0, 25.0);
                // Factor `-sum_exp_xb` out of log-sum-exp so `ll_u` stays O(sig_u) without cancellation
                let ll_u = sum_y * uc - sum_exp_xb * uc.exp_m1();
                let lt = lnw + ll_u;
                if lt > max_lt {
                    max_lt = lt;
                }
                log_terms.push(lt);
            }
            if !max_lt.is_finite() {
                return None;
            }
            let sum_e: f64 = log_terms.iter().map(|&t| (t - max_lt).exp()).sum();
            if !(sum_e > 0.0 && sum_e.is_finite()) {
                return None;
            }
            return Some((
                wp * (sum_y_xb - sum_exp_xb - sum_lng_y + max_lt + sum_e.ln()),
                (0.0, 0.0),
            ));
        }
        let (u_hat, tau) = if let Some(ad) = frozen {
            ad
        } else {
            let mut uh = 0.0_f64;
            for _ in 0..20 {
                let eu = uh.clamp(-20.0, 20.0).exp();
                let g = sum_y - sum_exp_xb * eu - uh * inv_sig2;
                let neg_h = sum_exp_xb * eu + inv_sig2;
                let step = (g / neg_h.max(1e-12)).clamp(-3.0, 3.0);
                uh += step;
                if step.abs() < 1e-12 {
                    break;
                }
            }
            let neg_h_hat = sum_exp_xb * uh.clamp(-20.0, 20.0).exp() + inv_sig2;
            (uh, (1.0 / neg_h_hat.max(1e-12)).sqrt())
        };
        let log_scale = (tau / sig_u).ln();
        let mut log_terms = Vec::with_capacity(self.gh_z.len());
        let mut max_lt = f64::NEG_INFINITY;
        for (&zq, &lnw) in self.gh_z.iter().zip(&self.gh_lnw) {
            let uq = u_hat + tau * zq;
            let ll_u = sum_y * uq - sum_exp_xb * uq.clamp(-25.0, 25.0).exp();
            let lt = lnw + log_scale + 0.5 * zq * zq - 0.5 * uq * uq * inv_sig2 + ll_u;
            if lt > max_lt {
                max_lt = lt;
            }
            log_terms.push(lt);
        }
        if !max_lt.is_finite() {
            return None;
        }
        let sum_e: f64 = log_terms.iter().map(|&t| (t - max_lt).exp()).sum();
        if !(sum_e > 0.0 && sum_e.is_finite()) {
            return None;
        }
        Some((
            wp * (sum_y_xb - sum_lng_y + max_lt + sum_e.ln()),
            (u_hat, tau),
        ))
    }

    fn eval_panel_ll_and_grad(
        &self,
        pg: &PanelGroup,
        b: &[f64],
        frozen: Option<(f64, f64)>,
    ) -> Option<(f64, Vec<f64>, (f64, f64))> {
        let p = self.px + 1;
        let lnsig2u = b[self.px].clamp(-28.0, 12.0);
        let sig_u = (0.5 * lnsig2u).exp();
        let sig2u = lnsig2u.exp();
        let inv_sig2 = (-lnsig2u).exp();
        let wp = self.w[pg.rows[0]];
        let mut sum_y = 0.0;
        let mut sum_y_xb = 0.0;
        let mut sum_lng_y = 0.0;
        let mut sum_exp_xb = 0.0;
        let mut sum_yx = vec![0.0; self.px];
        let mut sum_ex = vec![0.0; self.px];
        for &r in &pg.rows {
            let xr = &self.x[r * self.px..(r + 1) * self.px];
            let xb: f64 = self.off[r]
                + xr.iter()
                    .zip(b[..self.px].iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            let xbc = xb.clamp(-25.0, 25.0);
            let ex = xbc.exp();
            let yi = self.y[r];
            sum_y += yi;
            sum_y_xb += yi * xbc;
            sum_lng_y += ln_gamma(yi + 1.0);
            sum_exp_xb += ex;
            for j in 0..self.px {
                sum_yx[j] += yi * xr[j];
                sum_ex[j] += ex * xr[j];
            }
        }
        let use_direct_prior = self.intmethod == XtQuadMethod::Ghermite
            || matches!(frozen, Some((_, ta)) if ta <= 0.0)
            || (frozen.is_none() && sig2u * sum_exp_xb < 1e-5);
        let (u_hat, tau) = if use_direct_prior {
            (0.0, 0.0)
        } else if let Some(ad) = frozen {
            ad
        } else {
            let mut uh = 0.0_f64;
            for _ in 0..20 {
                let eu = uh.clamp(-20.0, 20.0).exp();
                let g = sum_y - sum_exp_xb * eu - uh * inv_sig2;
                let neg_h = sum_exp_xb * eu + inv_sig2;
                let step = (g / neg_h.max(1e-12)).clamp(-3.0, 3.0);
                uh += step;
                if step.abs() < 1e-12 {
                    break;
                }
            }
            let neg_h_hat = sum_exp_xb * uh.clamp(-20.0, 20.0).exp() + inv_sig2;
            (uh, (1.0 / neg_h_hat.max(1e-12)).sqrt())
        };
        let log_scale = if use_direct_prior {
            0.0
        } else {
            (tau / sig_u).ln()
        };
        let nq = self.gh_z.len();
        let mut log_terms = Vec::with_capacity(nq);
        let mut uqs = Vec::with_capacity(nq);
        let mut euqs = Vec::with_capacity(nq);
        let mut max_lt = f64::NEG_INFINITY;
        for (&zq, &lnw) in self.gh_z.iter().zip(&self.gh_lnw) {
            let uq = if use_direct_prior {
                sig_u * zq
            } else {
                u_hat + tau * zq
            };
            let uc = uq.clamp(-25.0, 25.0);
            let euq = uc.exp();
            let lt = if use_direct_prior {
                lnw + sum_y * uc - sum_exp_xb * uc.exp_m1()
            } else {
                lnw + log_scale + 0.5 * zq * zq - 0.5 * uq * uq * inv_sig2 + sum_y * uq
                    - sum_exp_xb * euq
            };
            if lt > max_lt {
                max_lt = lt;
            }
            log_terms.push(lt);
            uqs.push(uq);
            euqs.push(euq);
        }
        if !max_lt.is_finite() {
            return None;
        }
        let exps: Vec<f64> = log_terms.iter().map(|&t| (t - max_lt).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        if !(sum_e > 0.0 && sum_e.is_finite()) {
            return None;
        }
        let ll = if use_direct_prior {
            wp * (sum_y_xb - sum_exp_xb - sum_lng_y + max_lt + sum_e.ln())
        } else {
            wp * (sum_y_xb - sum_lng_y + max_lt + sum_e.ln())
        };
        let mut e_eu = 0.0;
        let mut g_ls = 0.0;
        for q in 0..nq {
            let pq = exps[q] / sum_e;
            e_eu += pq * euqs[q];
            if use_direct_prior {
                g_ls += pq * (0.5 * uqs[q] * (sum_y - sum_exp_xb * euqs[q]));
            } else {
                g_ls += pq * (0.5 * uqs[q] * uqs[q] * inv_sig2 - 0.5);
            }
        }
        let mut grad = vec![0.0; p];
        for j in 0..self.px {
            grad[j] = wp * (sum_yx[j] - sum_ex[j] * e_eu);
        }
        grad[self.px] = wp * g_ls;
        Some((ll, grad, (u_hat, tau)))
    }

    fn total_ll_and_grad(&self, b: &[f64]) -> Option<(f64, Vec<f64>)> {
        self.shares.sum(self.px + 1, |i| {
            let (li, gi, _) = self.eval_panel_ll_and_grad(&self.panels[i], b, None)?;
            Some((li, gi))
        })
    }

    fn total_grad_with_adapts(&self, b: &[f64], adapts: &[(f64, f64)]) -> Option<Vec<f64>> {
        let sum = self.shares.sum(self.px + 1, |i| {
            let own = self.eval_panel_ll_and_grad(&self.panels[i], b, Some(adapts[i]))?;
            Some((own.0, own.1))
        })?;
        Some(sum.1)
    }

    fn panel_lls(&self, b: &[f64]) -> Option<Vec<f64>> {
        let own = |i| Some(self.eval_panel_inner(&self.panels[i], b, None)?.0);
        self.shares.map(own)
    }
}

impl MlProblem for XtPoissonNormalReMl<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }
    fn loglik(&self, b: &[f64]) -> f64 {
        let Some(lls) = self.panel_lls(b) else {
            return f64::NEG_INFINITY;
        };
        lls.iter().fold(0.0, |total, v| total + v)
    }
    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut adapts = Vec::with_capacity(self.panels.len());
        let all = self.shares.for_each(
            |i| self.eval_panel_ll_and_grad(&self.panels[i], b, None),
            |(li, gi, ad)| {
                ll += li;
                for (dst, &src) in grad.iter_mut().zip(&gi) {
                    *dst += src;
                }
                adapts.push(ad);
            },
        );
        if all.is_none() {
            return MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; p],
                neg_h: vec![0.0; p * p],
            };
        }
        let grad_fn = |x: &[f64]| -> Vec<f64> {
            self.total_grad_with_adapts(x, &adapts)
                .unwrap_or_else(|| vec![0.0; p])
        };
        let neg_h = self.shares.neg_hessian(b, grad_fn);
        MlDerivs { ll, grad, neg_h }
    }
}

/// Conditional Fixed-Effects Poisson (`xtpoisson, fe`) — exact analytic gradient & Hessian.
struct XtPoissonFeMl<'a> {
    x: &'a DesignRows<'a>,
    /// The rows of the panels, if they are zero in most columns.
    columns: Option<PanelColumns>,
    y: &'a [f64],
    /// `ln(y!)`
    ln_factorial: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    panels: &'a [PanelGroup],
    px: usize,
}

/// `exp(eta - most)` of each number, written over `out`.
fn exps_below(etas: &[f64], most: f64, out: &mut Vec<f64>) {
    out.clear();
    out.extend(etas.iter().map(|eta| eta - most));
    vmath::exp(out);
}

impl XtPoissonFeMl<'_> {
    fn row_indexes(&self, b: &[f64]) -> Vec<f64> {
        row_indexes(self.x, self.off, b, 500.0, self.x.threads())
    }

    fn panel_scores(&self, b: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.panels.len() * self.px];
        let (indexes, mut exps) = (self.row_indexes(b), Vec::new());
        for (p_idx, pg) in self.panels.iter().enumerate() {
            let wp = self.w[pg.rows[0]];
            let m = pg.rows.len();
            let mut etas = Vec::with_capacity(m);
            let mut max_e = f64::NEG_INFINITY;
            let mut sum_y = 0.0;
            for &row in &pg.rows {
                let e = indexes[row];
                if e > max_e {
                    max_e = e;
                }
                etas.push(e);
                sum_y += self.y[row];
            }
            exps_below(&etas, max_e, &mut exps);
            let sum_e: f64 = exps.iter().sum();
            for (k, &row) in pg.rows.iter().enumerate() {
                let p_k = exps[k] / sum_e;
                let diff = wp * (self.y[row] - sum_y * p_k);
                let out = &mut out[p_idx * self.px..][..self.px];
                self.x.add_row(row, diff, 1.0, out);
            }
        }
        out
    }
}

impl MlProblem for XtPoissonFeMl<'_> {
    fn dim(&self) -> usize {
        self.px
    }
    fn loglik(&self, b: &[f64]) -> f64 {
        let mut ll = 0.0;
        let indexes = self.row_indexes(b);
        let (mut etas, mut exps) = (Vec::new(), Vec::new());
        for pg in self.panels {
            let wp = self.w[pg.rows[0]];
            etas.clear();
            let mut max_e = f64::NEG_INFINITY;
            let mut sum_y = 0.0;
            let mut sum_y_eta = 0.0;
            let mut sum_lng_y = 0.0;
            for &row in &pg.rows {
                let e = indexes[row];
                if e > max_e {
                    max_e = e;
                }
                let yi = self.y[row];
                etas.push(e);
                sum_y += yi;
                sum_y_eta += yi * e;
                sum_lng_y += self.ln_factorial[row];
            }
            exps_below(&etas, max_e, &mut exps);
            let lse = max_e + exps.iter().sum::<f64>().ln();
            let li = sum_y_eta - sum_y * lse + ln_gamma(sum_y + 1.0) - sum_lng_y;
            ll += wp * li;
        }
        ll
    }
    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let mut ll = 0.0;
        let mut grad = vec![0.0; self.px];
        let mut neg_h = vec![0.0; self.px * self.px];
        let indexes = self.row_indexes(b);
        let columns = self.columns.as_ref().filter(|_| small(b));
        let (mut etas, mut probs) = (Vec::new(), Vec::new());
        let (mut xbar, mut dev) = (Vec::new(), Vec::new());
        for (g, pg) in self.panels.iter().enumerate() {
            let wp = self.w[pg.rows[0]];
            etas.clear();
            let mut max_e = f64::NEG_INFINITY;
            let mut sum_y = 0.0;
            let mut sum_y_eta = 0.0;
            let mut sum_lng_y = 0.0;
            for &row in &pg.rows {
                let e = indexes[row];
                if e > max_e {
                    max_e = e;
                }
                let yi = self.y[row];
                etas.push(e);
                sum_y += yi;
                sum_y_eta += yi * e;
                sum_lng_y += self.ln_factorial[row];
            }
            exps_below(&etas, max_e, &mut probs);
            let sum_e: f64 = probs.iter().sum();
            let lse = max_e + sum_e.ln();
            ll += wp * (sum_y_eta - sum_y * lse + ln_gamma(sum_y + 1.0) - sum_lng_y);
            probs.iter_mut().for_each(|p| *p /= sum_e);

            let wy = wp * sum_y;
            let own = columns
                .filter(|_| small(&[wp, sum_y]))
                .map(|columns| columns.panel(g));
            let cols = own.map(|(cols, _)| cols);
            let width = cols.map_or(self.px, <[u32]>::len);
            let regressors = |at: usize| match own {
                Some((_, rows)) => Cow::Borrowed(&rows[at * width..][..width]),
                None => self.x.row(pg.rows[at]),
            };
            xbar.clear();
            xbar.resize(width, 0.0);
            for (at, (pk, &row)) in probs.iter().zip(&pg.rows).enumerate() {
                let (x, diff) = (regressors(at), wp * (self.y[row] - sum_y * pk));
                match cols {
                    Some(cols) => cols
                        .iter()
                        .zip(&*x)
                        .for_each(|(&c, x)| grad[c as usize] += diff * x),
                    None => grad.iter_mut().zip(&*x).for_each(|(g, x)| *g += diff * x),
                }
                xbar.iter_mut()
                    .zip(&*x)
                    .for_each(|(mean, x)| *mean += pk * x);
            }
            dev.clear();
            for at in 0..pg.rows.len() {
                let x = regressors(at);
                dev.extend(x.iter().zip(&xbar).map(|(x, mean)| x - mean));
            }
            add_products(&mut neg_h, self.px, cols, (&dev, &dev), |k| wy * probs[k]);
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Execute `xtnbreg depvar [indepvars] [if] [in] [weight], [re|fe|pa ...]`.
pub fn exec_xtnbreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_xt_count_inner(session, true, rest)
    })
}

/// Execute `xtpoisson depvar [indepvars] [if] [in] [weight], [re|fe|pa normal ...]`.
pub fn exec_xtpoisson(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_xt_count_inner(session, false, rest)
    })
}

#[allow(clippy::too_many_lines)]
fn exec_xt_count_inner(
    session: &mut StataSession,
    is_nb: bool,
    rest: &str,
) -> Result<(), SessionError> {
    let cmd_name = if is_nb { "xtnbreg" } else { "xtpoisson" };
    let (main_raw, opts_raw) = split_options(rest);
    let mut mode: Option<&str> = None;
    let mut normal_re = false;
    let mut noconstant = false;
    let mut offset_var: Option<String> = None;
    let mut exposure_var: Option<String> = None;
    let mut n_quad = 12usize;
    let mut intmethod = XtQuadMethod::Mvaghermite;
    let mut nonest = false;
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut i_override: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::<VceSpec, String>::default();
    let mut technique = Technique::default();
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "pa" && arg.is_none() {
            let fam = if is_nb {
                GeeFamily::NBinomial(1.0)
            } else {
                GeeFamily::Poisson
            };
            return run_xtgee_engine(
                session,
                rest,
                Some(fam),
                Some(GeeLink::Log),
                Some(GeeCorr::Exchangeable),
                Some(cmd_name),
            );
        }
    }

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "re" && arg.is_none() {
            if mode.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one of re, fe, or pa may be specified",
                ));
            }
            mode = Some("re");
        } else if lower == "fe" && arg.is_none() {
            if mode.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one of re, fe, or pa may be specified",
                ));
            }
            mode = Some("fe");
        } else if abbrev(&lower, "normal", 4) && !is_nb && arg.is_none() {
            normal_re = true;
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            noconstant = true;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?
                .trim();
            offset_var = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "exposure", 3) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("exposure() requires a variable"))?
                .trim();
            exposure_var = Some(resolve_single_var(session, v));
        } else if abbrev(&lower, "intpoints", 4) || lower == "quad" {
            let k = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("intpoints() requires an integer"))?
                .trim()
                .parse::<usize>()
                .map_err(|_| SessionError::runtime(198, "invalid intpoints()"))?;
            if !(4..=195).contains(&k) {
                return Err(SessionError::runtime(
                    198,
                    "intpoints() must be between 4 and 195",
                ));
            }
            n_quad = k;
        } else if abbrev(&lower, "intmethod", 4) {
            let raw_m = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("intmethod() requires an argument"))?;
            intmethod = parse_xt_intmethod(raw_m)?;
        } else if lower == "nonest" && arg.is_none() {
            nonest = true;
        } else if lower == "i" && arg.is_some() {
            i_override = arg.clone();
        } else if lower == "vce" {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            vce_builder.set_vce(parse_vce(a)?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?
                .trim();
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            explicit_iterate = true;
        } else if lower == "irr" && arg.is_none() {
            display.eform = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
            technique.refuse_bhhh()?;
        } else if is_ignorable_ml_option(&lower) || lower == "noskip" {
        } else if abbrev(&lower, "constraints", 4) {
            return Err(SessionError::not_implemented(format!(
                "{cmd_name} constraints()"
            )));
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if offset_var.is_some() && exposure_var.is_some() {
        return Err(SessionError::runtime(
            198,
            "options offset() and exposure() may not be combined",
        ));
    }
    let is_fe = mode == Some("fe");
    if normal_re && is_fe {
        return Err(SessionError::runtime(198, "option normal not allowed"));
    }
    if normal_re && nonest {
        return Err(SessionError::runtime(198, "option nonest not allowed"));
    }

    if try_replay_xt(session, cmd_name, Some(cmd_name), main_raw, level, display)? {
        return Ok(());
    }

    let panel_var = require_panel_var(session, i_override.as_deref())?;
    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
        if is_nb {
            if !matches!(v, VceSpec::Oim | VceSpec::Unadjusted) {
                return Err(SessionError::runtime(
                    198,
                    format!("vce({}) not allowed", v.stata_name()),
                ));
            }
        } else if is_fe {
            if !matches!(v, VceSpec::Unadjusted | VceSpec::Robust) {
                return Err(SessionError::runtime(
                    198,
                    format!("vce({}) not allowed", v.stata_name()),
                ));
            }
        } else if matches!(v, VceSpec::Opg) {
            return Err(SessionError::runtime(198, "vce(opg) not allowed"));
        }
    }

    let mut extra_num = Vec::new();
    if let Some(ref ov) = offset_var {
        extra_num.push(ov.clone());
    }
    if let Some(ref ev) = exposure_var {
        extra_num.push(ev.clone());
    }
    let mut extra_any = vec![panel_var.clone()];
    if let Some(VceSpec::Cluster(ref cv)) = vce_opt {
        extra_any.push(cv.clone());
    }

    // Note: `xtpoisson, fe` has NO `_cons`, whereas `xtnbreg, fe` RETAINS `_cons`!
    let include_const = if is_fe && !is_nb { false } else { !noconstant };
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant: include_const,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[WeightKind::Importance],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    let vce = resolve_ml_vce(vce_opt, data.weight.as_ref().map(|w| w.kind))?;
    let n_orig = data.sample.n_kept();
    if data.y.iter().any(|&v| v < 0.0) {
        return Err(SessionError::runtime(
            459,
            format!("{} must be greater than or equal to zero", data.depvar),
        ));
    }

    let full_layout = build_panel_layout(session, &panel_var, None, &data.sample)?;
    check_panel_weights_constant(
        &full_layout,
        &data.w,
        data.weight.as_ref().map(|w| w.kind).is_some(),
    )?;

    let mut off_all = vec![0.0; n_orig];
    if let Some(ref ov) = offset_var {
        off_all = extract_numeric_vec(session.dataset(), ov, data.sample.kept_rows())?;
    } else if let Some(ref ev) = exposure_var {
        let evs = extract_numeric_vec(session.dataset(), ev, data.sample.kept_rows())?;
        for i in 0..n_orig {
            if evs[i] <= 0.0 {
                return Err(SessionError::runtime(
                    459,
                    format!("exposure variable {ev} must be strictly positive"),
                ));
            }
            off_all[i] = evs[i].ln();
        }
    }

    // For FE (`xtnbreg, fe` and `xtpoisson, fe`), drop singleton panels (`T_i == 1`) and all-zero panels!
    let mut active_rows = Vec::new();
    let mut panels: Vec<PanelGroup> = Vec::new();
    let mut esample_mask = data.sample.kept_mask();
    if is_fe {
        for pg in &full_layout.panels {
            let sum_y: f64 = pg.rows.iter().map(|&r| data.y[r]).sum();
            if pg.rows.len() < 2 || sum_y <= 0.0 {
                for &r in &pg.rows {
                    esample_mask[data.sample.kept_rows()[r]] = false;
                }
                continue;
            }
            let mut new_rows = Vec::with_capacity(pg.rows.len());
            for &r in &pg.rows {
                let idx = active_rows.len();
                active_rows.push(r);
                new_rows.push(idx);
            }
            panels.push(PanelGroup {
                key: pg.key.clone(),
                label: pg.label.clone(),
                rows: new_rows,
                times: Vec::new(),
            });
        }
        if panels.is_empty() {
            return Err(SessionError::runtime(
                2000,
                "no observations (all groups dropped due to single obs or all zero outcomes)",
            ));
        }
    } else {
        active_rows = (0..n_orig).collect();
        panels = full_layout.panels.clone();
    }

    let n = active_rows.len();
    let y: Vec<f64> = active_rows.iter().map(|&r| data.y[r]).collect();
    let w: Vec<f64> = active_rows.iter().map(|&r| data.w[r]).collect();
    let off: Vec<f64> = active_rows.iter().map(|&r| off_all[r]).collect();
    // Pass full-length `&data.w` because `screen_collinear` indexes weights by `active_rows[k]`!
    let mut kept = screen_collinear(&mut data.expanded, &active_rows, &data.w, include_const);
    // For `xtpoisson, fe`, drop covariates that are constant within every active panel
    // (matches Stata `note: <var> dropped because it is constant within group`).
    if is_fe && !is_nb {
        let mut varying = Vec::with_capacity(kept.len());
        let mut dropped_indices = Vec::new();
        for &c in &kept {
            let col = &data.expanded.full_columns[c];
            let has_within_var = panels.iter().any(|pg| {
                let first = col[active_rows[pg.rows[0]]];
                pg.rows
                    .iter()
                    .any(|&r| (col[active_rows[r]] - first).abs() > 1e-12 * first.abs().max(1.0))
            });
            if has_within_var {
                varying.push(c);
            } else {
                dropped_indices.push(c);
            }
        }
        if !dropped_indices.is_empty() {
            // Remove time-invariant columns completely from `data.expanded.spec` (Stata drops them from e(b))
            let drop_set: BTreeSet<usize> = dropped_indices.into_iter().collect();
            let mut new_cols = Vec::new();
            let mut new_full = Vec::new();
            let mut remap = BTreeMap::new();
            for (idx, (spec_c, vals_c)) in data
                .expanded
                .spec
                .columns
                .into_iter()
                .zip(data.expanded.full_columns.into_iter())
                .enumerate()
            {
                if !drop_set.contains(&idx) {
                    remap.insert(idx, new_cols.len());
                    new_cols.push(spec_c);
                    new_full.push(vals_c);
                }
            }
            data.expanded.spec.columns = new_cols;
            data.expanded.full_columns = new_full;
            kept = varying
                .into_iter()
                .filter_map(|c| remap.get(&c).copied())
                .collect();
        }
    }
    let px = kept.len();
    let x = gather_x(&data.expanded, &active_rows, &kept);
    let cancel = session.cancel_token().clone();

    let n_g = panels.len();
    let g_min = panels.iter().map(|p| p.rows.len()).min().unwrap_or(0) as f64;
    let g_max = panels.iter().map(|p| p.rows.len()).max().unwrap_or(0) as f64;
    let g_avg = (n as f64) / (n_g.max(1) as f64);
    let n_eff = effective_n(
        &w,
        &(0..n).collect::<Vec<_>>(),
        data.weight.as_ref().map(|w| w.kind),
    );

    // Build filtered layout for cluster nesting validation
    let eff_layout = PanelLayout {
        panels: panels.clone(),
        n_g,
        g_min,
        g_avg,
        g_max,
        delta: 1.0,
    };

    // Standardize X once for ALL count panel models (`xtnbreg re|fe`, `xtpoisson re|normal|fe`)
    // so large-scale covariates (e.g. `pop ~ 3e6`) keep O(1) gradients and Hessians.
    let x_has_const = kept.last().is_some_and(|&c| {
        matches!(
            data.expanded.spec.columns[c].components.as_slice(),
            [FittedComponent::Constant]
        )
    });
    let (x_scale, x_std) = DesignScale::fit(&x, &w, n, px, x_has_const);

    // Pooled Poisson starting fit (gives instant well-conditioned beta0 + `ll_c` for xtpoisson, re)
    let threads = session.processors();
    // An observation costs about as much as so many quadrature points.
    let shares = |points: usize| {
        let sizes = panels.iter().map(|pg| pg.rows.len());
        PanelShares::new(threads, sizes, points, |rows| 2 * rows + 2 * px)
    };
    let std_rows = DesignRows::of(&x_std[..], n, px, 1);
    let ln_factorial = ln_factorials(&y);
    let pois_prob = PooledPoissonMl {
        x: &x_std,
        rows: &std_rows,
        y: &y,
        ln_factorial: &ln_factorial,
        w: &w,
        off: &off,
        px,
        shares: PanelShares::rows(threads, n),
    };
    let y_l0: Vec<f64> = (0..n).map(|i| (y[i] + 0.5).ln() - off[i]).collect();
    let b_pois0 = weighted_ols(&x_std, &y_l0, &w, n, px).unwrap_or_else(|| vec![0.0; px]);
    let pois_fit = maximize_damped(&pois_prob, b_pois0, max_iter, &cancel)?;

    let mut scalars = BTreeMap::new();
    let mut aux_cols: Vec<FittedColumnSpec> = Vec::new();
    let (b_act_std, v_act_std, rank_act, n_clust_out, ll, iters, converged) = if is_nb && !is_fe {
        // xtnbreg, re (HHG Beta-NB; comparison model is pooled NB1 `dispersion(constant)`)
        let nb1_prob = PooledNb1Ml::new([&x_std, &y, &w, &off], n, px, threads);
        let mut nb1_b0 = pois_fit.b.clone();
        nb1_b0.push(-1.0);
        let nb1_fit = maximize_damped(&nb1_prob, nb1_b0, max_iter, &cancel)?;
        let ll_c = nb1_fit.derivs.ll;

        let re_prob = XtNbregMl {
            random: true,
            x: &x_std,
            y: &y,
            ln_factorial: &ln_factorial,
            w: &w,
            off: &off,
            panels: &panels,
            px,
            shares: shares(8),
        };
        let from = |b: &[f64], ln: f64| {
            let start = [&b[..px], &[ln; 2]].concat(); // ln_r, ln_s
            maximize_damped(&re_prob, start, max_iter, &cancel)
        };
        // Stata starts here, too.
        let mut fit = from(&nb1_fit.b, 0.0)?;
        // The likelihood is flat where the panels hardly differ. Steps that end there may have missed
        // the maximum.
        let flat = ll_c + 1e-6 * ll_c.abs();
        if max_iter >= 10 && (!fit.converged || fit.derivs.ll < flat) {
            let other = from(&pois_fit.b, 1.0)?;
            let better = fit.derivs.ll + 1e-6 * ll_c.abs();
            if other.converged && (!fit.converged || other.derivs.ll > better) {
                fit = other;
            }
        }
        let p_act = px + 2;
        aux_cols.push(aux_column_spec("/", "ln_r"));
        aux_cols.push(aux_column_spec("/", "ln_s"));
        let chi2_c = (2.0 * (fit.derivs.ll - ll_c)).max(0.0);
        let p_c = if chi2_c == 0.0 {
            1.0
        } else {
            0.5 * chi2_tail(1.0, chi2_c)
        };
        put(&mut scalars, "ll_c", ll_c);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", p_c);
        put(&mut scalars, "r", fit.b[px].exp());
        put(&mut scalars, "s", fit.b[px + 1].exp());

        let mut bnd = vec![false; p_act];
        bnd[px] = fit.b[px].abs() >= 14.0;
        bnd[px + 1] = fit.b[px + 1].abs() >= 14.0;
        let (v, rk, ncl) = compute_panel_ml_vce(
            session,
            &vce,
            &fit.derivs.neg_h,
            &fit.b,
            p_act,
            px,
            &bnd,
            &eff_layout,
            &data.sample,
            &active_rows,
            nonest,
            |bv| Some(re_prob.panel_lls(bv)),
        )?;
        (
            fit.b,
            v,
            rk,
            ncl,
            fit.derivs.ll,
            fit.iterations,
            fit.converged,
        )
    } else if is_nb && is_fe {
        // xtnbreg, fe (HHG Conditional FE NB, retains _cons)
        let fe_prob = XtNbregMl {
            random: false,
            x: &x_std,
            y: &y,
            ln_factorial: &ln_factorial,
            w: &w,
            off: &off,
            panels: &panels,
            px,
            shares: shares(8),
        };
        let fit = maximize_damped(&fe_prob, pois_fit.b.clone(), max_iter, &cancel)?;
        let bnd = vec![false; px];
        let (v, rk, ncl) = compute_panel_ml_vce(
            session,
            &vce,
            &fit.derivs.neg_h,
            &fit.b,
            px,
            px,
            &bnd,
            &eff_layout,
            &data.sample,
            &active_rows,
            nonest,
            |bv| Some(fe_prob.panel_lls(bv)),
        )?;
        (
            fit.b,
            v,
            rk,
            ncl,
            fit.derivs.ll,
            fit.iterations,
            fit.converged,
        )
    } else if !is_nb && !is_fe && !normal_re {
        // xtpoisson, re (Gamma RE)
        let ll_c = pois_fit.derivs.ll;
        let re_prob = XtPoissonGammaReMl {
            x: &x_std,
            y: &y,
            ln_factorial: &ln_factorial,
            w: &w,
            off: &off,
            panels: &panels,
            px,
            shares: shares(4),
        };
        let mut best_b0 = pois_fit.b.clone();
        best_b0.push(-1.0);
        let mut best_l = re_prob.loglik(&best_b0);
        for la in [-10.0, -4.0, -2.0, -0.5, 0.5] {
            let mut c = pois_fit.b.clone();
            c.push(la);
            let l = re_prob.loglik(&c);
            if l.is_finite() && l > best_l {
                best_l = l;
                best_b0 = c;
            }
        }
        let mut fit = maximize_damped(&re_prob, best_b0, max_iter, &cancel)?;
        if !fit.converged && max_iter >= 10 && fit.b[px] <= -13.0 {
            let g_beta_inf = fit.derivs.grad[..px]
                .iter()
                .map(|g| g.abs())
                .fold(0.0_f64, f64::max);
            if g_beta_inf < 1e-4
                && fit.derivs.grad[px] <= 1e-4
                && (fit.derivs.ll - ll_c).abs() <= 1e-3
            {
                fit.converged = true;
            }
        }
        let p_act = px + 1;
        aux_cols.push(aux_column_spec("/", "lnalpha"));
        let chi2_c = (2.0 * (fit.derivs.ll - ll_c)).max(0.0);
        let p_c = if chi2_c == 0.0 {
            1.0
        } else {
            0.5 * chi2_tail(1.0, chi2_c)
        };
        put(&mut scalars, "ll_c", ll_c);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", p_c);
        put(&mut scalars, "alpha", fit.b[px].exp());
        let mut bnd = vec![false; p_act];
        bnd[px] = fit.b[px] <= -12.0;
        let (v, rk, ncl) = compute_panel_ml_vce(
            session,
            &vce,
            &fit.derivs.neg_h,
            &fit.b,
            p_act,
            px,
            &bnd,
            &eff_layout,
            &data.sample,
            &active_rows,
            nonest,
            |bv| Some(re_prob.panel_lls(bv)),
        )?;
        (
            fit.b,
            v,
            rk,
            ncl,
            fit.derivs.ll,
            fit.iterations,
            fit.converged,
        )
    } else if !is_nb && !is_fe && normal_re {
        // xtpoisson, re normal (12-pt adaptive GH, fitted on standardized X for scale invariance)
        let ll_c = pois_fit.derivs.ll;
        let (gh_z, gh_lnw) = gauss_hermite_normal_log(n_quad);
        let re_prob = XtPoissonNormalReMl {
            shares: shares(4),
            x: &x_std,
            y: &y,
            w: &w,
            off: &off,
            panels: &panels,
            px,
            gh_z,
            gh_lnw,
            intmethod,
        };
        let mut best_b0 = pois_fit.b.clone();
        best_b0.push(-1.0);
        let mut best_l = re_prob.loglik(&best_b0);
        for ls in [-16.0, -10.0, -4.0, -2.0, -0.5, 0.5] {
            let mut c = pois_fit.b.clone();
            c.push(ls);
            let l = re_prob.loglik(&c);
            if l.is_finite() && l > best_l {
                best_l = l;
                best_b0 = c;
            }
        }
        let mut fit = maximize_bfgs_then_newton(
            &re_prob,
            |bv| re_prob.total_ll_and_grad(bv),
            best_b0,
            max_iter,
            &cancel,
        )?;
        if max_iter >= 10 && fit.derivs.ll < ll_c - 1e-6 {
            let mut bnd_b0 = pois_fit.b.clone();
            bnd_b0.push(-20.0);
            if let Ok(bnd_fit) = maximize_damped(&re_prob, bnd_b0, max_iter, &cancel)
                && bnd_fit.derivs.ll > fit.derivs.ll
            {
                fit = bnd_fit;
            }
        }
        if !fit.converged && max_iter >= 10 && fit.b[px] <= -13.0 {
            let g_beta_inf = fit.derivs.grad[..px]
                .iter()
                .map(|g| g.abs())
                .fold(0.0_f64, f64::max);
            if g_beta_inf < 1e-4
                && fit.derivs.grad[px] <= 1e-4
                && (fit.derivs.ll - ll_c).abs() <= 1e-3
            {
                fit.converged = true;
            }
        }
        let p_act = px + 1;
        aux_cols.push(aux_column_spec("/", "lnsig2u"));
        let chi2_c = (2.0 * (fit.derivs.ll - ll_c)).max(0.0);
        let p_c = if chi2_c == 0.0 {
            1.0
        } else {
            0.5 * chi2_tail(1.0, chi2_c)
        };
        put(&mut scalars, "ll_c", ll_c);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "p_c", p_c);
        put(&mut scalars, "sigma_u", (0.5 * fit.b[px]).exp());
        put(&mut scalars, "n_quad", n_quad as f64);
        let mut bnd = vec![false; p_act];
        bnd[px] = fit.b[px] <= -12.0;
        let (v, rk, ncl) = compute_panel_ml_vce(
            session,
            &vce,
            &fit.derivs.neg_h,
            &fit.b,
            p_act,
            px,
            &bnd,
            &eff_layout,
            &data.sample,
            &active_rows,
            nonest,
            |bv| re_prob.panel_lls(bv),
        )?;
        (
            fit.b,
            v,
            rk,
            ncl,
            fit.derivs.ll,
            fit.iterations,
            fit.converged,
        )
    } else {
        // xtpoisson, fe (Conditional FE Poisson + Wooldridge cluster sandwich for robust)
        let fe_prob = XtPoissonFeMl {
            x: &std_rows,
            columns: PanelColumns::of(&std_rows, px, panels.iter().map(|pg| &pg.rows[..])),
            y: &y,
            ln_factorial: &ln_factorial,
            w: &w,
            off: &off,
            panels: &panels,
            px,
        };
        let fit = maximize_damped(&fe_prob, vec![0.0; px], max_iter, &cancel)?;
        let no_bnd = vec![false; px];
        let (v, rk, ncl) = match &vce {
            VceSpec::Oim | VceSpec::Unadjusted => {
                let (inv, rk) = invert_oim_psd(&fit.derivs.neg_h, px, &no_bnd, px);
                (inv, rk, None)
            }
            VceSpec::Robust => {
                let scores = fe_prob.panel_scores(&fit.b);
                let (bread, rk) = invert_oim_psd(&fit.derivs.neg_h, px, &no_bnd, px);
                let ones_g = vec![1.0; n_g];
                // Stata `xtpoisson, fe vce(robust)` uses Wooldridge (1999) sandwich without `G/(G-1)`
                let mut v = sandwich(&bread, px, &scores, &ones_g, None, None, n_g as f64);
                if n_g > 1 {
                    let unscale = ((n_g - 1) as f64) / (n_g as f64);
                    for x in &mut v {
                        *x *= unscale;
                    }
                }
                (v, rk.min(n_g.saturating_sub(1)), Some(n_g))
            }
            _ => {
                return Err(SessionError::runtime(
                    198,
                    format!("vce({}) not allowed", vce.stata_name()),
                ));
            }
        };
        (
            fit.b,
            v,
            rk,
            ncl,
            fit.derivs.ll,
            fit.iterations,
            fit.converged,
        )
    };

    let mut b_act = x_scale.beta_to_orig(&b_act_std[..px]);
    b_act.extend_from_slice(&b_act_std[px..]);
    let v_act = x_scale.unscale_vce(&v_act_std, px + aux_cols.len());

    let kx = data.expanded.spec.n_cols();
    let k_aux = aux_cols.len();
    let k_total = kx + k_aux;
    let mut act_cols = kept.clone();
    for j in 0..k_aux {
        act_cols.push(kx + j);
    }
    let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
    let mut design = data.expanded.spec;
    design.columns.extend(aux_cols);
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();
    let non_cons: Vec<usize> = kept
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
        &non_cons,
        non_cons.len(),
        n_clust_out.map(|g| (&[][..], g)),
    );

    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_g", n_g as f64);
    put(&mut scalars, "g_min", g_min);
    put(&mut scalars, "g_avg", g_avg);
    put(&mut scalars, "g_max", g_max);
    put(&mut scalars, "ll", ll);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_aux", k_aux as f64);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "ic", iters as f64);
    put(&mut scalars, "converged", if converged { 1.0 } else { 0.0 });
    put(
        &mut scalars,
        "rc",
        if converged || explicit_iterate {
            0.0
        } else {
            430.0
        },
    );

    let title = match (is_nb, is_fe) {
        (true, false) => "Random-effects negative binomial regression",
        (true, true) => "Conditional FE negative binomial regression",
        (false, false) => "Random-effects Poisson regression",
        (false, true) => "Conditional fixed-effects Poisson regression",
    };
    let predict_prog = match (is_nb, is_fe) {
        (true, false) => "xtnbreg_re_p",
        (true, true) => "xtnbreg_fe_p",
        (false, false) => "xtpoisson_re_p",
        (false, true) => "xtpoisson_fe_p",
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", cmd_name),
            ("cmdline", &format!("{cmd_name} {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", predict_prog),
            ("title", title),
            ("model", if is_fe { "fe" } else { "re" }),
            ("ivar", &panel_var),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            ("opt", "moptimize"),
            ("properties", "b V"),
        ],
    );
    if !is_nb && !is_fe {
        macros.insert(
            "distrib".to_string(),
            if normal_re { "Gaussian" } else { "Gamma" }.to_string(),
        );
        if normal_re {
            macros.insert("intmethod".to_string(), intmethod.stata_name().to_string());
        }
    }
    if let Some(ref ov) = offset_var {
        macros.insert("offset".to_string(), ov.clone());
    } else if let Some(ref ev) = exposure_var {
        macros.insert("offset".to_string(), format!("ln({ev})"));
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), panel_var.clone());
            put(&mut scalars, "N_clust", n_g as f64);
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some(g) = n_clust_out {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        _ => {}
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let res = EstimationResult {
        cmd: cmd_name.to_string(),
        depvar: data.depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: esample_mask,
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
    if !converged && !explicit_iterate {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compute_panel_ml_vce(
    session: &StataSession,
    vce: &VceSpec,
    neg_h: &[f64],
    b: &[f64],
    p_act: usize,
    re_start: usize,
    boundary_mask: &[bool],
    layout: &PanelLayout,
    sample: &SampleIndexMap,
    active_rows: &[usize],
    nonest: bool,
    panel_lls_fn: impl Fn(&[f64]) -> Option<Vec<f64>>,
) -> Result<(Vec<f64>, usize, Option<usize>), SessionError> {
    let g0 = layout.n_g;
    let count_with_bnd = |inv: &[f64], rk: usize| -> usize {
        let re_dropped = (re_start..p_act)
            .filter(|&k| inv[k * p_act + k] == 0.0)
            .count();
        (rk + re_dropped).min(p_act)
    };
    match vce {
        VceSpec::Oim | VceSpec::Unadjusted => {
            let (inv, rk) = invert_oim_psd(neg_h, p_act, boundary_mask, re_start);
            let rk_posted = count_with_bnd(&inv, rk);
            Ok((inv, rk_posted, None))
        }
        VceSpec::Robust | VceSpec::Cluster(_) => {
            let mut scores = vec![0.0; g0 * p_act];
            for j in 0..p_act {
                let h = 1e-5 * b[j].abs().max(1.0);
                let mut bp = b.to_vec();
                bp[j] += h;
                let mut bm = b.to_vec();
                bm[j] -= h;
                if let (Some(lp), Some(lm)) = (panel_lls_fn(&bp), panel_lls_fn(&bm)) {
                    for g in 0..g0 {
                        scores[g * p_act + j] = (lp[g] - lm[g]) / (2.0 * h);
                    }
                }
            }
            let (bread, rk) = invert_oim_psd(neg_h, p_act, boundary_mask, re_start);
            let rk_posted = count_with_bnd(&bread, rk);
            let ones_g = vec![1.0; g0];
            if let VceSpec::Cluster(cv) = vce {
                let (obs_cids, n_cl) = cluster_groups(session, cv, sample, active_rows)?;
                let pcids = validate_panel_cluster_nesting(layout, &obs_cids, cv, nonest)?;
                let v = sandwich(
                    &bread,
                    p_act,
                    &scores,
                    &ones_g,
                    None,
                    Some((&pcids, n_cl)),
                    g0 as f64,
                );
                Ok((v, rk_posted, Some(n_cl)))
            } else {
                let v = sandwich(&bread, p_act, &scores, &ones_g, None, None, g0 as f64);
                Ok((v, rk_posted, Some(g0)))
            }
        }
        _ => Err(SessionError::runtime(
            198,
            format!("vce({}) not allowed", vce.stata_name()),
        )),
    }
}

// =============================================================================================
// 5. `xtabond` — Arellano-Bond (1991) Dynamic Panel-Data GMM Estimator
// =============================================================================================

#[derive(Debug, Clone)]
struct AbSpecialSpec {
    vars: Vec<String>,
    /// Number of additional lags of this regressor included in X (0 = contemporaneous only).
    n_lags: usize,
    /// Optional cap on GMM instrument lags (`None` = all available).
    max_gmm_lags: Option<usize>,
    /// True for `endogenous(...)` (instruments start at `t - 2`); false for `pre(...)` (start at `t - 1`).
    is_endogenous: bool,
}

fn parse_ab_special_opt(
    session: &StataSession,
    raw: &str,
    is_endogenous: bool,
) -> Result<AbSpecialSpec, SessionError> {
    let (vpart, opart) = split_options(raw);
    if vpart.contains('.') {
        return Err(SessionError::runtime(
            101,
            "time-series operators not allowed",
        ));
    }
    let expanded = expand_plain_wildcards(session.dataset(), vpart.trim())?;
    let vars = resolve_varlist(session.dataset(), &expanded, false)?;
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let mut n_lags = 0usize;
    let mut max_gmm_lags: Option<usize> = None;
    for OptionToken { name, arg, .. } in split_option_tokens(opart) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "lagstruct", 3) {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("lagstruct() requires arguments"))?;
            let parts: Vec<&str> = a.split(',').map(str::trim).collect();
            if let Some(p0) = parts.first()
                && !p0.is_empty()
                && *p0 != "."
            {
                n_lags = p0
                    .parse::<usize>()
                    .map_err(|_| SessionError::runtime(198, format!("invalid lagstruct({a})")))?;
            }
            if let Some(p1) = parts.get(1)
                && !p1.is_empty()
                && *p1 != "."
            {
                let m = p1
                    .parse::<usize>()
                    .map_err(|_| SessionError::runtime(198, format!("invalid lagstruct({a})")))?;
                max_gmm_lags = Some(m);
            }
        } else if abbrev(&lower, "endogenous", 3) && arg.is_none() {
            // `pre(vars, endog)` is synonymous with `endogenous(vars)` in Stata
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    Ok(AbSpecialSpec {
        vars,
        n_lags,
        max_gmm_lags,
        is_endogenous,
    })
}

/// Symmetric generalized inverse `A^+` (Moore-Penrose via eigendecomposition) for rank-deficient
/// GMM weight matrices `W = (Z' H Z)^+`, returning `(pinv, rank)`.
fn sym_pinv_eigen(a: &[f64], dim: usize) -> (Vec<f64>, usize) {
    if dim == 0 {
        return (Vec::new(), 0);
    }
    let (evals, evecs) = crate::estimation::ml_common::sym_eigen(a, dim);
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    let tol = 1e-12 * max_ev.max(1.0);
    let mut out = vec![0.0; dim * dim];
    let mut rank = 0usize;
    for k in 0..dim {
        if evals[k] > tol {
            rank += 1;
            let inv = 1.0 / evals[k];
            for r in 0..dim {
                let vr = evecs[r * dim + k] * inv;
                for c in r..dim {
                    out[r * dim + c] += vr * evecs[c * dim + k];
                }
            }
        }
    }
    for r in 0..dim {
        for c in 0..r {
            out[r * dim + c] = out[c * dim + r];
        }
    }
    (out, rank)
}

/// Split a varlist on whitespace while keeping parenthesized groups (e.g. `L(0 2).x1`,
/// `L(0/1).(x1 x2)`) intact.
fn split_paren_aware_tokens(raw: &str) -> Result<Vec<String>, SessionError> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in raw.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                if depth == 0 {
                    return Err(SessionError::runtime(198, "unmatched ')'"));
                }
                depth -= 1;
                cur.push(ch);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if depth != 0 {
        return Err(SessionError::runtime(198, "unmatched '('"));
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// Parse an `xtabond` exogenous or `inst()` varlist supporting Stata lag shorthands
/// (`L.x`, `L2.x`, `L(0/1).x`, `L(0 2).x`, `L(0/1)x`, `L(0/1).(x1 x2)`) and wildcards.
fn parse_ab_lag_varlist(
    session: &StataSession,
    raw: &str,
) -> Result<Vec<(String, String, usize)>, SessionError> {
    let mut specs = Vec::new();
    for tok_raw in split_paren_aware_tokens(raw)? {
        // Normalize dotless `L(0/1)x` -> `L(0/1).x`
        let tok_norm = {
            let b = tok_raw.as_bytes();
            if b.len() >= 4
                && matches!(b[0], b'L' | b'l')
                && b[1] == b'('
                && let Some(close_rel) = tok_raw[2..].find(')')
            {
                let close = 2 + close_rel;
                let after = close + 1;
                if after < b.len() && b[after] != b'.' {
                    format!("{}.{}", &tok_raw[..=close], &tok_raw[after..])
                } else {
                    tok_raw.clone()
                }
            } else {
                tok_raw.clone()
            }
        };
        if let Some((prefix, var_part)) = tok_norm.split_once('.') {
            let p_low = prefix.to_ascii_lowercase();
            if let Some(rest_l) = p_low.strip_prefix('l') {
                let lags: Vec<usize> = if rest_l.is_empty() {
                    vec![1]
                } else if let Some(inner) =
                    rest_l.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
                {
                    let mut parsed_lags = Vec::new();
                    for item in inner.split_whitespace() {
                        if let Some((a_s, b_s)) = item.split_once('/') {
                            let a: usize = a_s.trim().parse().map_err(|_| {
                                SessionError::runtime(
                                    198,
                                    format!("invalid time-series operator: {tok_raw}"),
                                )
                            })?;
                            let b: usize = b_s.trim().parse().map_err(|_| {
                                SessionError::runtime(
                                    198,
                                    format!("invalid time-series operator: {tok_raw}"),
                                )
                            })?;
                            if a <= b {
                                parsed_lags.extend(a..=b);
                            } else {
                                parsed_lags.extend((b..=a).rev());
                            }
                        } else {
                            let k: usize = item.parse().map_err(|_| {
                                SessionError::runtime(
                                    198,
                                    format!("invalid time-series operator: {tok_raw}"),
                                )
                            })?;
                            parsed_lags.push(k);
                        }
                    }
                    if parsed_lags.is_empty() {
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid time-series operator: {tok_raw}"),
                        ));
                    }
                    parsed_lags
                } else {
                    vec![rest_l.parse::<usize>().map_err(|_| {
                        SessionError::runtime(
                            198,
                            format!("invalid time-series operator: {tok_raw}"),
                        )
                    })?]
                };
                let vp_inner = var_part
                    .strip_prefix('(')
                    .and_then(|s| s.strip_suffix(')'))
                    .unwrap_or(var_part)
                    .trim();
                let exp = expand_plain_wildcards(session.dataset(), vp_inner)?;
                let vars = resolve_varlist(session.dataset(), &exp, false)?;
                for resolved in vars {
                    for &lag in &lags {
                        let term = if lag == 0 {
                            resolved.clone()
                        } else if lag == 1 {
                            format!("L.{resolved}")
                        } else {
                            format!("L{lag}.{resolved}")
                        };
                        specs.push((term, resolved.clone(), lag));
                    }
                }
                continue;
            }
            return Err(SessionError::runtime(
                198,
                format!("invalid time-series operator: {tok_raw}"),
            ));
        }
        let exp = expand_plain_wildcards(session.dataset(), &tok_norm)?;
        for v in resolve_varlist(session.dataset(), &exp, false)? {
            specs.push((v.clone(), v, 0));
        }
    }
    Ok(specs)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct XtabondEstKey {
    cmdline: String,
    n_bits: u64,
    artests: usize,
    b_hash: u64,
}

#[derive(Debug, Clone)]
struct XtabondAbondCacheEntry {
    est_key: XtabondEstKey,
    dataset_sig: (u64, u64, u64),
    max_estat_ar: usize,
    all_arm_stats: Vec<(usize, Option<f64>)>,
}

std::thread_local! {
    static XTABOND_ABOND_CACHE: std::cell::RefCell<Option<XtabondAbondCacheEntry>> =
        const { std::cell::RefCell::new(None) };
}

#[inline]
fn xtabond_splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn xtabond_fnv_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Order-independent fingerprint of the user dataset (ignoring temporary dotted TS columns) plus
/// the stored-estimate registry, so `sort`/`gsort` keeps the cache valid while any data edit,
/// dropped variable, or `estimates store`/`restore` invalidates recomputation past `e(artests)`.
fn xtabond_cache_signature(session: &StataSession) -> (u64, u64, u64) {
    let ds = session.dataset();
    let n_obs = ds.n_obs();
    let mut schema_h = 0xcbf2_9ce4_8422_2325u64;
    schema_h = xtabond_fnv_update(schema_h, &(n_obs as u64).to_le_bytes());
    let stored_names = session.stored_estimate_names();
    schema_h = xtabond_fnv_update(schema_h, &(stored_names.len() as u64).to_le_bytes());
    for name in stored_names {
        schema_h = xtabond_fnv_update(schema_h, name.as_bytes());
        schema_h = xtabond_fnv_update(schema_h, &[0xff]);
    }
    let user_vars: Vec<&crate::dataset::StataVariable> = ds
        .variables()
        .iter()
        .filter(|v| !v.name.contains('.'))
        .collect();
    schema_h = xtabond_fnv_update(schema_h, &(user_vars.len() as u64).to_le_bytes());
    for v in &user_vars {
        schema_h = xtabond_fnv_update(schema_h, v.name.as_bytes());
        schema_h = xtabond_fnv_update(schema_h, &[0xfe]);
        let st_tag: u8 = match v.data() {
            crate::dataset::ColumnData::Byte(_) => 1,
            crate::dataset::ColumnData::Int(_) => 2,
            crate::dataset::ColumnData::Long(_) => 3,
            crate::dataset::ColumnData::Float(_) => 4,
            crate::dataset::ColumnData::Double(_) => 5,
            crate::dataset::ColumnData::Str(_) => 6,
            crate::dataset::ColumnData::StrL(_) => 7,
        };
        schema_h = xtabond_fnv_update(schema_h, &[st_tag]);
    }
    let mut sum_h = 0u64;
    let mut xor_h = 0u64;
    for r in 0..n_obs {
        let mut rh = 0xcbf2_9ce4_8422_2325u64;
        for v in &user_vars {
            match v.data() {
                crate::dataset::ColumnData::Str(col) => {
                    rh = xtabond_fnv_update(rh, &[1]);
                    if let Some(bytes) = col.get_bytes(r) {
                        rh = xtabond_fnv_update(rh, &(bytes.len() as u64).to_le_bytes());
                        rh = xtabond_fnv_update(rh, bytes);
                    }
                }
                crate::dataset::ColumnData::StrL(col) => {
                    rh = xtabond_fnv_update(rh, &[2]);
                    if let Some(s) = col.get(r) {
                        let bytes = s.as_bytes();
                        rh = xtabond_fnv_update(rh, &(bytes.len() as u64).to_le_bytes());
                        rh = xtabond_fnv_update(rh, bytes);
                    }
                }
                other => match other.get_num(r) {
                    Some(StataNum::Finite(x)) => {
                        let canon = if x == 0.0 { 0.0f64 } else { x };
                        rh = xtabond_fnv_update(rh, &[3]);
                        rh = xtabond_fnv_update(rh, &canon.to_bits().to_le_bytes());
                    }
                    Some(StataNum::Missing(m)) => {
                        rh = xtabond_fnv_update(rh, &[4, m as u8]);
                    }
                    None => {
                        rh = xtabond_fnv_update(rh, &[5]);
                    }
                },
            }
        }
        let m1 = xtabond_splitmix64(rh);
        let m2 = xtabond_splitmix64(rh.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        sum_h = sum_h.wrapping_add(m1);
        xor_h ^= m2;
    }
    (schema_h, sum_h, xor_h)
}

fn xtabond_b_hash(b: &[f64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = xtabond_fnv_update(h, &(b.len() as u64).to_le_bytes());
    for &v in b {
        let canon = if v == 0.0 { 0.0f64 } else { v };
        h = xtabond_fnv_update(h, &canon.to_bits().to_le_bytes());
    }
    h
}

fn xtabond_est_key_from_session(session: &StataSession) -> Option<XtabondEstKey> {
    let er = session.e_returns();
    let cmdline = er.get_macro("cmdline")?.to_string();
    let n_bits = match er.get_scalar("N") {
        Some(StataScalar::Float(v)) if v.is_finite() => v.to_bits(),
        _ => return None,
    };
    let artests = match er.get_scalar("artests") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v >= 0.0 => *v as usize,
        _ => return None,
    };
    let b_mat = er.get_matrix("b")?;
    let b_vals: Vec<f64> = b_mat
        .values
        .iter()
        .map(|c| match c {
            MatrixCell::Finite(v) => *v,
            MatrixCell::Missing(_) => f64::NAN,
        })
        .collect();
    Some(XtabondEstKey {
        cmdline,
        n_bits,
        artests,
        b_hash: xtabond_b_hash(&b_vals),
    })
}

pub(crate) type AbondArmStats = Vec<(usize, Option<f64>)>;

/// Look up precomputed Arellano–Bond (1991) `m_1 .. m_{req_ar}` z-statistics for `estat abond`
/// when the active `xtabond` fit and dataset signature are still current (including after `sort`).
/// Returns `Err(r(498))` if `req_ar` exceeds the panel's maximum computable level-period count,
/// or `Ok(None)` if the dataset was mutated / variables dropped / `estimates store` or `restore`
/// invalidated the live cache so `estat abond` falls back cleanly to `e(arm1)..e(arm_k)`.
pub(crate) fn lookup_xtabond_abond_cache(
    session: &StataSession,
    req_ar: usize,
) -> Result<Option<AbondArmStats>, SessionError> {
    let Some(est_key) = xtabond_est_key_from_session(session) else {
        return Ok(None);
    };
    let cur_sig = xtabond_cache_signature(session);
    XTABOND_ABOND_CACHE.with(|cell| {
        let borrow = cell.borrow();
        let Some(entry) = borrow.as_ref() else {
            return Ok(None);
        };
        if entry.est_key != est_key || entry.dataset_sig != cur_sig {
            return Ok(None);
        }
        if req_ar > entry.max_estat_ar {
            return Err(SessionError::runtime(
                498,
                format!("artests({req_ar}) is too large for the panel time span"),
            ));
        }
        Ok(Some(entry.all_arm_stats[..req_ar].to_vec()))
    })
}

/// Execute `xtabond depvar [indepvars] [if] [in], [lags(#) maxldep(#) maxlags(#) pre() endogenous() inst() twostep vce(gmm|robust) artests(#) noconstant]`.
pub fn exec_xtabond(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| solve_xtabond(session, rest))
}

struct AbPanelObs {
    slot: i64,
    dy: f64,
    dx: Vec<f64>, // len k_slopes
    iv_diff: Vec<f64>,
}

struct AbLvlObs {
    y_lvl: f64,
    x_lvl: Vec<f64>, // len k_slopes
}

struct AbPanel {
    obs: Vec<AbPanelObs>,
    lvl_obs: Vec<AbLvlObs>,
    slot_to_row: BTreeMap<i64, usize>,
}

/// The rows of the instruments `Z_i` of a panel, without their zeros: most instruments belong to
/// the equation of one period.
#[derive(Default)]
struct AbInstruments {
    /// Where the entries of each row end.
    ends: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl AbInstruments {
    /// Adds a value to the row that [`Self::end_row`] ends.
    fn push(&mut self, col: usize, val: f64) {
        if val != 0.0 {
            self.cols.push(col);
            self.vals.push(val);
        }
    }

    fn end_row(&mut self) {
        self.ends.push(self.cols.len());
    }

    /// The columns and values of row `r`.
    fn row(&self, r: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let start = r.checked_sub(1).map_or(0, |r| self.ends[r]);
        let entries = start..self.ends[r];
        let cols = self.cols[entries.clone()].iter().copied();
        cols.zip(self.vals[entries].iter().copied())
    }

    /// `out += f z_r`.
    fn add_row(&self, r: usize, f: f64, out: &mut [f64]) {
        if f.is_finite() {
            for (c, v) in self.row(r) {
                out[c] += v * f;
            }
        } else {
            // Zeros count, too: they give NaN.
            let mut row = vec![0.0; out.len()];
            for (c, v) in self.row(r) {
                row[c] = v;
            }
            for (cell, v) in out.iter_mut().zip(row) {
                *cell += v * f;
            }
        }
    }

    /// Adds the cells above and on the diagonal of `Z_i' H_i Z_i` to the `m x m` matrix `zhz`. The
    /// first rows belong to the differenced equations of the periods `slots`, where `H_i` is 2 on
    /// the diagonal and -1 between periods next to each other. For the other rows it is the
    /// identity matrix.
    fn add_zhz(&self, slots: &[i64], m: usize, zhz: &mut [f64]) {
        let mut hz = vec![0.0; m];
        let mut is_used = vec![false; m];
        let mut used: Vec<usize> = Vec::new();
        for r in 0..self.ends.len() {
            let mut add = |row: usize, h: f64| {
                for (c, v) in self.row(row) {
                    hz[c] += h * v;
                    if !std::mem::replace(&mut is_used[c], true) {
                        used.push(c);
                    }
                }
            };
            match slots.get(r) {
                Some(slot) => {
                    for (other, s) in slots.iter().enumerate() {
                        if other == r {
                            add(r, 2.0);
                        } else if (s - slot).abs() == 1 {
                            add(other, -1.0);
                        }
                    }
                }
                None => add(r, 1.0),
            }
            for (a, za) in self.row(r) {
                let zhz = &mut zhz[a * m..(a + 1) * m];
                for &b in used.iter().filter(|b| **b >= a) {
                    zhz[b] += za * hz[b];
                }
            }
            for c in used.drain(..) {
                hz[c] = 0.0;
                is_used[c] = false;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_abond_z(
    order: usize,
    ab_panels: &[AbPanel],
    z_panels: &[AbInstruments],
    x_panels: &[Vec<f64>],
    t_diff_panels: &[usize],
    e_list: &[Vec<f64>],
    q_inv: &[f64],
    a_ztx: &[f64],
    v_full: &[f64],
    m_total: usize,
    k_total: usize,
) -> Option<f64> {
    let mut w = 0.0;
    let mut d0 = 0.0;
    let mut has_pair = false;
    let mut e_lag_x = vec![0.0; k_total];
    let mut z_ee = vec![0.0; m_total];

    for (idx, p) in ab_panels.iter().enumerate() {
        let td = t_diff_panels[idx];
        if td == 0 {
            continue;
        }
        let ei = &e_list[idx];
        let xi = &x_panels[idx];
        let zi = &z_panels[idx];
        let mut wi = 0.0;
        let mut panel_has_pair = false;
        let mut e_lag = vec![0.0; td];
        for (r, obs_r) in p.obs.iter().enumerate() {
            let target_slot = obs_r.slot - (order as i64);
            if let Some(prev_r) = p.obs.iter().position(|o| o.slot == target_slot) {
                let el = ei[prev_r];
                e_lag[r] = el;
                wi += el * ei[r];
                panel_has_pair = true;
            }
        }
        if !panel_has_pair {
            continue;
        }
        has_pair = true;
        w += wi;
        d0 += wi * wi;
        for (r, &el) in e_lag.iter().enumerate() {
            if el == 0.0 {
                continue;
            }
            for j in 0..k_total {
                e_lag_x[j] += el * xi[r * k_total + j];
            }
        }
        for (r, e) in ei.iter().enumerate() {
            let er_wi = e * wi;
            if er_wi == 0.0 {
                continue;
            }
            zi.add_row(r, er_wi, &mut z_ee);
        }
    }
    if !has_pair {
        return None;
    }
    // `M * z_ee = Q_inv * (A * Z' X)' * z_ee`
    let mut atz = vec![0.0; k_total];
    for a in 0..m_total {
        let za = z_ee[a];
        if za == 0.0 {
            continue;
        }
        for j in 0..k_total {
            atz[j] += a_ztx[a * k_total + j] * za;
        }
    }
    let m_z_ee = mat_vec(q_inv, &atz, k_total);
    let d1: f64 = e_lag_x.iter().zip(&m_z_ee).map(|(a, b)| a * b).sum();
    let v_elx = mat_vec(v_full, &e_lag_x, k_total);
    let d2: f64 = e_lag_x.iter().zip(&v_elx).map(|(a, b)| a * b).sum();
    let var = d0 - 2.0 * d1 + d2;
    if var.is_finite() && var > 0.0 {
        let z = w / var.sqrt();
        z.is_finite().then_some(z)
    } else {
        None
    }
}

#[allow(clippy::too_many_lines)]
fn solve_xtabond(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut p_lags = 1usize;
    let mut maxldep: Option<usize> = None;
    let mut maxlags: Option<usize> = None;
    let mut artests: usize = 2;
    let mut twostep = false;
    let mut noconstant = false;
    let mut specials: Vec<AbSpecialSpec> = Vec::new();
    let mut extra_inst_specs: Vec<(String, String, usize)> = Vec::new();
    let mut vce_builder = VceOptionBuilder::<String, String>::default();
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "lags", 3) {
            let k = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("lags() requires an integer"))?
                .trim()
                .parse::<usize>()
                .map_err(|_| SessionError::runtime(198, "invalid lags()"))?;
            if k == 0 {
                return Err(SessionError::runtime(198, "lags() must be >= 1"));
            }
            p_lags = k;
        } else if abbrev(&lower, "maxldep", 4) {
            let k = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("maxldep() requires an integer"))?
                .trim()
                .parse::<usize>()
                .map_err(|_| SessionError::runtime(198, "invalid maxldep()"))?;
            if k == 0 {
                return Err(SessionError::runtime(198, "maxldep() must be >= 1"));
            }
            maxldep = Some(k);
        } else if abbrev(&lower, "maxlags", 4) {
            let k = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("maxlags() requires an integer"))?
                .trim()
                .parse::<usize>()
                .map_err(|_| SessionError::runtime(198, "invalid maxlags()"))?;
            if k == 0 {
                return Err(SessionError::runtime(198, "maxlags() must be >= 1"));
            }
            maxlags = Some(k);
        } else if lower == "pre" {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("pre() requires a varlist"))?;
            let is_end = a.to_ascii_lowercase().contains("endog");
            specials.push(parse_ab_special_opt(session, a, is_end)?);
        } else if abbrev(&lower, "endogenous", 3) {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("endogenous() requires a varlist"))?;
            specials.push(parse_ab_special_opt(session, a, true)?);
        } else if abbrev(&lower, "inst", 4) {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("inst() requires a varlist"))?;
            extra_inst_specs.extend(parse_ab_lag_varlist(session, a)?);
        } else if abbrev(&lower, "twostep", 3) && arg.is_none() {
            twostep = true;
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            noconstant = true;
        } else if lower == "vce" {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            vce_builder.set_vce(a.to_string())?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if lower == "diffvars" {
            return Err(SessionError::not_implemented("xtabond diffvars()"));
        } else if abbrev(&lower, "artests", 3) {
            let raw_k = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("artests() requires an integer"))?
                .trim();
            let k: i64 = raw_k
                .parse()
                .map_err(|_| SessionError::runtime(198, "invalid artests()"))?;
            if k < 1 {
                return Err(SessionError::runtime(125, "artests() must be >= 1"));
            }
            artests = k as usize;
        } else if lower == "nocons" {
            noconstant = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
        } else if is_ignorable_ml_option(&lower) && !abbrev(&lower, "technique", 4) {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_xt(session, "xtabond", None, main_raw, level, display)? {
        return Ok(());
    }

    let panel_var = require_panel_var(session, None)?;
    let time_var = require_time_var(session, None)?;
    let raw_vce = vce_builder.finish(|| "robust".to_string(), |c| format!("cluster {c}"));
    let mut is_robust = false;
    if let Some(ref vs) = raw_vce {
        let low = vs.trim().to_ascii_lowercase();
        if low == "gmm" {
            is_robust = false;
        } else if abbrev(&low, "robust", 1) {
            is_robust = true;
        } else {
            return Err(SessionError::runtime(198, format!("vce({vs}) not allowed")));
        }
    }

    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    if weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, exog_raw) = match varlist.split_once(char::is_whitespace) {
        Some((d, r)) => (d.trim(), r.trim()),
        None => (varlist, ""),
    };
    let depvar = resolve_single_var(session, dep_raw);
    let exog_specs: Vec<(String, String, usize)> = if !exog_raw.is_empty() {
        parse_ab_lag_varlist(session, exog_raw)?
    } else {
        Vec::new()
    };

    // Apply `if` / `in` filter while keeping all panel rows needed to read lagged instruments
    let n_obs = session.dataset().n_obs();
    let if_mask = if if_expr.is_some() || in_range.is_some() {
        let s = build_estimation_sample(
            session,
            &SampleRoleSpec {
                if_expr,
                in_range,
                required_numeric_vars: vec![time_var.clone()],
                required_any_type_vars: vec![panel_var.clone()],
                weight: None,
            },
        )?;
        s.kept_mask()
    } else {
        vec![true; n_obs]
    };

    // Collect all panel rows from full dataset indexed by `(panel_key, time)` so lags are exact!
    let ds = session.dataset();
    let pcol = ds
        .variable(&panel_var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {panel_var} not found")))?;
    let tcol = ds
        .variable(&time_var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {time_var} not found")))?;
    let delta = ts_delta(ds).max(1e-12);

    // Map panel -> ordered list of `(time_int_step, orig_row)`
    let mut raw_panels: BTreeMap<FeKeyAtom, Vec<(f64, usize)>> = BTreeMap::new();
    let mut global_t_min = f64::INFINITY;
    for row in 0..n_obs {
        let Some(pcell) = pcol.data().get(row) else {
            continue;
        };
        let Some(pkey) = FeKeyAtom::from_stata_value(&pcell) else {
            continue;
        };
        let Some(StataNum::Finite(tv)) = tcol.data().get_num(row) else {
            continue;
        };
        if tv < global_t_min {
            global_t_min = tv;
        }
        raw_panels.entry(pkey).or_default().push((tv, row));
    }
    if raw_panels.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    // Read numeric values helper
    let read_num = |var: &str, row: usize| -> Result<Option<f64>, SessionError> {
        let c = ds
            .variable(var)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
        Ok(match c.data().get_num(row) {
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        })
    };

    // Verify all referenced variables exist
    let mut all_vars: Vec<String> = vec![depvar.clone()];
    all_vars.extend(exog_specs.iter().map(|(_, v, _)| v.clone()));
    for sp in &specials {
        all_vars.extend(sp.vars.iter().cloned());
    }
    all_vars.extend(extra_inst_specs.iter().map(|(_, v, _)| v.clone()));
    for v in &all_vars {
        if ds.variable(v).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {v} not found"),
            ));
        }
    }

    // Build regressor list in Stata `xtabond` order:
    // `[L.y, L2.y, ..., Lp.y, pre/endog vars (and their lags)..., exog..., (_cons)]`
    let mut reg_specs: Vec<(String, String, usize)> = Vec::new(); // (stripe_term, var, lag)
    for l in 1..=p_lags {
        let term = if l == 1 {
            format!("L.{depvar}")
        } else {
            format!("L{l}.{depvar}")
        };
        reg_specs.push((term, depvar.clone(), l));
    }
    for sp in &specials {
        for v in &sp.vars {
            for l in 0..=sp.n_lags {
                let term = if l == 0 {
                    v.clone()
                } else if l == 1 {
                    format!("L.{v}")
                } else {
                    format!("L{l}.{v}")
                };
                reg_specs.push((term, v.clone(), l));
            }
        }
    }
    let exog_start_idx = reg_specs.len();
    for spec in &exog_specs {
        reg_specs.push(spec.clone());
    }
    let mut k_slopes = reg_specs.len();
    let mut k_total = if noconstant { k_slopes } else { k_slopes + 1 };

    // Build integer time-slot map per panel: `slot = round((t - global_t_min) / delta)`
    let mut ab_panels: Vec<AbPanel> = Vec::new();
    let mut used_slots: BTreeSet<i64> = BTreeSet::new();
    let mut esample_mask = vec![false; n_obs];
    let mut est_t_min = f64::INFINITY;
    let mut est_t_max = f64::NEG_INFINITY;

    for (_pkey, mut entries) in raw_panels {
        entries.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in entries.windows(2) {
            if w[0].0.to_bits() == w[1].0.to_bits() {
                return Err(SessionError::runtime(
                    451,
                    "repeated time values within panel",
                ));
            }
        }
        let mut slot_to_row: BTreeMap<i64, usize> = BTreeMap::new();
        for &(tv, row) in &entries {
            let s = ((tv - global_t_min) / delta).round() as i64;
            slot_to_row.insert(s, row);
        }
        let mut obs = Vec::new();
        let mut lvl_obs = Vec::new();
        for &(tv, row) in &entries {
            if !if_mask[row] {
                continue;
            }
            let slot = ((tv - global_t_min) / delta).round() as i64;
            let Some(y_c) = read_num(&depvar, row)? else {
                continue;
            };
            // Check level equation availability (`t >= p_lags + 1`)
            let mut x_lvl = Vec::with_capacity(k_slopes);
            let mut lvl_ok = true;
            for (_, v, lag) in &reg_specs {
                let s_c = slot - (*lag as i64);
                let Some(&r_c) = slot_to_row.get(&s_c) else {
                    lvl_ok = false;
                    break;
                };
                let Some(vc) = read_num(v, r_c)? else {
                    lvl_ok = false;
                    break;
                };
                x_lvl.push(vc);
            }
            if lvl_ok && !noconstant {
                // Verify extra_inst_specs nonmissing on level row if any
                let mut ex_ok = true;
                for (_, v, lag) in &extra_inst_specs {
                    let s_i = slot - (*lag as i64);
                    let Some(&r_i) = slot_to_row.get(&s_i) else {
                        ex_ok = false;
                        break;
                    };
                    if read_num(v, r_i)?.is_none() {
                        ex_ok = false;
                        break;
                    }
                }
                if ex_ok {
                    lvl_obs.push(AbLvlObs {
                        y_lvl: y_c,
                        x_lvl: x_lvl.clone(),
                    });
                    esample_mask[row] = true;
                }
            }

            // Check first-differenced equation availability (`t >= p_lags + 2`)
            if !lvl_ok {
                continue;
            }
            let Some(&prev_row) = slot_to_row.get(&(slot - 1)) else {
                continue;
            };
            let Some(y_p) = read_num(&depvar, prev_row)? else {
                continue;
            };
            let mut dx = Vec::with_capacity(k_slopes);
            let mut ok = true;
            for (idx_reg, (_, v, lag)) in reg_specs.iter().enumerate() {
                let s_p = slot - (*lag as i64) - 1;
                let Some(&r_p) = slot_to_row.get(&s_p) else {
                    ok = false;
                    break;
                };
                let Some(vp) = read_num(v, r_p)? else {
                    ok = false;
                    break;
                };
                dx.push(x_lvl[idx_reg] - vp);
            }
            if !ok {
                continue;
            }
            let mut iv_diff = Vec::with_capacity(exog_specs.len() + extra_inst_specs.len());
            // Differenced strictly exogenous regressors (using their exact lag-adjusted `dx` column)
            iv_diff.extend_from_slice(&dx[exog_start_idx..k_slopes]);
            // Additional `inst()` variables enter in LEVELS (NOT differenced, matching Stata `xtabond`)
            for (_, v, lag) in &extra_inst_specs {
                let s_i = slot - (*lag as i64);
                let Some(&r_i) = slot_to_row.get(&s_i) else {
                    ok = false;
                    break;
                };
                let Some(vc) = read_num(v, r_i)? else {
                    ok = false;
                    break;
                };
                iv_diff.push(vc);
            }
            if !ok {
                continue;
            }
            esample_mask[row] = true;
            used_slots.insert(slot);
            est_t_min = est_t_min.min(tv);
            est_t_max = est_t_max.max(tv);
            obs.push(AbPanelObs {
                slot,
                dy: y_c - y_p,
                dx,
                iv_diff,
            });
        }
        if !obs.is_empty() || (!noconstant && !lvl_obs.is_empty()) {
            ab_panels.push(AbPanel {
                obs,
                lvl_obs,
                slot_to_row,
            });
        }
    }

    if ab_panels.iter().all(|p| p.obs.is_empty()) {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    // Screen collinear regressors in LEVELS (matching Stata `xtabond`, which drops exact
    // duplicates like `xtabond y x xx` from `e(b)`/`e(V)`/`sig2` while retaining time-invariant
    // regressors that are non-collinear in levels).
    {
        let mut x_lvl_rows: Vec<&[f64]> = Vec::new();
        for p in &ab_panels {
            if !p.lvl_obs.is_empty() {
                for lo in &p.lvl_obs {
                    x_lvl_rows.push(&lo.x_lvl);
                }
            } else {
                for o in &p.obs {
                    x_lvl_rows.push(&o.dx);
                }
            }
        }
        let n_chk = x_lvl_rows.len();
        if n_chk > 0 && k_slopes > 0 {
            let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k_slopes + 1);
            if !noconstant {
                let inv = 1.0 / (n_chk as f64).sqrt();
                basis.push(vec![inv; n_chk]);
            }
            let mut keep_reg: Vec<usize> = Vec::with_capacity(k_slopes);
            for j in 0..k_slopes {
                let mut col: Vec<f64> = x_lvl_rows.iter().map(|r| r[j]).collect();
                let ss_orig: f64 = col.iter().map(|v| v * v).sum();
                if ss_orig <= 1e-18 {
                    continue;
                }
                for q in &basis {
                    let dot: f64 = col.iter().zip(q).map(|(a, b)| a * b).sum();
                    for (c, &qv) in col.iter_mut().zip(q) {
                        *c -= dot * qv;
                    }
                }
                let ss_rem: f64 = col.iter().map(|v| v * v).sum();
                if ss_rem > 1e-10 * ss_orig {
                    let inv = 1.0 / ss_rem.sqrt();
                    for c in &mut col {
                        *c *= inv;
                    }
                    basis.push(col);
                    keep_reg.push(j);
                }
            }
            if keep_reg.len() < k_slopes {
                let new_specs: Vec<(String, String, usize)> =
                    keep_reg.iter().map(|&j| reg_specs[j].clone()).collect();
                let n_ex = exog_specs.len();
                let keep_exog_iv: Vec<usize> = (0..n_ex)
                    .filter(|&ei| keep_reg.contains(&(exog_start_idx + ei)))
                    .collect();
                for p in &mut ab_panels {
                    for o in &mut p.obs {
                        o.dx = keep_reg.iter().map(|&j| o.dx[j]).collect();
                        let mut new_iv =
                            Vec::with_capacity(keep_exog_iv.len() + extra_inst_specs.len());
                        for &ei in &keep_exog_iv {
                            new_iv.push(o.iv_diff[ei]);
                        }
                        for k in n_ex..o.iv_diff.len() {
                            new_iv.push(o.iv_diff[k]);
                        }
                        o.iv_diff = new_iv;
                    }
                    for lo in &mut p.lvl_obs {
                        lo.x_lvl = keep_reg.iter().map(|&j| lo.x_lvl[j]).collect();
                    }
                }
                reg_specs = new_specs;
                k_slopes = reg_specs.len();
                k_total = if noconstant { k_slopes } else { k_slopes + 1 };
            }
        }
    }

    // Build GMM instrument column layout across all active time slots `t in used_slots`:
    // 1. Lagged levels of `depvar`: for each active slot `t`, lags `s = 2 ..= min(t_avail, maxldep)`
    // 2. Lagged levels of `pre()` vars: for each active slot `t`, lags `s = 1 ..= max_pre`
    // 3. Lagged levels of `endogenous()` vars: for each active slot `t`, lags `s = 2 ..= max_end`
    // 4. Differenced strictly exogenous regressors + `inst()` vars (collapsed across time)
    let min_slot_global = ab_panels
        .iter()
        .flat_map(|p| p.slot_to_row.keys().copied())
        .min()
        .unwrap_or(0);

    #[derive(Debug, Clone)]
    struct GmmColSpec {
        target_slot: i64,
        var: String,
        src_slot: i64,
    }
    let mut gmm_cols: Vec<GmmColSpec> = Vec::new();
    for &t_slot in &used_slots {
        // Depvar lags: `y_{t - 2}, y_{t - 3}, ...` down to `min_slot_global` (capped by maxldep)
        let mut count = 0usize;
        let mut s = t_slot - 2;
        while s >= min_slot_global {
            if let Some(m) = maxldep
                && count >= m
            {
                break;
            }
            // Include column if at least one panel has non-missing value at `s` for slot `t_slot`
            let any_present = ab_panels.iter().any(|p| {
                p.obs.iter().any(|o| o.slot == t_slot)
                    && p.slot_to_row
                        .get(&s)
                        .and_then(|&r| read_num(&depvar, r).ok().flatten())
                        .is_some()
            });
            if any_present {
                gmm_cols.push(GmmColSpec {
                    target_slot: t_slot,
                    var: depvar.clone(),
                    src_slot: s,
                });
                count += 1;
            }
            s -= 1;
        }
    }

    // Pre and endogenous GMM-style instruments:
    // For `lagstruct(p, q)`, the regressor includes `x, L.x, ..., L^p.x`, so valid GMM
    // instrument lags start at `(1 + p)` for predetermined and `(2 + p)` for endogenous.
    for sp in &specials {
        let start_lag = (if sp.is_endogenous { 2i64 } else { 1i64 }) + (sp.n_lags as i64);
        let cap = sp.max_gmm_lags.or(maxlags);
        for v in &sp.vars {
            for &t_slot in &used_slots {
                let mut count = 0usize;
                let mut s = t_slot - start_lag;
                while s >= min_slot_global {
                    if let Some(m) = cap
                        && count >= m
                    {
                        break;
                    }
                    let any_present = ab_panels.iter().any(|p| {
                        p.obs.iter().any(|o| o.slot == t_slot)
                            && p.slot_to_row
                                .get(&s)
                                .and_then(|&r| read_num(v, r).ok().flatten())
                                .is_some()
                    });
                    if any_present {
                        gmm_cols.push(GmmColSpec {
                            target_slot: t_slot,
                            var: v.clone(),
                            src_slot: s,
                        });
                        count += 1;
                    }
                    s -= 1;
                }
            }
        }
    }

    let n_gmm = gmm_cols.len();
    let n_iv = ab_panels
        .iter()
        .find_map(|p| p.obs.first())
        .map_or(0, |o| o.iv_diff.len());
    let m_diff = n_gmm + n_iv;
    let m_total = m_diff + usize::from(!noconstant);
    if m_diff < k_slopes {
        return Err(SessionError::runtime(
            481,
            "not enough instruments to identify parameters",
        ));
    }

    // Assemble stacked per-panel GMM system `(Z_i, X_i, y_i, H_i)`:
    // - Top `T_diff` rows: first-differenced equations (`D.y`, `D.X`, `0`, `Z_diff`, `0`)
    // - Bottom `T_lvl` rows (when `!noconstant`): level equations (`y`, `X`, `1`, `0`, `1`) with `H_lvl = I`
    // This exact Arellano-Bond / Stata stacked system makes 1-step, 1-step robust, 2-step,
    // 2-step Windmeijer, `_cons`, `e(sargan)`, and `e(zrank)` 100% consistent!
    let mut cols_of_slot: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (c, gc) in gmm_cols.iter().enumerate() {
        cols_of_slot.entry(gc.target_slot).or_default().push(c);
    }
    let mut z_panels: Vec<AbInstruments> = Vec::with_capacity(ab_panels.len());
    let mut x_panels: Vec<Vec<f64>> = Vec::with_capacity(ab_panels.len());
    let mut y_panels: Vec<Vec<f64>> = Vec::with_capacity(ab_panels.len());
    let mut t_diff_panels: Vec<usize> = Vec::with_capacity(ab_panels.len());

    let mut ztx = vec![0.0; m_total * k_total];
    let mut zty = vec![0.0; m_total];
    let mut zhz = vec![0.0; m_total * m_total];
    let mut n_est = 0usize;

    for p in &ab_panels {
        let td = p.obs.len();
        let tl = if noconstant { 0 } else { p.lvl_obs.len() };
        let ti = td + tl;
        n_est += td;
        t_diff_panels.push(td);
        let mut zi = AbInstruments::default();
        let mut xi = vec![0.0; ti * k_total];
        let mut yi = vec![0.0; ti];
        for (r, o) in p.obs.iter().enumerate() {
            yi[r] = o.dy;
            for j in 0..k_slopes {
                xi[r * k_total + j] = o.dx[j];
            }
            for &c in cols_of_slot.get(&o.slot).into_iter().flatten() {
                let gc = &gmm_cols[c];
                if let Some(&src_r) = p.slot_to_row.get(&gc.src_slot)
                    && let Some(val) = read_num(&gc.var, src_r)?
                {
                    zi.push(c, val);
                }
            }
            for (c, &iv_val) in o.iv_diff.iter().enumerate() {
                zi.push(n_gmm + c, iv_val);
            }
            zi.end_row();
        }
        if !noconstant {
            for (k, lo) in p.lvl_obs.iter().enumerate() {
                let r = td + k;
                yi[r] = lo.y_lvl;
                for j in 0..k_slopes {
                    xi[r * k_total + j] = lo.x_lvl[j];
                }
                xi[r * k_total + k_slopes] = 1.0;
                zi.push(m_diff, 1.0);
                zi.end_row();
            }
        }
        for r in 0..ti {
            for (a, zra) in zi.row(r) {
                zty[a] += zra * yi[r];
                for j in 0..k_total {
                    ztx[a * k_total + j] += zra * xi[r * k_total + j];
                }
            }
        }
        // Block-diagonal `H_i = diag(H_diff_i, I_{tl})`
        let slots: Vec<i64> = p.obs.iter().map(|o| o.slot).collect();
        zi.add_zhz(&slots, m_total, &mut zhz);
        z_panels.push(zi);
        x_panels.push(xi);
        y_panels.push(yi);
    }
    for a in 0..m_total {
        for b in 0..a {
            zhz[a * m_total + b] = zhz[b * m_total + a];
        }
    }

    // One-step GMM weight matrix `A1 = invsym(Z' H Z)` (Stata largest-pivot symmetric g-inverse)
    let (a1, zrank_total) = sym_invsym_pivoted(&zhz, m_total);
    let a1_ztx = matmul(&a1, &ztx, m_total, m_total, k_total);
    let mut q1 = vec![0.0; k_total * k_total];
    for a in 0..m_total {
        for j in 0..k_total {
            let z_aj = ztx[a * k_total + j];
            for k in 0..k_total {
                q1[j * k_total + k] += z_aj * a1_ztx[a * k_total + k];
            }
        }
    }
    symmetrize(&mut q1, k_total);
    let (q1_inv, rank1) = match invert_sym(&q1, k_total) {
        Some(inv) => (inv, k_total),
        None => {
            let (ginv, rk) = sym_invsym_pivoted(&q1, k_total);
            if rk == 0 {
                return Err(SessionError::runtime(
                    498,
                    "xtabond: GMM matrix is singular",
                ));
            }
            (ginv, rk)
        }
    };
    let a1_zty = mat_vec(&a1, &zty, m_total);
    let mut rhs1 = vec![0.0; k_total];
    for a in 0..m_total {
        for j in 0..k_total {
            rhs1[j] += ztx[a * k_total + j] * a1_zty[a];
        }
    }
    let b1 = mat_vec(&q1_inv, &rhs1, k_total);

    // Evaluate stacked residuals, diff-only RSS (for `sig2`), and, if asked for,
    // `W_e = sum_i Z_i' e_i e_i' Z_i`
    let eval_resids = |b: &[f64], with_we: bool| -> (Vec<Vec<f64>>, f64, Vec<f64>) {
        // Panels whose `Z_i' e_i` are added to `W_e` in one pass.
        const AT_ONCE: usize = 64;
        let mut res_list = Vec::with_capacity(ab_panels.len());
        let mut rss_diff = 0.0;
        let mut ze_outer = vec![0.0; if with_we { m_total * m_total } else { 0 }];
        let mut ztes: Vec<f64> = Vec::new();
        let mut waiting = 0;
        for (idx, td) in t_diff_panels.iter().copied().enumerate() {
            let xi = &x_panels[idx];
            let yi = &y_panels[idx];
            let zi = &z_panels[idx];
            let ti = yi.len();
            let mut ei = vec![0.0; ti];
            for r in 0..ti {
                let mut fit = 0.0;
                for j in 0..k_total {
                    fit += xi[r * k_total + j] * b[j];
                }
                ei[r] = yi[r] - fit;
                if r < td {
                    rss_diff += ei[r] * ei[r];
                }
            }
            if with_we {
                let start = ztes.len();
                ztes.resize(start + m_total, 0.0);
                for (r, &er) in ei.iter().enumerate() {
                    zi.add_row(r, er, &mut ztes[start..]);
                }
                waiting += 1;
                if waiting == AT_ONCE || idx + 1 == t_diff_panels.len() {
                    let ones = &[1.0; AT_ONCE][..waiting];
                    add_outer_products(&ztes, m_total, ones, &mut ze_outer, m_total, 1);
                    ztes.clear();
                    waiting = 0;
                }
            }
            res_list.push(ei);
        }
        if with_we {
            for a in 0..m_total {
                for c in 0..a {
                    ze_outer[a * m_total + c] = ze_outer[c * m_total + a];
                }
            }
        }
        (res_list, rss_diff, ze_outer)
    };

    let (e1_list, rss1, we1) = eval_resids(&b1, is_robust || twostep);
    let sig2_1 = rss1 / (2.0 * (n_est as f64 - k_total as f64).max(1.0));

    let (b_full, v_full, sargan_opt, sig2_out, rss_out, rank_out, ar_e_list, ar_q_inv, ar_a_ztx) =
        if !twostep {
            let v1 = if is_robust {
                let m_mid = matmul(&we1, &a1_ztx, m_total, m_total, k_total);
                let mut meat = vec![0.0; k_total * k_total];
                for a in 0..m_total {
                    for j in 0..k_total {
                        for k in 0..k_total {
                            meat[j * k_total + k] +=
                                a1_ztx[a * k_total + j] * m_mid[a * k_total + k];
                        }
                    }
                }
                let qm = matmul(&q1_inv, &meat, k_total, k_total, k_total);
                let mut v = matmul(&qm, &q1_inv, k_total, k_total, k_total);
                symmetrize(&mut v, k_total);
                v
            } else {
                q1_inv.iter().map(|&v| v * sig2_1).collect()
            };
            let sargan = if is_robust || rank1 < k_total {
                None
            } else {
                let mut zte = vec![0.0; m_total];
                for (idx, ei) in e1_list.iter().enumerate() {
                    let zi = &z_panels[idx];
                    for (r, &er) in ei.iter().enumerate() {
                        zi.add_row(r, er, &mut zte);
                    }
                }
                let a1_zte = mat_vec(&a1, &zte, m_total);
                let q: f64 = zte.iter().zip(&a1_zte).map(|(x, y)| x * y).sum();
                Some((q / sig2_1.max(1e-15)).max(0.0))
            };
            (b1, v1, sargan, sig2_1, rss1, rank1, e1_list, q1_inv, a1_ztx)
        } else {
            // Two-step GMM: `A2 = invsym(W_e1)` (Stata largest-pivot symmetric g-inverse)
            let (a2, _) = sym_invsym_pivoted(&we1, m_total);
            let a2_ztx = matmul(&a2, &ztx, m_total, m_total, k_total);
            let mut q2 = vec![0.0; k_total * k_total];
            for a in 0..m_total {
                for j in 0..k_total {
                    let z_aj = ztx[a * k_total + j];
                    for k in 0..k_total {
                        q2[j * k_total + k] += z_aj * a2_ztx[a * k_total + k];
                    }
                }
            }
            symmetrize(&mut q2, k_total);
            let (q2_inv, rank2) = match invert_sym(&q2, k_total) {
                Some(inv) => (inv, k_total),
                None => {
                    let (ginv, rk) = sym_invsym_pivoted(&q2, k_total);
                    if rk == 0 {
                        return Err(SessionError::runtime(
                            498,
                            "xtabond: two-step GMM matrix is singular",
                        ));
                    }
                    (ginv, rk)
                }
            };
            let a2_zty = mat_vec(&a2, &zty, m_total);
            let mut rhs2 = vec![0.0; k_total];
            for a in 0..m_total {
                for j in 0..k_total {
                    rhs2[j] += ztx[a * k_total + j] * a2_zty[a];
                }
            }
            let b2 = mat_vec(&q2_inv, &rhs2, k_total);
            let (e2_list, rss2, _) = eval_resids(&b2, false);
            let sig2_2 = rss2 / (2.0 * (n_est as f64 - k_total as f64).max(1.0));

            let v2 = if !is_robust {
                q2_inv.clone()
            } else {
                // Windmeijer (2005) finite-sample corrected VCE on full stacked system
                let mut zte2 = vec![0.0; m_total];
                for (idx, ei) in e2_list.iter().enumerate() {
                    let zi = &z_panels[idx];
                    for (r, &er) in ei.iter().enumerate() {
                        zi.add_row(r, er, &mut zte2);
                    }
                }
                let a2_zte2 = mat_vec(&a2, &zte2, m_total);
                let mut d_mat = vec![0.0; k_total * k_total];
                for p_col in 0..k_total {
                    let mut dw_vec = vec![0.0; m_total];
                    for (idx, ei1) in e1_list.iter().enumerate() {
                        let ti = ei1.len();
                        let zi = &z_panels[idx];
                        let xi = &x_panels[idx];
                        let mut zte1_i = vec![0.0; m_total];
                        let mut ztxp_i = vec![0.0; m_total];
                        for r in 0..ti {
                            zi.add_row(r, ei1[r], &mut zte1_i);
                            zi.add_row(r, xi[r * k_total + p_col], &mut ztxp_i);
                        }
                        let s_e: f64 = zte1_i.iter().zip(&a2_zte2).map(|(x, y)| x * y).sum();
                        let s_x: f64 = ztxp_i.iter().zip(&a2_zte2).map(|(x, y)| x * y).sum();
                        for a in 0..m_total {
                            dw_vec[a] -= ztxp_i[a] * s_e + zte1_i[a] * s_x;
                        }
                    }
                    let mut vp = vec![0.0; k_total];
                    for a in 0..m_total {
                        for j in 0..k_total {
                            vp[j] += a2_ztx[a * k_total + j] * dw_vec[a];
                        }
                    }
                    let dp = mat_vec(&q2_inv, &vp, k_total);
                    for j in 0..k_total {
                        d_mat[j * k_total + p_col] = -dp[j];
                    }
                }
                // When `!noconstant` (stacked diff + level system), Stata projects `W_e1` onto
                // the non-zero pivot subspace of `A2 = invsym(W_e1)` before forming `V1_rob`
                // inside Windmeijer (`M * W_e1 * M` where `M[a,a] = 1` iff `A2[a,a] != 0`).
                let we1_eff: Vec<f64> = if !noconstant {
                    let mut w = we1.clone();
                    for a in 0..m_total {
                        if a2[a * m_total + a] == 0.0 {
                            for b in 0..m_total {
                                w[a * m_total + b] = 0.0;
                                w[b * m_total + a] = 0.0;
                            }
                        }
                    }
                    w
                } else {
                    we1.clone()
                };
                let m_mid = matmul(&we1_eff, &a1_ztx, m_total, m_total, k_total);
                let mut meat1 = vec![0.0; k_total * k_total];
                for a in 0..m_total {
                    for j in 0..k_total {
                        for k in 0..k_total {
                            meat1[j * k_total + k] +=
                                a1_ztx[a * k_total + j] * m_mid[a * k_total + k];
                        }
                    }
                }
                let qm1 = matmul(&q1_inv, &meat1, k_total, k_total, k_total);
                let v1_rob = matmul(&qm1, &q1_inv, k_total, k_total, k_total);

                let dv2 = matmul(&d_mat, &q2_inv, k_total, k_total, k_total);
                let dv1 = matmul(&d_mat, &v1_rob, k_total, k_total, k_total);
                let mut vw = vec![0.0; k_total * k_total];
                for r in 0..k_total {
                    for c in 0..k_total {
                        let mut dv1dt = 0.0;
                        for k in 0..k_total {
                            dv1dt += dv1[r * k_total + k] * d_mat[c * k_total + k];
                        }
                        vw[r * k_total + c] = q2_inv[r * k_total + c]
                            + dv2[r * k_total + c]
                            + dv2[c * k_total + r]
                            + dv1dt;
                    }
                }
                symmetrize(&mut vw, k_total);
                vw
            };

            let sargan = if is_robust || rank2 < k_total {
                None
            } else {
                let mut zte2 = vec![0.0; m_total];
                for (idx, ei) in e2_list.iter().enumerate() {
                    let zi = &z_panels[idx];
                    for (r, &er) in ei.iter().enumerate() {
                        zi.add_row(r, er, &mut zte2);
                    }
                }
                let a2_zte2 = mat_vec(&a2, &zte2, m_total);
                let q: f64 = zte2.iter().zip(&a2_zte2).map(|(x, y)| x * y).sum();
                Some(q.max(0.0))
            };
            (b2, v2, sargan, sig2_2, rss2, rank2, e2_list, q2_inv, a2_ztx)
        };

    // Black-box Stata 19.5:
    // 1. `xtabond` enforces `artests(#) <= g_max` unconditionally (including 1-step non-robust
    //    GMM and default `artests(2)`), failing with `r(498)` whenever `artests > g_max`.
    // 2. Subsequent `estat abond, artests(k)` on an unchanged/re-sorted dataset allows up to
    //    `max_estat_ar = max_i |{t : t in diff_obs_i} U {t - 1 : t in diff_obs_i}|` (the largest
    //    number of level periods participating in first-differenced residuals in any panel),
    //    failing with `r(498)` beyond that. Precompute all `1..=max_estat_ar` orders now so
    //    `estat abond` never re-executes `e(cmdline)` on mutated data or dropped tempvars.
    let g_max_usize: usize = ab_panels
        .iter()
        .filter(|p| !p.obs.is_empty())
        .map(|p| p.obs.len())
        .max()
        .unwrap_or(0);
    if artests > g_max_usize {
        return Err(SessionError::runtime(
            498,
            format!(
                "artests({artests}) must be less than or equal to maximum panel observations ({g_max_usize})"
            ),
        ));
    }
    let max_estat_ar: usize = ab_panels
        .iter()
        .map(|p| {
            let mut level_slots = std::collections::BTreeSet::new();
            for o in &p.obs {
                level_slots.insert(o.slot);
                level_slots.insert(o.slot - 1);
            }
            level_slots.len()
        })
        .max()
        .unwrap_or(0);
    let mut all_arm_stats: Vec<(usize, Option<f64>)> = Vec::new();
    if is_robust || twostep {
        for order in 1..=max_estat_ar.max(artests) {
            let z_opt = compute_abond_z(
                order,
                &ab_panels,
                &z_panels,
                &x_panels,
                &t_diff_panels,
                &ar_e_list,
                &ar_q_inv,
                &ar_a_ztx,
                &v_full,
                m_total,
                k_total,
            );
            all_arm_stats.push((order, z_opt));
        }
    }

    // Build FittedDesignSpec using exact TS/var terms so `predict, xb` evaluates in levels!
    let mut columns: Vec<FittedColumnSpec> = Vec::with_capacity(k_total);
    for (term, _var, _lag) in &reg_specs {
        columns.push(make_plain_col(term, term));
    }
    if !noconstant {
        columns.push(make_cons_col(""));
    }
    let stripes: Vec<(String, String)> = columns.iter().map(|c| c.stripe.clone()).collect();
    let design = FittedDesignSpec {
        equation: String::new(),
        columns,
        factor_levels: BTreeMap::new(),
        include_constant: !noconstant,
        aliases: None,
        alias_snapshot: None,
    };

    let non_cons: Vec<usize> = (0..k_slopes)
        .filter(|&j| v_full[j * k_total + j] > 0.0)
        .collect();
    let (chi2, df_m, _p_val) =
        wald_model_test(&b_full, &v_full, k_total, &non_cons, rank_out, None);

    let n_g = ab_panels.iter().filter(|p| !p.obs.is_empty()).count();
    let g_min = ab_panels
        .iter()
        .filter(|p| !p.obs.is_empty())
        .map(|p| p.obs.len())
        .min()
        .unwrap_or(0) as f64;
    let g_max = g_max_usize as f64;
    let g_avg = (n_est as f64) / (n_g.max(1) as f64);

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_est as f64);
    put(&mut scalars, "N_g", n_g as f64);
    put(&mut scalars, "g_min", g_min);
    put(&mut scalars, "g_avg", g_avg);
    put(&mut scalars, "g_max", g_max);
    put(&mut scalars, "t_min", est_t_min);
    put(&mut scalars, "t_max", est_t_max);
    put(&mut scalars, "zrank", zrank_total as f64);
    put(&mut scalars, "sig2", sig2_out);
    put(&mut scalars, "rss", rss_out);
    if let Some(s) = sargan_opt {
        put(&mut scalars, "sargan", s);
        let df_s = zrank_total.saturating_sub(rank_out) as f64;
        put(&mut scalars, "df_sargan", df_s);
        if df_s > 0.0 {
            put(&mut scalars, "p_sargan", chi2_tail(df_s, s));
        }
    } else if !is_robust {
        scalars.insert(
            "sargan".to_string(),
            StataScalar::Missing(StataMissing::Dot),
        );
    }
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "rank", rank_out as f64);
    put(&mut scalars, "rc", 0.0);
    if is_robust || twostep {
        put(&mut scalars, "artests", artests as f64);
        for &(order, z_opt) in all_arm_stats.iter().take(artests) {
            match z_opt {
                Some(z) => {
                    put(&mut scalars, &format!("arm{order}"), z);
                }
                None => {
                    scalars.insert(
                        format!("arm{order}"),
                        StataScalar::Missing(StataMissing::Dot),
                    );
                }
            }
        }
    } else {
        put(&mut scalars, "artests", 0.0);
    }

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "xtabond"),
            ("cmdline", &format!("xtabond {}", rest.trim())),
            ("depvar", &depvar),
            ("predict", "xtabond_p"),
            ("title", "Arellano-Bond dynamic panel-data estimation"),
            ("ivar", &panel_var),
            ("tvar", &time_var),
            ("estimator", if twostep { "twostep" } else { "onestep" }),
            ("vce", if is_robust { "robust" } else { "gmm" }),
            ("chi2type", "Wald"),
            ("properties", "b V"),
        ],
    );
    if is_robust {
        macros.insert(
            "vcetype".to_string(),
            if twostep {
                "WC-robust".to_string()
            } else {
                "Robust".to_string()
            },
        );
    }

    let res = EstimationResult {
        cmd: "xtabond".to_string(),
        depvar,
        title: "Arellano-Bond dynamic panel-data estimation".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: esample_mask,
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    let cache_entry = if is_robust || twostep {
        Some(XtabondAbondCacheEntry {
            est_key: XtabondEstKey {
                cmdline: format!("xtabond {}", rest.trim()),
                n_bits: (n_est as f64).to_bits(),
                artests,
                b_hash: xtabond_b_hash(&res.b),
            },
            dataset_sig: xtabond_cache_signature(session),
            max_estat_ar,
            all_arm_stats,
        })
    } else {
        None
    };
    res.publish_owned_with_display(session, level, display)?;
    XTABOND_ABOND_CACHE.with(|cell| {
        *cell.borrow_mut() = cache_entry;
    });
    Ok(())
}

// =============================================================================================
// 6. `xtregar` — Baltagi-Wu (1999) Fixed-Effects & Random-Effects AR(1) Linear Panel Model
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegarRhoType {
    Dw,
    Regress,
    Freg,
    Tscorr,
    Theil,
    Nagar,
}

impl RegarRhoType {
    fn as_stata(self) -> &'static str {
        match self {
            Self::Dw => "dw",
            Self::Regress => "regress",
            Self::Freg => "freg",
            Self::Tscorr => "tscorr",
            Self::Theil => "theil",
            Self::Nagar => "nagar",
        }
    }
}

/// Execute `xtregar depvar [indepvars] [if] [in], [fe | re | rhotype() rhof(#) lbi twostep]`.
pub fn exec_xtregar(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_xtregar_inner(session, rest))
}

#[allow(clippy::too_many_lines)]
fn exec_xtregar_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut is_fe: Option<bool> = None;
    let mut rhotype = RegarRhoType::Dw;
    let mut rhof: Option<f64> = None;
    let mut lbi_opt = false;
    let mut twostep = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "fe" && arg.is_none() {
            if is_fe.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one of fe or re may be specified",
                ));
            }
            is_fe = Some(true);
        } else if lower == "re" && arg.is_none() {
            if is_fe.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one of fe or re may be specified",
                ));
            }
            is_fe = Some(false);
        } else if abbrev(&lower, "rhotype", 4) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("rhotype() requires an argument"))?
                .trim()
                .to_ascii_lowercase();
            if v == "dw" {
                rhotype = RegarRhoType::Dw;
            } else if abbrev(&v, "regress", 3) {
                rhotype = RegarRhoType::Regress;
            } else if abbrev(&v, "freg", 4) {
                rhotype = RegarRhoType::Freg;
            } else if abbrev(&v, "tscorr", 3) {
                rhotype = RegarRhoType::Tscorr;
            } else if abbrev(&v, "theil", 3) {
                rhotype = RegarRhoType::Theil;
            } else if abbrev(&v, "nagar", 3) {
                rhotype = RegarRhoType::Nagar;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("rhotype({v}) not allowed"),
                ));
            }
        } else if lower == "rhof" {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("rhof() requires a number"))?
                .trim()
                .parse::<f64>()
                .map_err(|_| SessionError::runtime(198, "invalid rhof()"))?;
            if !(-1.0 < v && v < 1.0) {
                return Err(SessionError::runtime(
                    198,
                    "rhof() must be strictly between -1 and 1",
                ));
            }
            rhof = Some(v);
        } else if lower == "lbi" && arg.is_none() {
            lbi_opt = true;
        } else if abbrev(&lower, "twostep", 3) && arg.is_none() {
            twostep = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
        } else if is_ignorable_ml_option(&lower) && !abbrev(&lower, "technique", 4) {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_xt(session, "xtregar", None, main_raw, level, display)? {
        return Ok(());
    }

    let is_fe = is_fe.unwrap_or(false);
    let panel_var = require_panel_var(session, None)?;
    let time_var = require_time_var(session, None)?;

    let extra_num = vec![time_var.clone()];
    let extra_any = vec![panel_var.clone()];
    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: true,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    let n = data.sample.n_kept();
    let layout = build_panel_layout(session, &panel_var, Some(&time_var), &data.sample)?;
    let all_rows: Vec<usize> = (0..n).collect();
    let ones_n = vec![1.0; n];
    let kept = screen_collinear(&mut data.expanded, &all_rows, &ones_n, true);
    let px = kept.len();
    let x_full = gather_x(&data.expanded, &all_rows, &kept);
    let y_full = &data.y;

    // Identify non-constant slope columns inside `kept`
    let cons_pos = kept.iter().position(|&c| {
        matches!(
            data.expanded.spec.columns[c].components.as_slice(),
            [FittedComponent::Constant]
        )
    });
    let slope_local: Vec<usize> = (0..px).filter(|&j| Some(j) != cons_pos).collect();
    let k_slopes = slope_local.len();

    // Step 1: Within-FE OLS on all observations to obtain AR(1) residuals `e_it`, `d1`, `LBI`, and `rho_ar`
    let mut x_w = vec![0.0; n * k_slopes];
    let mut y_w = vec![0.0; n];
    for pg in &layout.panels {
        let ti = pg.rows.len() as f64;
        let ym: f64 = pg.rows.iter().map(|&r| y_full[r]).sum::<f64>() / ti;
        let mut xm = vec![0.0; k_slopes];
        for &r in &pg.rows {
            for (s, &j) in slope_local.iter().enumerate() {
                xm[s] += x_full[r * px + j];
            }
        }
        for xm_val in &mut xm {
            *xm_val /= ti;
        }
        for &r in &pg.rows {
            y_w[r] = y_full[r] - ym;
            for (s, &j) in slope_local.iter().enumerate() {
                x_w[r * k_slopes + s] = x_full[r * px + j] - xm[s];
            }
        }
    }
    // Screen within-collinear regressors (time-invariant covariates) for FE within OLS
    let mut keep_w = Vec::new();
    let mut x_w_act = Vec::new();
    for s in 0..k_slopes {
        let ss: f64 = (0..n).map(|i| x_w[i * k_slopes + s].powi(2)).sum();
        if ss > 1e-12 {
            keep_w.push(s);
        }
    }
    let kw = keep_w.len();
    x_w_act.resize(n * kw, 0.0);
    for i in 0..n {
        for (a, &s) in keep_w.iter().enumerate() {
            x_w_act[i * kw + a] = x_w[i * k_slopes + s];
        }
    }
    let b_within0 = if kw > 0 {
        weighted_ols(&x_w_act, &y_w, &ones_n, n, kw).unwrap_or_else(|| vec![0.0; kw])
    } else {
        Vec::new()
    };
    let mut fit = Vec::with_capacity(n);
    // `y - X b`; an offset of 0.0 makes every fit the sum of its products started at 0.0.
    let zeros = vec![0.0; n];
    let mut residuals = |y: &[f64], x: &[f64], b: &[f64], e: &mut Vec<f64>| {
        linear_index(x, &zeros, &all_rows, b, &mut fit);
        e.clear();
        e.extend(y.iter().zip(&fit).map(|(y, fit)| y - fit));
    };
    let mut e_w = Vec::with_capacity(n);
    residuals(&y_w, &x_w_act, &b_within0, &mut e_w);

    // Compute Bhargava-Franzini-Narendranathan `d1`, Baltagi-Wu `LBI`, and `rho_ar`
    let n_g = layout.n_g;
    let nf = n as f64;
    let k_reg = (kw + 1) as f64; // slopes + constant (verified Stata `theil`/`nagar` df)

    let eval_rho_stats = |e_vec: &[f64]| -> (f64, f64, f64) {
        let mut sum_e2 = 0.0;
        let mut sum_diff2 = 0.0;
        let mut sum_prod = 0.0;
        let mut sum_prev2 = 0.0;
        let mut sum_curr2 = 0.0;
        let mut sum_ends2 = 0.0;
        let mut n_pairs = 0usize;
        for pg in &layout.panels {
            let m = pg.rows.len();
            if m == 0 {
                continue;
            }
            for &r in &pg.rows {
                sum_e2 += e_vec[r] * e_vec[r];
            }
            sum_ends2 += e_vec[pg.rows[0]].powi(2);
            for k in 1..m {
                if is_contiguous(pg.times[k - 1], pg.times[k], layout.delta) {
                    let ep = e_vec[pg.rows[k - 1]];
                    let ec = e_vec[pg.rows[k]];
                    sum_diff2 += (ec - ep).powi(2);
                    sum_prod += ec * ep;
                    sum_prev2 += ep * ep;
                    sum_curr2 += ec * ec;
                    n_pairs += 1;
                } else {
                    sum_ends2 += e_vec[pg.rows[k - 1]].powi(2) + e_vec[pg.rows[k]].powi(2);
                }
            }
            sum_ends2 += e_vec[pg.rows[m - 1]].powi(2);
        }
        let d_val = if sum_e2 > 0.0 {
            sum_diff2 / sum_e2
        } else {
            2.0
        };
        let lbi_v = if sum_e2 > 0.0 {
            (sum_diff2 + sum_ends2) / sum_e2
        } else {
            2.0
        };
        let raw = match rhotype {
            RegarRhoType::Dw => 1.0 - 0.5 * d_val,
            RegarRhoType::Regress => {
                if sum_prev2 > 0.0 {
                    sum_prod / sum_prev2
                } else {
                    0.0
                }
            }
            RegarRhoType::Freg => {
                if sum_curr2 > 0.0 {
                    sum_prod / sum_curr2
                } else {
                    0.0
                }
            }
            RegarRhoType::Tscorr => {
                if sum_e2 > 0.0 {
                    sum_prod / sum_e2
                } else {
                    0.0
                }
            }
            RegarRhoType::Theil => {
                let r_ts = if sum_e2 > 0.0 { sum_prod / sum_e2 } else { 0.0 };
                let np = n_pairs as f64;
                if np > 0.0 {
                    r_ts * (nf - k_reg) / np
                } else {
                    r_ts
                }
            }
            RegarRhoType::Nagar => {
                let r_dw = 1.0 - 0.5 * d_val;
                let denom = nf * nf - k_reg * k_reg;
                if denom > 0.0 {
                    (nf * nf * r_dw + k_reg * k_reg) / denom
                } else {
                    r_dw
                }
            }
        };
        (raw.clamp(-1.0 + 1e-10, 1.0 - 1e-10), d_val, lbi_v)
    };

    let (rho_init, d1, lbi_val) = eval_rho_stats(&e_w);
    let rho_ar = if let Some(r_fix) = rhof {
        r_fix
    } else if twostep || kw == 0 {
        rho_init
    } else {
        // Default (non-`twostep`): iterate Prais-Winsten on demeaned `(y_w, x_w)` until `rho` converges.
        let mut r_cur = rho_init;
        let mut y_pw = vec![0.0; n];
        let mut x_pw = vec![0.0; n * kw];
        let mut e_cur = Vec::with_capacity(n);
        for _ in 0..50 {
            let mut gaps = Ar1Gaps::new(r_cur, layout.delta);
            for pg in &layout.panels {
                if pg.rows.is_empty() {
                    continue;
                }
                let r0 = pg.rows[0];
                let s0 = (1.0 - r_cur * r_cur).max(0.0).sqrt();
                y_pw[r0] = s0 * y_w[r0];
                for a in 0..kw {
                    x_pw[r0 * kw + a] = s0 * x_w_act[r0 * kw + a];
                }
                for k in 1..pg.rows.len() {
                    let rows = [pg.rows[k - 1], pg.rows[k]];
                    let lag_scale = gaps.between(pg.times[k - 1], pg.times[k]);
                    quasi_difference(&y_w, 1, rows, lag_scale, &mut y_pw);
                    quasi_difference(&x_w_act, kw, rows, lag_scale, &mut x_pw);
                }
            }
            let Some(b_pw) = weighted_ols(&x_pw, &y_pw, &ones_n, n, kw) else {
                break;
            };
            residuals(&y_w, &x_w_act, &b_pw, &mut e_cur);
            let (r_next, _, _) = eval_rho_stats(&e_cur);
            if (r_next - r_cur).abs() < 1e-10 {
                r_cur = r_next;
                break;
            }
            r_cur = r_next;
        }
        r_cur
    };

    // Helper: Baltagi-Wu (1999) AR(1) FE estimation (needed both for `fe` and for `sigma_e` in `re`!)
    // Drops first obs of each panel (`N_fe = N - N_g`).
    let mut fe_rows: Vec<usize> = Vec::with_capacity(n.saturating_sub(n_g));
    let mut y_star_fe = Vec::new();
    let mut x_star_fe = Vec::new();
    let mut panel_fe_idx: Vec<Vec<usize>> = vec![Vec::new(); n_g];

    let mut gaps = Ar1Gaps::new(rho_ar, layout.delta);
    for (p_idx, pg) in layout.panels.iter().enumerate() {
        for k in 1..pg.rows.len() {
            let prev = pg.rows[k - 1];
            let curr = pg.rows[k];
            let [r_g, scale] = gaps.between(pg.times[k - 1], pg.times[k]);
            let idx = fe_rows.len();
            fe_rows.push(curr);
            panel_fe_idx[p_idx].push(idx);
            y_star_fe.push(scale * (y_full[curr] - r_g * y_full[prev]));
            let [xc, xp] = [curr, prev].map(|r| &x_full[r * px..(r + 1) * px]);
            let cells = slope_local.iter();
            x_star_fe.extend(cells.map(|&j| scale * (xc[j] - r_g * xp[j])));
        }
    }
    let n_fe = fe_rows.len();
    if n_fe <= n_g + kw {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    // Within-demean `y_star_fe`, `x_star_fe` by panel and add grand mean for `_cons`
    let y_fe_bar_grand = y_star_fe.iter().sum::<f64>() / (n_fe as f64);
    let mut x_fe_bar_grand = vec![0.0; k_slopes];
    for i in 0..n_fe {
        for s in 0..k_slopes {
            x_fe_bar_grand[s] += x_star_fe[i * k_slopes + s];
        }
    }
    for x_bar in &mut x_fe_bar_grand {
        *x_bar /= n_fe as f64;
    }

    let mut y_fe_dm = vec![0.0; n_fe];
    let mut x_fe_dm = vec![0.0; n_fe * k_slopes];
    let mut panel_y_star_bar = vec![0.0; n_g];
    let mut panel_x_star_bar = vec![0.0; n_g * k_slopes];
    let mut n_g_fe = 0usize;
    for (p_idx, idxs) in panel_fe_idx.iter().enumerate() {
        if idxs.is_empty() {
            continue;
        }
        n_g_fe += 1;
        let m = idxs.len() as f64;
        let ym: f64 = idxs.iter().map(|&i| y_star_fe[i]).sum::<f64>() / m;
        panel_y_star_bar[p_idx] = ym;
        let mut xm = vec![0.0; k_slopes];
        for &i in idxs {
            for s in 0..k_slopes {
                xm[s] += x_star_fe[i * k_slopes + s];
            }
        }
        for s in 0..k_slopes {
            xm[s] /= m;
            panel_x_star_bar[p_idx * k_slopes + s] = xm[s];
        }
        for &i in idxs {
            y_fe_dm[i] = y_star_fe[i] - ym;
            for s in 0..k_slopes {
                x_fe_dm[i * k_slopes + s] = x_star_fe[i * k_slopes + s] - xm[s];
            }
        }
    }

    // Identify panel-time-invariant slopes BEFORE the Baltagi-Wu AR(1) transform so gaps
    // (which multiply by varying `scale_k`) do not create spurious within-panel variation.
    let mut ti_omitted = vec![false; k_slopes];
    for s in 0..k_slopes {
        let j = slope_local[s];
        let max_abs = (0..n)
            .map(|r| x_full[r * px + j].abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let tol = 1e-12 * max_abs;
        let mut max_dev = 0.0_f64;
        for pg in &layout.panels {
            if pg.rows.len() <= 1 {
                continue;
            }
            let mean: f64 =
                pg.rows.iter().map(|&r| x_full[r * px + j]).sum::<f64>() / (pg.rows.len() as f64);
            for &r in &pg.rows {
                let d = (x_full[r * px + j] - mean).abs();
                if d > max_dev {
                    max_dev = d;
                }
            }
        }
        if max_dev <= tol {
            ti_omitted[s] = true;
        }
    }

    // Active non-zero slopes in FE-AR1
    let mut keep_fe_s = Vec::new();
    for s in 0..k_slopes {
        if ti_omitted[s] {
            continue;
        }
        let ss: f64 = (0..n_fe).map(|i| x_fe_dm[i * k_slopes + s].powi(2)).sum();
        if ss > 1e-12 {
            keep_fe_s.push(s);
        }
    }
    let kfe = keep_fe_s.len();
    let mut x_fe_act = vec![0.0; n_fe * kfe];
    for i in 0..n_fe {
        for (a, &s) in keep_fe_s.iter().enumerate() {
            x_fe_act[i * kfe + a] = x_fe_dm[i * k_slopes + s];
        }
    }
    let ones_fe = vec![1.0; n_fe];
    let b_fe_slopes = if kfe > 0 {
        weighted_ols(&x_fe_act, &y_fe_dm, &ones_fe, n_fe, kfe)
            .ok_or_else(|| SessionError::runtime(498, "xtregar: within design is singular"))?
    } else {
        Vec::new()
    };
    let mut rss_fe = 0.0;
    for i in 0..n_fe {
        let mut fit = 0.0;
        for a in 0..kfe {
            fit += x_fe_act[i * kfe + a] * b_fe_slopes[a];
        }
        let r = y_fe_dm[i] - fit;
        rss_fe += r * r;
    }
    let df_r_fe = (n_fe as f64) - (n_g_fe as f64) - (kfe as f64);
    let sig2_e_fe = rss_fe / df_r_fe.max(1.0);
    let sigma_e_fe = sig2_e_fe.sqrt();

    if is_fe {
        // Stata `xtregar, fe` recovers original-scale `_cons = (y_bar_grand - x_bar_grand' b) / (1 - rho)`
        // even on gapped panels, and computes `V[_cons, x] = -V_slopes * x_bar_grand` (unscaled).
        let one_minus_rho = (1.0 - rho_ar).max(1e-12);
        let xbar_act: Vec<f64> = keep_fe_s.iter().map(|&s| x_fe_bar_grand[s]).collect();
        let cons_star = y_fe_bar_grand
            - xbar_act
                .iter()
                .zip(&b_fe_slopes)
                .map(|(x, b)| x * b)
                .sum::<f64>();
        let cons_fe = cons_star / one_minus_rho;

        // VCE for `(b_fe_slopes, cons_fe)`:
        let xtx = cross(&x_fe_act, &x_fe_act, &ones_fe, n_fe, kfe, kfe);
        let xtx_inv = invert_sym(&xtx, kfe).unwrap_or_else(|| vec![0.0; kfe * kfe]);
        let v_slopes: Vec<f64> = xtx_inv.iter().map(|&v| v * sig2_e_fe).collect();

        // Build full `(b_act, v_act)` matching `act_cols = [kept slopes..., cons_col]`
        let p_out = kfe + usize::from(cons_pos.is_some());
        let mut b_act = b_fe_slopes.clone();
        let mut v_act = vec![0.0; p_out * p_out];
        for a in 0..kfe {
            for c in 0..kfe {
                v_act[a * p_out + c] = v_slopes[a * kfe + c];
            }
        }
        let mut act_cols: Vec<usize> = keep_fe_s.iter().map(|&s| kept[slope_local[s]]).collect();
        if let Some(cp) = cons_pos {
            b_act.push(cons_fe);
            act_cols.push(kept[cp]);
            let vx = mat_vec(&v_slopes, &xbar_act, kfe);
            let xvx: f64 = xbar_act.iter().zip(&vx).map(|(a, b)| a * b).sum();
            let var_cons_star = sig2_e_fe / (n_fe as f64) + xvx;
            let c_idx = kfe;
            for a in 0..kfe {
                v_act[a * p_out + c_idx] = -vx[a];
                v_act[c_idx * p_out + a] = -vx[a];
            }
            v_act[c_idx * p_out + c_idx] = var_cons_star;
        }

        // Mark omitted time-invariant columns in design spec (preserving legacy Stata `xtregar`
        // stripe names without `o.` prefix while keeping `b = 0, V = 0`).
        let kept_set: BTreeSet<usize> = act_cols.iter().copied().collect();
        for idx in 0..data.expanded.spec.n_cols() {
            if !kept_set.contains(&idx) {
                data.expanded.spec.columns[idx].is_omitted = true;
            }
        }
        let k_total = data.expanded.spec.n_cols();
        let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
        let stripes: Vec<(String, String)> = data
            .expanded
            .spec
            .columns
            .iter()
            .map(|c| c.stripe.clone())
            .collect();

        // Stata `xtregar, fe` computes panel effect `u_i = mean_{contiguous t}( (y_t - rho y_{t-1})
        // - (xb_t - rho xb_{t-1}) ) / (1 - rho)` for `predict, u` / `e`, and `e(sigma_u)` / `e(rho_fov)`
        // from the per-panel mean of original-scale residuals on FE estimation rows.
        let mut u_vals = vec![0.0; n_g];
        let mut u_orig_panels = Vec::with_capacity(n_g_fe);
        for (p_idx, idxs) in panel_fe_idx.iter().enumerate() {
            if idxs.is_empty() {
                continue;
            }
            let pg = &layout.panels[p_idx];
            let mut sum_ar = 0.0;
            let mut cnt_ar = 0usize;
            for k in 1..pg.rows.len() {
                if !is_contiguous(pg.times[k - 1], pg.times[k], layout.delta) {
                    continue;
                }
                let prev = pg.rows[k - 1];
                let curr = pg.rows[k];
                let mut xb_c = cons_fe;
                let mut xb_p = cons_fe;
                for (a, &s) in keep_fe_s.iter().enumerate() {
                    xb_c += x_full[curr * px + slope_local[s]] * b_fe_slopes[a];
                    xb_p += x_full[prev * px + slope_local[s]] * b_fe_slopes[a];
                }
                sum_ar += (y_full[curr] - rho_ar * y_full[prev]) - (xb_c - rho_ar * xb_p);
                cnt_ar += 1;
            }
            if cnt_ar > 0 {
                u_vals[p_idx] = (sum_ar / (cnt_ar as f64)) / one_minus_rho;
            } else {
                let mut xb_m = 0.0;
                for (a, &s) in keep_fe_s.iter().enumerate() {
                    xb_m += panel_x_star_bar[p_idx * k_slopes + s] * b_fe_slopes[a];
                }
                u_vals[p_idx] = (panel_y_star_bar[p_idx] - xb_m) / one_minus_rho - cons_fe;
            }
            let mut sum_res = 0.0;
            for &fi in idxs {
                let curr = fe_rows[fi];
                let mut fit = cons_fe;
                for (a, &s) in keep_fe_s.iter().enumerate() {
                    fit += x_full[curr * px + slope_local[s]] * b_fe_slopes[a];
                }
                sum_res += y_full[curr] - fit;
            }
            u_orig_panels.push(sum_res / (idxs.len() as f64));
        }
        let u_mean: f64 = u_orig_panels.iter().sum::<f64>() / (u_orig_panels.len().max(1) as f64);
        let var_u: f64 = u_orig_panels
            .iter()
            .map(|&u| (u - u_mean).powi(2))
            .sum::<f64>()
            / ((u_orig_panels.len().saturating_sub(1)).max(1) as f64);
        let sigma_u = var_u.sqrt();
        let rho_fov = var_u / (var_u + sig2_e_fe).max(1e-15);

        // Model F-test on active slopes
        let f_stat = if kfe > 0 {
            let v_inv = invert_sym(&v_slopes, kfe);
            if let Some(vi) = v_inv {
                let vb = mat_vec(&vi, &b_fe_slopes, kfe);
                let q: f64 = b_fe_slopes.iter().zip(&vb).map(|(a, b)| a * b).sum();
                (q / (kfe as f64)).max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Compute R^2_w (on AR(1)-transformed FE regression `1 - rss_fe / tss_fe_dm`),
        // and R^2_b, R^2_o on `t >= 2` estimation rows
        let tss_fe_dm: f64 = y_fe_dm.iter().map(|v| v * v).sum();
        let r2_w = if tss_fe_dm > 0.0 {
            (1.0 - rss_fe / tss_fe_dm).max(0.0)
        } else {
            0.0
        };
        let mut y_fe_orig = Vec::with_capacity(n_fe);
        let mut xb_fe_orig = Vec::with_capacity(n_fe);
        let mut y_bar_b = Vec::with_capacity(n_g_fe);
        let mut xb_bar_b = Vec::with_capacity(n_g_fe);
        for idxs in &panel_fe_idx {
            if idxs.is_empty() {
                continue;
            }
            let m = idxs.len() as f64;
            let mut ym = 0.0;
            let mut xm = 0.0;
            for &fi in idxs {
                let curr = fe_rows[fi];
                let mut v = cons_fe;
                for (a, &s) in keep_fe_s.iter().enumerate() {
                    v += x_full[curr * px + slope_local[s]] * b_fe_slopes[a];
                }
                let yv = y_full[curr];
                y_fe_orig.push(yv);
                xb_fe_orig.push(v);
                ym += yv;
                xm += v;
            }
            ym /= m;
            xm /= m;
            for _ in 0..idxs.len() {
                y_bar_b.push(ym);
                xb_bar_b.push(xm);
            }
        }
        let r2_b = pearson_r2(&y_bar_b, &xb_bar_b);
        let r2_o = pearson_r2(&y_fe_orig, &xb_fe_orig);

        let g_min_fe = panel_fe_idx
            .iter()
            .filter(|v| !v.is_empty())
            .map(Vec::len)
            .min()
            .unwrap_or(0) as f64;
        let g_max_fe = panel_fe_idx.iter().map(Vec::len).max().unwrap_or(0) as f64;
        let g_avg_fe = (n_fe as f64) / (n_g_fe.max(1) as f64);

        let mut scalars = BTreeMap::new();
        put(&mut scalars, "N", n_fe as f64);
        put(&mut scalars, "N_g", n_g_fe as f64);
        put(&mut scalars, "g_min", g_min_fe);
        put(&mut scalars, "g_avg", g_avg_fe);
        put(&mut scalars, "g_max", g_max_fe);
        put(&mut scalars, "rho_ar", rho_ar);
        put(&mut scalars, "sigma_u", sigma_u);
        put(&mut scalars, "sigma_e", sigma_e_fe);
        put(&mut scalars, "rho_fov", rho_fov);
        put(&mut scalars, "r2_w", r2_w);
        put(&mut scalars, "r2_b", r2_b);
        put(&mut scalars, "r2_o", r2_o);
        put(&mut scalars, "F", f_stat);
        put(
            &mut scalars,
            "df_m",
            (kfe + n_g_fe.saturating_sub(1)) as f64,
        );
        put(&mut scalars, "df_r", df_r_fe);
        put(&mut scalars, "rss", rss_fe);
        if rss_fe > 0.0 && n_fe > 0 {
            let nf_fe = n_fe as f64;
            put(
                &mut scalars,
                "ll",
                -0.5 * nf_fe * (1.0 + (2.0 * PI * rss_fe / nf_fe).ln()),
            );
        }
        put(&mut scalars, "rank", p_out as f64);
        put(&mut scalars, "rc", 0.0);
        if lbi_opt {
            put(&mut scalars, "LBI", lbi_val);
            put(&mut scalars, "d1", d1);
        }

        let mut macros = BTreeMap::new();
        put_macros(
            &mut macros,
            &[
                ("cmd", "xtregar"),
                ("cmdline", &format!("xtregar {}", rest.trim())),
                ("depvar", &data.depvar),
                ("predict", "xtregar_p"),
                ("title", "FE (within) regression with AR(1) disturbances"),
                ("model", "fe"),
                ("ivar", &panel_var),
                ("tvar", &time_var),
                ("rhotype", rhotype.as_stata()),
                ("properties", "b V"),
            ],
        );

        let absorbed_fe = build_panel_u_absorbed(&panel_var, &layout, &u_vals);
        let res = EstimationResult {
            cmd: "xtregar".to_string(),
            depvar: data.depvar,
            title: "FE (within) regression with AR(1) disturbances".to_string(),
            stripes,
            b: b_full,
            v: v_full,
            scalars,
            macros,
            extra_matrices: BTreeMap::new(),
            esample: data.sample.kept_mask(),
            design: data.expanded.spec,
            absorbed_fe,
            absorbed_constant_shift: 0.0,
            prediction_link: PredictionLink::Linear,
            use_t_dist: true,
            areg_sample_signature: None,
            ml_model: None,
            anova_state: None,
        };
        return res.publish_owned_with_display(session, level, display);
    }

    // ---- Baltagi-Wu (1999) Random-Effects AR(1) (`xtregar, re`, keeps ALL N obs) ----
    // Step A: Apply Baltagi-Wu Prais-Winsten `C_i` transform to `y`, `X`, and constant vector `g_i`
    let mut y_pw = vec![0.0; n];
    let mut x_pw = vec![0.0; n * px];
    let mut g_pw = vec![0.0; n];
    let s0 = (1.0 - rho_ar * rho_ar).max(1e-12).sqrt();
    for pg in &layout.panels {
        for k in 0..pg.rows.len() {
            let row = pg.rows[k];
            if k == 0 {
                y_pw[row] = s0 * y_full[row];
                g_pw[row] = s0;
                for j in 0..px {
                    x_pw[row * px + j] = s0 * x_full[row * px + j];
                }
            } else {
                let rows = [pg.rows[k - 1], row];
                let lag_scale = gaps.between(pg.times[k - 1], pg.times[k]);
                quasi_difference(y_full, 1, rows, lag_scale, &mut y_pw);
                quasi_difference(&x_full, px, rows, lag_scale, &mut x_pw);
                g_pw[row] = lag_scale[1] * (1.0 - lag_scale[0]);
            }
        }
    }

    // Step B: Estimate `sigma_e^2` and `sigma_u^2` via Baltagi-Wu (1999) Wallace-Hussain
    // variance components from pooled OLS residuals on the Prais-Winsten transformed `(y_pw, X_pw)`
    let b_ols_pw = weighted_ols(&x_pw, &y_pw, &ones_n, n, px).unwrap_or_else(|| vec![0.0; px]);
    let mut e_ols_pw = Vec::with_capacity(n);
    residuals(&y_pw, &x_pw, &b_ols_pw, &mut e_ols_pw);
    let mut g2_vec = Vec::with_capacity(n_g);
    let mut q_w = 0.0;
    let mut q_b = 0.0;
    let mut sum_g2 = 0.0;
    for pg in &layout.panels {
        let mut g2 = 0.0;
        let mut ge = 0.0;
        for &r in &pg.rows {
            let gi = g_pw[r];
            g2 += gi * gi;
            ge += gi * e_ols_pw[r];
        }
        g2_vec.push(g2);
        sum_g2 += g2;
        let g2_s = g2.max(1e-12);
        q_b += (ge * ge) / g2_s;
        for &r in &pg.rows {
            let resid_w = e_ols_pw[r] - (ge / g2_s) * g_pw[r];
            q_w += resid_w * resid_w;
        }
    }
    let sig2_e_re = q_w / ((n as f64) - (n_g as f64)).max(1.0);
    let sigma_e_re = sig2_e_re.sqrt();
    let sig2_u_re = ((q_b - (n_g as f64) * sig2_e_re) / sum_g2.max(1e-12)).max(0.0);
    let sigma_u_re = sig2_u_re.sqrt();
    let rho_fov_re = sig2_u_re / (sig2_u_re + sig2_e_re).max(1e-15);

    // Step C: Baltagi-Wu GLS quasi-demeaning along `g_i`
    let mut y_gls = vec![0.0; n];
    let mut x_gls = vec![0.0; n * px];
    for (p_idx, pg) in layout.panels.iter().enumerate() {
        let g2 = g2_vec[p_idx].max(1e-12);
        let theta_i = 1.0 - sigma_e_re / (sig2_e_re + g2 * sig2_u_re).sqrt().max(1e-12);
        let gy: f64 = pg.rows.iter().map(|&r| g_pw[r] * y_pw[r]).sum();
        let mut gx = vec![0.0; px];
        for &r in &pg.rows {
            for j in 0..px {
                gx[j] += g_pw[r] * x_pw[r * px + j];
            }
        }
        for &r in &pg.rows {
            let fac = theta_i * g_pw[r] / g2;
            y_gls[r] = y_pw[r] - fac * gy;
            for j in 0..px {
                x_gls[r * px + j] = x_pw[r * px + j] - fac * gx[j];
            }
        }
    }
    let b_re = weighted_ols(&x_gls, &y_gls, &ones_n, n, px)
        .ok_or_else(|| SessionError::runtime(498, "xtregar: GLS design is singular"))?;
    let mut rss_gls = 0.0;
    for i in 0..n {
        let mut fit = 0.0;
        for j in 0..px {
            fit += x_gls[i * px + j] * b_re[j];
        }
        let r = y_gls[i] - fit;
        rss_gls += r * r;
    }
    let s2_gls = rss_gls / ((n as f64) - (px as f64)).max(1.0);
    let xtx_gls = cross(&x_gls, &x_gls, &ones_n, n, px, px);
    let v_re: Vec<f64> = invert_sym(&xtx_gls, px)
        .ok_or_else(|| SessionError::runtime(498, "xtregar: GLS matrix is singular"))?
        .into_iter()
        .map(|v| v * s2_gls)
        .collect();

    // Panel effects for `xtregar, re` `predict, u`: mean over `t >= 2` of `(r_t - rho*r_{t-1}) / (1 - rho)`
    let mut xb_orig = vec![0.0; n];
    for i in 0..n {
        let mut v = 0.0;
        for j in 0..px {
            v += x_full[i * px + j] * b_re[j];
        }
        xb_orig[i] = v;
    }
    let mut u_vals = vec![0.0; n_g];
    let one_m_rho = (1.0 - rho_ar).max(1e-12);
    for (p_idx, pg) in layout.panels.iter().enumerate() {
        let mut sum_dr = 0.0;
        let mut cnt = 0usize;
        for k in 1..pg.rows.len() {
            if is_contiguous(pg.times[k - 1], pg.times[k], layout.delta) {
                let curr = pg.rows[k];
                let prev = pg.rows[k - 1];
                let rc = y_full[curr] - xb_orig[curr];
                let rp = y_full[prev] - xb_orig[prev];
                sum_dr += (rc - rho_ar * rp) / one_m_rho;
                cnt += 1;
            }
        }
        u_vals[p_idx] = if cnt > 0 { sum_dr / (cnt as f64) } else { 0.0 };
    }

    let k_total = data.expanded.spec.n_cols();
    let (b_full, v_full) = embed(&b_re, &v_re, &kept, k_total);
    let stripes: Vec<(String, String)> = data
        .expanded
        .spec
        .columns
        .iter()
        .map(|c| c.stripe.clone())
        .collect();
    let non_cons: Vec<usize> = kept
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                data.expanded.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, _df_m, _p_val) = wald_model_test(&b_full, &v_full, k_total, &non_cons, px, None);
    let (r2_w, r2_b, r2_o) = panel_r2_wbo(&layout, y_full, &xb_orig);

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n as f64);
    put(&mut scalars, "N_g", n_g as f64);
    put(&mut scalars, "g_min", layout.g_min);
    put(&mut scalars, "g_avg", layout.g_avg);
    put(&mut scalars, "g_max", layout.g_max);
    put(&mut scalars, "rho_ar", rho_ar);
    put(&mut scalars, "sigma_u", sigma_u_re);
    put(&mut scalars, "sigma_e", sigma_e_re);
    put(&mut scalars, "rho_fov", rho_fov_re);
    put(&mut scalars, "r2_w", r2_w);
    put(&mut scalars, "r2_b", r2_b);
    put(&mut scalars, "r2_o", r2_o);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "df_m", px as f64);
    put(&mut scalars, "rank", px as f64);
    put(&mut scalars, "rc", 0.0);
    if lbi_opt {
        put(&mut scalars, "LBI", lbi_val);
        put(&mut scalars, "d1", d1);
    }

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "xtregar"),
            ("cmdline", &format!("xtregar {}", rest.trim())),
            ("depvar", &data.depvar),
            ("predict", "xtregar_p"),
            ("title", "RE GLS regression with AR(1) disturbances"),
            ("model", "re"),
            ("ivar", &panel_var),
            ("tvar", &time_var),
            ("rhotype", rhotype.as_stata()),
            ("chi2type", "Wald"),
            ("properties", "b V"),
        ],
    );

    let absorbed_fe = build_panel_u_absorbed(&panel_var, &layout, &u_vals);
    let res = EstimationResult {
        cmd: "xtregar".to_string(),
        depvar: data.depvar,
        title: "RE GLS regression with AR(1) disturbances".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: data.sample.kept_mask(),
        design: data.expanded.spec,
        absorbed_fe,
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)
}

// =============================================================================================
// 7. `xtivreg` — Panel Instrumental-Variables Estimators (`fe`, `re`/G2SLS, `ec2sls`, `be`, `fd`)
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XtIvModel {
    Fe,
    Re,
    Ec2sls,
    Be,
    Fd,
}

/// Compute column-wise RMS scaling factors (`1.0` for zero/near-zero columns) for equilibration.
fn col_rms_scales(mat: &[f64], n: usize, p: usize) -> Vec<f64> {
    let mut scales = vec![1.0; p];
    if n == 0 {
        return scales;
    }
    let nf = n as f64;
    let mut sums = vec![0.0; p];
    for row in mat[..n * p].chunks_exact(p.max(1)) {
        sums.iter_mut().zip(row).for_each(|(ss, v)| *ss += v * v);
    }
    for (scale, ss) in scales.iter_mut().zip(sums) {
        let rms = (ss / nf).sqrt();
        if rms.is_finite() && rms > 1e-15 {
            *scale = rms;
        }
    }
    scales
}

/// Apply column scaling `mat_s[i, j] = mat[i, j] / scales[j]`.
fn scale_cols(mat: &[f64], scales: &[f64], n: usize, p: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * p];
    for i in 0..n {
        for j in 0..p {
            out[i * p + j] = mat[i * p + j] / scales[j];
        }
    }
    out
}

/// Equilibrate an `n x p` matrix `mat` by optionally projecting columns `0..p-1` orthogonally
/// onto the intercept column `p-1` (`1.0` for FE/BE/FD, `1 - theta_i` for RE/EC2SLS) and then
/// normalizing each column by its RMS norm. Returns `(mat_scaled, scales, alphas)` where for each
/// `j < p - 1`: `mat[:, j] = scales[j] * mat_scaled[:, j] + alphas[j] * mat[:, p - 1]`.
fn equilibrate_2sls_mat(
    mat: &[f64],
    n: usize,
    p: usize,
    has_const: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if !has_const || p <= 1 || n == 0 {
        let s = col_rms_scales(mat, n, p);
        let ms = scale_cols(mat, &s, n, p);
        return (ms, s, vec![0.0; p]);
    }
    let nf = n.max(1) as f64;
    let c_idx = p - 1;
    let mut c_ss = 0.0;
    for i in 0..n {
        let ci = mat[i * p + c_idx];
        c_ss += ci * ci;
    }
    let sc = (c_ss / nf).sqrt();
    if !c_ss.is_finite() || c_ss <= 1e-30 || !sc.is_finite() || sc <= 1e-30 {
        let s = col_rms_scales(mat, n, p);
        let ms = scale_cols(mat, &s, n, p);
        return (ms, s, vec![0.0; p]);
    }
    // All columns at once, row by row.
    let rows = || mat[..n * p].chunks_exact(p);
    let mut alphas = vec![0.0; p];
    for row in rows() {
        let c = row[c_idx];
        let dots = alphas[..c_idx].iter_mut().zip(row);
        dots.for_each(|(dot, v)| *dot += c * v);
    }
    alphas.iter_mut().for_each(|dot| *dot /= c_ss);
    let mut out = vec![0.0; n * p];
    let mut r_ss = vec![0.0; c_idx];
    for (row, out) in rows().zip(out.chunks_exact_mut(p)) {
        let c = row[c_idx];
        let cells = out.iter_mut().zip(row.iter().zip(&alphas));
        for ((out, (v, alpha)), r_ss) in cells.zip(&mut r_ss) {
            let r = v - alpha * c;
            *out = r;
            *r_ss += r * r;
        }
        out[c_idx] = c;
    }
    let raw_scales = col_rms_scales(mat, n, p);
    let mut scales = vec![sc; p];
    let mut dependent = vec![false; p];
    for (j, r_ss) in r_ss.iter().enumerate() {
        let r_rms = (r_ss / nf).sqrt();
        if r_rms.is_finite() && r_rms > 1e-12 * raw_scales[j].max(1e-30) {
            scales[j] = r_rms;
        } else {
            // Column is linearly dependent on the intercept column; zero it cleanly in `out`.
            scales[j] = 1.0;
            dependent[j] = true;
        }
    }
    for out in out.chunks_exact_mut(p) {
        for ((out, scale), zero) in out.iter_mut().zip(&scales).zip(&dependent) {
            *out = if *zero { 0.0 } else { *out / scale };
        }
    }
    (out, scales, alphas)
}

/// Standard 2SLS solver `(b, bread = (X_hat' X_hat)^{-1}, resids, rss)` using projection onto `Z`,
/// centering/projecting non-constant columns against the intercept column (when `has_const`) and
/// equilibrating before eigendecomposition so near-constant covariates (e.g. `year` on almost-
/// balanced panels) remain full-precision while truly collinear instruments are dropped.
fn solve_2sls(
    x: &[f64],
    z: &[f64],
    y: &[f64],
    n: usize,
    px: usize,
    pz: usize,
    has_const: bool,
) -> Result<TwoSlsResult, SessionError> {
    if pz < px {
        return Err(SessionError::runtime(
            481,
            "equation not identified; must have at least as many instruments not in the regression as there are instrumented variables",
        ));
    }
    let (x_s, sx, ax) = equilibrate_2sls_mat(x, n, px, has_const);
    let (z_s, _sz, _az) = equilibrate_2sls_mat(z, n, pz, has_const);

    // When `X` and `Z` share the exact same intercept column `c`, also project `y` onto `c` so
    // large outcome means cannot cause floating-point cancellation in `Z' y`.
    let shared_const = has_const
        && px > 0
        && pz > 0
        && n > 0
        && (0..n).all(|i| (x[i * px + (px - 1)] - z[i * pz + (pz - 1)]).abs() <= 1e-14);
    let (y_work, alpha_y) = if shared_const {
        let mut c_ss = 0.0;
        let mut cy = 0.0;
        for i in 0..n {
            let ci = x[i * px + (px - 1)];
            c_ss += ci * ci;
            cy += ci * y[i];
        }
        if c_ss > 1e-30 {
            let ay = cy / c_ss;
            let yw: Vec<f64> = (0..n).map(|i| y[i] - ay * x[i * px + (px - 1)]).collect();
            (yw, ay)
        } else {
            (y.to_vec(), 0.0)
        }
    } else {
        (y.to_vec(), 0.0)
    };

    let ones = vec![1.0; n];
    let ztz = cross(&z_s, &z_s, &ones, n, pz, pz);
    let (ztz_inv, z_rank) = sym_pinv_eigen(&ztz, pz);
    if z_rank < px {
        return Err(SessionError::runtime(
            481,
            "equation not identified; instrument matrix is rank-deficient",
        ));
    }
    let ztx = cross(&z_s, &x_s, &ones, n, pz, px);
    let zty = cross_vec(&z_s, &y_work, &ones, n, pz);
    let a = matmul(&ztz_inv, &ztx, pz, pz, px); // (Z_s' Z_s)^+ Z_s' X_s  (pz x px)
    let mut xhx = vec![0.0; px * px];
    for r in 0..pz {
        for i in 0..px {
            let z_ri = ztx[r * px + i];
            for j in 0..px {
                xhx[i * px + j] += z_ri * a[r * px + j];
            }
        }
    }
    symmetrize(&mut xhx, px);
    let bread_s = invert_sym(&xhx, px)
        .ok_or_else(|| SessionError::runtime(481, "xtivreg: 2SLS system is singular"))?;
    let a_zty = mat_vec(&ztz_inv, &zty, pz);
    let mut rhs = vec![0.0; px];
    for r in 0..pz {
        for i in 0..px {
            rhs[i] += ztx[r * px + i] * a_zty[r];
        }
    }
    let b_s = mat_vec(&bread_s, &rhs, px);

    // Map `(b_s, bread_s)` back to original `X` coordinates: `b = T_x b_s + alpha_y e_{px-1}`,
    // `bread = T_x bread_s T_x'`, where `T_x[j, j] = 1/sx[j]` and `T_x[px-1, j] = -ax[j]/sx[j]`.
    let mut b = vec![0.0; px];
    for j in 0..px {
        b[j] = b_s[j] / sx[j];
    }
    if has_const && px > 0 {
        let mut adj = 0.0;
        for j in 0..(px - 1) {
            adj += ax[j] * b[j];
        }
        b[px - 1] += alpha_y - adj;
    }
    let mut t_x = vec![0.0; px * px];
    for j in 0..px {
        t_x[j * px + j] = 1.0 / sx[j];
    }
    if has_const && px > 1 {
        for j in 0..(px - 1) {
            t_x[(px - 1) * px + j] = -ax[j] / sx[j];
        }
    }
    let tb = matmul(&t_x, &bread_s, px, px, px);
    let mut bread = vec![0.0; px * px];
    for i in 0..px {
        for j in i..px {
            let mut acc = 0.0;
            for k in 0..px {
                acc += tb[i * px + k] * t_x[j * px + k];
            }
            bread[i * px + j] = acc;
            bread[j * px + i] = acc;
        }
    }
    symmetrize(&mut bread, px);
    let mut resids = vec![0.0; n];
    let mut rss = 0.0;
    for i in 0..n {
        let mut fit = 0.0;
        for j in 0..px {
            fit += x[i * px + j] * b[j];
        }
        let r = y[i] - fit;
        resids[i] = r;
        rss += r * r;
    }
    Ok((b, bread, resids, rss))
}

/// Cluster-robust 2SLS sandwich covariance `scale * B * (sum_g (X_hat_g' e_g)(X_hat_g' e_g)') * B`
/// where `X_hat = Z (Z'Z)^+ Z' X` and `B = (X_hat' X)^{-1}`, equilibrated on `Z` for scale invariance.
#[allow(clippy::too_many_arguments)]
fn solve_2sls_cluster_vce(
    x: &[f64],
    z: &[f64],
    resids: &[f64],
    bread: &[f64],
    n: usize,
    px: usize,
    pz: usize,
    cids: &[usize],
    n_clust: usize,
    scale: f64,
    has_const: bool,
) -> Vec<f64> {
    let (z_s, _sz, _az) = equilibrate_2sls_mat(z, n, pz, has_const);
    let ones = vec![1.0; n];
    let ztz = cross(&z_s, &z_s, &ones, n, pz, pz);
    let (ztz_inv, _) = sym_pinv_eigen(&ztz, pz);
    let ztx = cross(&z_s, x, &ones, n, pz, px);
    let a = matmul(&ztz_inv, &ztx, pz, pz, px); // (pz x px)
    let mut z_e_cl = vec![0.0; n_clust * pz];
    for i in 0..n {
        let g = cids[i];
        let ei = resids[i];
        let zrow = &z_s[i * pz..(i + 1) * pz];
        let dst = &mut z_e_cl[g * pz..(g + 1) * pz];
        for r in 0..pz {
            dst[r] += zrow[r] * ei;
        }
    }
    let mut meat = vec![0.0; px * px];
    let mut sg = vec![0.0; px];
    for g in 0..n_clust {
        sg.fill(0.0);
        let ze = &z_e_cl[g * pz..(g + 1) * pz];
        for r in 0..pz {
            let zr = ze[r];
            for j in 0..px {
                sg[j] += a[r * px + j] * zr;
            }
        }
        for i in 0..px {
            let si = sg[i];
            for j in i..px {
                meat[i * px + j] += si * sg[j];
            }
        }
    }
    for i in 0..px {
        for j in 0..i {
            meat[i * px + j] = meat[j * px + i];
        }
    }
    let bm = matmul(bread, &meat, px, px, px);
    let mut v = matmul(&bm, bread, px, px, px);
    for val in &mut v {
        *val *= scale;
    }
    symmetrize(&mut v, px);
    v
}

/// Screen columns of an `n x k` matrix (with optional priority intercept `has_const`) for
/// zero variation and linear collinearity via Gram-Schmidt, returning surviving column indices.
fn screen_matrix_cols(
    mat: &[f64],
    ref_mat: &[f64],
    n: usize,
    k: usize,
    has_const: bool,
) -> Vec<usize> {
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let mut scales = vec![0.0; k];
    for row in ref_mat[..n * k].chunks_exact(k) {
        scales.iter_mut().zip(row).for_each(|(ss, v)| *ss += v * v);
    }
    for scale in &mut scales {
        *scale = (*scale / (n as f64)).sqrt().max(1.0);
    }
    let mut orig_ss = vec![0.0; k];
    for row in mat[..n * k].chunks_exact(k) {
        for ((ss, v), scale) in orig_ss.iter_mut().zip(row).zip(&scales) {
            let v = v / scale;
            *ss += v * v;
        }
    }
    let varies = |j: usize| orig_ss[j] > 1e-22 * (n as f64);
    let least = |j: usize| 1e-18 * orig_ss[j].max((n as f64) * 1e-18);
    let shares: Vec<f64> = (0..k).map(|j| least(j) / orig_ss[j]).collect();
    let quick = if k >= 8 {
        screen_by_products(mat, n, k, has_const, varies, &shares)
    } else {
        None
    };
    quick.unwrap_or_else(|| screen_by_residuals(mat, &scales, n, has_const, varies, least))
}

/// The columns of `mat` divided by `scales` that vary, and of which the Gram-Schmidt process leaves
/// a larger sum of squares than `least(j)`, given those before them.
fn screen_by_residuals(
    mat: &[f64],
    scales: &[f64],
    n: usize,
    has_const: bool,
    varies: impl Fn(usize) -> bool,
    least: impl Fn(usize) -> f64,
) -> Vec<usize> {
    let k = scales.len();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    if has_const {
        let norm = (n as f64).sqrt();
        basis.push(vec![1.0 / norm; n]);
    }
    let mut kept = Vec::new();
    for j in (0..k).filter(|&j| varies(j)) {
        let mut col: Vec<f64> = (0..n).map(|i| mat[i * k + j] / scales[j]).collect();
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = col.iter().zip(b.iter()).map(|(a, c)| a * c).sum();
                for (dst, &bv) in col.iter_mut().zip(b.iter()) {
                    *dst -= dot * bv;
                }
            }
        }
        let rem_ss: f64 = col.iter().map(|v| v * v).sum();
        if rem_ss > least(j) {
            let norm = rem_ss.sqrt();
            for v in &mut col {
                *v /= norm;
            }
            basis.push(col);
            kept.push(j);
        }
    }
    kept
}

/// What [`screen_by_residuals`] keeps, from the cross products of the columns, which take a small
/// part of its time. A column stays if its sum of squares given those
/// before it is more than `shares[j]` of its own one. `None` where that is so close that the
/// rounding of either way could decide.
fn screen_by_products(
    mat: &[f64],
    n: usize,
    k: usize,
    has_const: bool,
    varies: impl Fn(usize) -> bool,
    shares: &[f64],
) -> Option<Vec<usize>> {
    let rows = DesignRows::of(&mat[..n * k], n, k, 1);
    let products = rows.xtx_by_rows(&vec![1.0; n]);
    let mut sums = vec![0.0; k];
    if has_const {
        (0..n).for_each(|i| rows.add_row(i, 1.0, 1.0, &mut sums));
    }
    // The constant is column `k`. All columns are measured in units of their length.
    let length = |j: usize| {
        if j == k {
            n as f64
        } else {
            products[j * k + j]
        }
        .sqrt()
    };
    let lengths: Vec<f64> = (0..=k).map(length).collect();
    let measured = |j: usize| lengths[j] > 0.0 && lengths[j].is_finite();
    if !(0..k).filter(|&j| varies(j)).all(measured) {
        return None;
    }
    let product = |j: usize, i: usize| {
        let sum = if i == k { sums[j] } else { products[j * k + i] };
        sum / lengths[j] / lengths[i]
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    // The columns kept, and the rows of the Cholesky factor of their products.
    let mut kept: Vec<usize> = Vec::new();
    let mut factor: Vec<Vec<f64>> = Vec::new();
    if has_const {
        kept.push(k);
        factor.push(vec![1.0]);
    }
    // `L' b = row`
    let backward = |factor: &[Vec<f64>], row: &[f64]| {
        let mut b = row.to_vec();
        for (at, known) in factor.iter().enumerate().rev() {
            b[at] /= known[at];
            let of_this = b[at];
            for (b, l) in b.iter_mut().zip(&known[..at]) {
                *b -= l * of_this;
            }
        }
        b
    };
    for j in (0..k).filter(|&j| varies(j)) {
        let forward = |factor: &[Vec<f64>], right: &dyn Fn(usize) -> f64| {
            let mut row = Vec::with_capacity(factor.len() + 1);
            for (at, known) in factor.iter().enumerate() {
                let left = right(at) - dot(&row, known);
                row.push(left / known[at]);
            }
            row
        };
        let mut row = forward(&factor, &|at| product(j, kept[at]));
        let left = 1.0 - dot(&row, &row);
        // The coefficients of the regression on the columns kept. Rounding moves each column by a
        // tiny share of its length, and what is left of this one by as much times these.
        let mut b = backward(&factor, &row);
        let reach_of = |b: &[f64]| 1.0 + b.iter().map(|b| b.abs()).sum::<f64>();
        let rounding = |reach: f64| 16.0 * (k + 16) as f64 * f64::EPSILON * reach;
        let reach = reach_of(&b);
        let doubt = (rounding(reach) + n as f64 * f64::EPSILON * reach) * reach;
        if left - doubt > shares[j] {
            row.push(left.sqrt());
            factor.push(row);
            kept.push(j);
            continue;
        }
        if !doubt.is_finite() {
            return None;
        }
        // Nothing is left but rounding, or the column is close to the limit: the residuals of the
        // regression bound what is left more sharply.
        let mut more = 2;
        loop {
            let mut full = vec![0.0; k];
            let mut constant = vec![0.0; n];
            for (&i, b) in kept.iter().zip(&b) {
                if i == k {
                    constant.fill(-b / lengths[k]);
                } else {
                    full[i] = -b / lengths[i];
                }
            }
            full[j] = 1.0 / lengths[j];
            let rest = rows.all_dots_from(&constant, &full);
            let left = rest.iter().map(|r| r * r).sum::<f64>().sqrt();
            let most = left + rounding(reach_of(&b));
            if most * most <= shares[j] {
                break;
            }
            if more == 0 || most.is_nan() {
                return None;
            }
            more -= 1;
            let mut along = vec![0.0; k];
            for (i, &r) in rest.iter().enumerate() {
                rows.add_row(i, r, 1.0, &mut along);
            }
            let total: f64 = rest.iter().sum();
            let right = |at: usize| match kept[at] {
                i if i == k => total / lengths[k],
                i => along[i] / lengths[i],
            };
            let correction = backward(&factor, &forward(&factor, &right));
            b.iter_mut().zip(&correction).for_each(|(b, c)| *b += c);
        }
    }
    kept.retain(|&j| j < k);
    Some(kept)
}

/// Parse `depvar [exog] (endog = excl_iv)` syntax for `xtivreg`, properly handling nested
/// parentheses from time-series/factor numlists such as `L(0/1).x` or `ib(first).g`.
fn parse_xtivreg_syntax(body: &str) -> Result<(String, String, String, String), SessionError> {
    let bytes = body.as_bytes();
    let mut depth = 0usize;
    let mut group_start: Option<usize> = None;
    let mut eq_pos_in_group: Option<usize> = None;
    let mut found: Option<(usize, usize, usize)> = None;

    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => {
                if depth == 0 {
                    group_start = Some(i);
                    eq_pos_in_group = None;
                }
                depth += 1;
            }
            b')' => {
                if depth == 0 {
                    return Err(SessionError::syntax("unmatched parenthesis in xtivreg"));
                }
                depth -= 1;
                if depth == 0
                    && let Some(start) = group_start.take()
                    && let Some(eq_i) = eq_pos_in_group.take()
                {
                    if found.is_some() {
                        return Err(SessionError::syntax(
                            "xtivreg accepts only one (varlist2 = varlist_iv) clause",
                        ));
                    }
                    found = Some((start, eq_i, i));
                }
            }
            b'=' if depth == 1 && eq_pos_in_group.is_none() => {
                eq_pos_in_group = Some(i);
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(SessionError::syntax("unmatched parenthesis in xtivreg"));
    }
    let Some((open, eq_i, close)) = found else {
        return Err(SessionError::syntax(
            "xtivreg requires (varlist2 = varlist_iv)",
        ));
    };

    let before = body[..open].trim();
    let endog_raw = body[open + 1..eq_i].trim();
    let excl_raw = body[eq_i + 1..close].trim();
    let after = body[close + 1..].trim();

    let (dep_raw, exog_before) = match before.split_once(char::is_whitespace) {
        Some((d, r)) => (d.trim(), r.trim()),
        None => (before, ""),
    };
    if dep_raw.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let exog_raw = match (exog_before.is_empty(), after.is_empty()) {
        (true, true) => String::new(),
        (false, true) => exog_before.to_string(),
        (true, false) => after.to_string(),
        (false, false) => format!("{exog_before} {after}"),
    };
    Ok((
        dep_raw.to_string(),
        exog_raw,
        endog_raw.to_string(),
        excl_raw.to_string(),
    ))
}

/// Execute `xtivreg depvar [varlist1] (varlist2 = varlist_iv) [if] [in], [fe | re | ec2sls | be | fd | small | nosa | first | vce()]`.
pub fn exec_xtivreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_xtivreg_inner(session, rest))
}

#[allow(clippy::too_many_lines)]
fn exec_xtivreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut model: Option<XtIvModel> = None;
    let mut small = false;
    let mut nosa = false;
    let mut noconstant = false;
    let mut regress_opt = false;
    let mut i_override: Option<String> = None;
    let mut vce_builder = VceOptionBuilder::<String, String>::default();
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    let mut set_m = |m: XtIvModel| -> Result<(), SessionError> {
        match (model, m) {
            (None, new_m) => {
                model = Some(new_m);
                Ok(())
            }
            // Documented Stata syntax `xtivreg ..., re ec2sls` (or `ec2sls re`)
            (Some(XtIvModel::Re), XtIvModel::Ec2sls) | (Some(XtIvModel::Ec2sls), XtIvModel::Re) => {
                model = Some(XtIvModel::Ec2sls);
                Ok(())
            }
            _ => Err(SessionError::runtime(
                198,
                "only one of fe, re, ec2sls, be, or fd may be specified",
            )),
        }
    };

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "fe" && arg.is_none() {
            set_m(XtIvModel::Fe)?;
        } else if lower == "re" && arg.is_none() {
            set_m(XtIvModel::Re)?;
        } else if lower == "ec2sls" && arg.is_none() {
            set_m(XtIvModel::Ec2sls)?;
        } else if lower == "be" && arg.is_none() {
            set_m(XtIvModel::Be)?;
        } else if lower == "fd" && arg.is_none() {
            set_m(XtIvModel::Fd)?;
        } else if lower == "small" && arg.is_none() {
            small = true;
        } else if lower == "nosa" && arg.is_none() {
            nosa = true;
        } else if lower == "regress" && arg.is_none() {
            regress_opt = true;
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            noconstant = true;
        } else if lower == "i" && arg.is_some() {
            i_override = arg.clone();
        } else if lower == "vce" {
            let a = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            vce_builder.set_vce(a.to_string())?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?
                .trim();
            vce_builder.set_cluster(resolve_single_var(session, c))?;
        } else if abbrev(&lower, "technique", 4) {
            return Err(SessionError::runtime(198, "option technique() not allowed"));
        } else if lower == "first" || is_ignorable_ml_option(&lower) {
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if try_replay_xt(session, "xtivreg", None, main_raw, level, display)? {
        return Ok(());
    }

    let model = model.unwrap_or(XtIvModel::Re);
    if noconstant && model != XtIvModel::Fd {
        return Err(SessionError::runtime(198, "option noconstant not allowed"));
    }
    let panel_var = require_panel_var(session, i_override.as_deref())?;
    let time_var_opt = session.dataset().ts_var().map(str::to_string);
    if model == XtIvModel::Fd && time_var_opt.is_none() {
        return Err(SessionError::runtime(
            459,
            "time variable not set; use xtset varname timevar",
        ));
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum XtIvVce {
        Conventional,
        Robust,
        Cluster(String),
    }

    let raw_vce = vce_builder.finish(|| "robust".to_string(), |c| format!("cluster {c}"));
    let iv_vce = if let Some(ref vs) = raw_vce {
        let trimmed = vs.trim();
        let mut parts = trimmed.split_whitespace();
        let first = parts.next().unwrap_or("").to_ascii_lowercase();
        let second = parts.next();
        if abbrev(&first, "conventional", 4) && second.is_none() {
            XtIvVce::Conventional
        } else if abbrev(&first, "robust", 1) && second.is_none() {
            XtIvVce::Robust
        } else if abbrev(&first, "cluster", 2) {
            let Some(cv) = second else {
                return Err(SessionError::syntax("vce(cluster) requires a variable"));
            };
            if parts.next().is_some() {
                return Err(SessionError::runtime(198, format!("vce({vs}) not allowed")));
            }
            XtIvVce::Cluster(resolve_single_var(session, cv))
        } else {
            return Err(SessionError::not_implemented(format!("xtivreg vce({vs})")));
        }
    } else {
        XtIvVce::Conventional
    };

    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    if weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (spec_raw, if_expr, in_range) = extract_if_in(&body)?;
    let (dep_raw, exog_raw, endog_raw, excl_raw) = parse_xtivreg_syntax(&spec_raw)?;
    let depvar = resolve_single_var(session, &dep_raw);

    let exog_exp = expand_plain_wildcards(session.dataset(), &exog_raw)?;
    let endog_exp = expand_plain_wildcards(session.dataset(), &endog_raw)?;
    let excl_exp = expand_plain_wildcards(session.dataset(), &excl_raw)?;
    let parsed_exog = parse_factor_varlist(&exog_exp)?;
    let parsed_endog = parse_factor_varlist(&endog_exp)?;
    let parsed_excl = parse_factor_varlist(&excl_exp)?;

    let mut req_num = vec![depvar.clone()];
    req_num.extend(parsed_exog.referenced_variables());
    req_num.extend(parsed_endog.referenced_variables());
    req_num.extend(parsed_excl.referenced_variables());
    if let Some(ref tv) = time_var_opt {
        req_num.push(tv.clone());
    }
    materialize_ts_columns(session, &req_num)?;
    let mut req_any = vec![panel_var.clone()];
    if let XtIvVce::Cluster(ref cv) = iv_vce {
        req_any.push(cv.clone());
    }
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: req_num,
            required_any_type_vars: req_any,
            weight: None,
        },
    )?;

    let n = sample.n_kept();
    let layout = build_panel_layout(session, &panel_var, time_var_opt.as_deref(), &sample)?;
    let y = extract_numeric_vec(session.dataset(), &depvar, sample.kept_rows())?;
    let all_rows: Vec<usize> = (0..n).collect();
    let ones_n = vec![1.0; n];

    // Expand endogenous FIRST, then included exogenous, then excluded instruments
    let mut exp_end = expand_design_matrix(session.dataset(), &sample, &parsed_endog, "", false)?;
    let mut exp_exog = expand_design_matrix(session.dataset(), &sample, &parsed_exog, "", false)?;
    let mut exp_excl = expand_design_matrix(session.dataset(), &sample, &parsed_excl, "", false)?;

    let kept_end = screen_collinear(&mut exp_end, &all_rows, &ones_n, false);
    let kept_exog = screen_collinear(&mut exp_exog, &all_rows, &ones_n, false);
    let kept_excl = screen_collinear(&mut exp_excl, &all_rows, &ones_n, false);

    let k_end = kept_end.len();
    let k_exog = kept_exog.len();
    let k_excl = kept_excl.len();
    let k_slopes = k_end + k_exog;

    let x_end = gather_x(&exp_end, &all_rows, &kept_end);
    let x_exog = gather_x(&exp_exog, &all_rows, &kept_exog);
    let z_excl = gather_x(&exp_excl, &all_rows, &kept_excl);

    // Combined regressor matrix `X_sl = [X_end, X_exog]` (`n x k_slopes`) and `Z_sl`.
    // When `regress` is specified, treat endogenous covariates as exogenous (`Z_sl = X_sl`).
    let mut x_sl = vec![0.0; n * k_slopes];
    for i in 0..n {
        for j in 0..k_end {
            x_sl[i * k_slopes + j] = x_end[i * k_end + j];
        }
        for j in 0..k_exog {
            x_sl[i * k_slopes + k_end + j] = x_exog[i * k_exog + j];
        }
    }
    let (k_z, z_sl) = if regress_opt {
        (k_slopes, x_sl.clone())
    } else {
        let kz = k_exog + k_excl;
        let mut zs = vec![0.0; n * kz];
        for i in 0..n {
            for j in 0..k_exog {
                zs[i * kz + j] = x_exog[i * k_exog + j];
            }
            for j in 0..k_excl {
                zs[i * kz + k_exog + j] = z_excl[i * k_excl + j];
            }
        }
        (kz, zs)
    };

    let n_g = layout.n_g;
    let include_const = !noconstant;

    // ---- FD (First-Differenced 2SLS) ----
    if model == XtIvModel::Fd {
        let mut dy = Vec::new();
        let mut dx_sl = Vec::new();
        let mut dz_sl = Vec::new();
        let mut esample_fd = vec![false; session.dataset().n_obs()];
        let mut n_g_fd = 0usize;
        let mut g_counts_fd = Vec::new();
        let mut fd_panel_rows: Vec<Vec<usize>> = Vec::with_capacity(layout.panels.len());
        let mut fd_sample_rows: Vec<usize> = Vec::new();
        let mut fd_panel_cids: Vec<usize> = Vec::new();
        for pg in &layout.panels {
            let mut rows_p = Vec::new();
            for k in 1..pg.rows.len() {
                if !is_contiguous(pg.times[k - 1], pg.times[k], layout.delta) {
                    continue;
                }
                let prev = pg.rows[k - 1];
                let curr = pg.rows[k];
                esample_fd[sample.kept_rows()[curr]] = true;
                rows_p.push(curr);
                fd_sample_rows.push(curr);
                fd_panel_cids.push(n_g_fd);
                dy.push(y[curr] - y[prev]);
                for j in 0..k_slopes {
                    dx_sl.push(x_sl[curr * k_slopes + j] - x_sl[prev * k_slopes + j]);
                }
                for j in 0..k_z {
                    dz_sl.push(z_sl[curr * k_z + j] - z_sl[prev * k_z + j]);
                }
            }
            if !rows_p.is_empty() {
                n_g_fd += 1;
                g_counts_fd.push(rows_p.len());
                fd_panel_rows.push(rows_p);
            }
        }
        let n_fd = dy.len();
        // Reference levels on FD rows for scale-relative collinearity screening (`D.xti = 0`, `D.year = 1`)
        let mut ref_x_fd = Vec::with_capacity(n_fd * k_slopes);
        let mut ref_z_fd = Vec::with_capacity(n_fd * k_z);
        for &curr in &fd_sample_rows {
            ref_x_fd.extend_from_slice(&x_sl[curr * k_slopes..(curr + 1) * k_slopes]);
            ref_z_fd.extend_from_slice(&z_sl[curr * k_z..(curr + 1) * k_z]);
        }
        let keep_x_fd = screen_matrix_cols(&dx_sl, &ref_x_fd, n_fd, k_slopes, include_const);
        let keep_z_fd = screen_matrix_cols(&dz_sl, &ref_z_fd, n_fd, k_z, include_const);
        let k_sl_fd = keep_x_fd.len();
        let k_z_fd = keep_z_fd.len();
        let px_fd = k_sl_fd + usize::from(include_const);
        let pz_fd = k_z_fd + usize::from(include_const);
        let mut x_fd = vec![0.0; n_fd * px_fd];
        let mut z_fd = vec![0.0; n_fd * pz_fd];
        for i in 0..n_fd {
            for (a, &j) in keep_x_fd.iter().enumerate() {
                x_fd[i * px_fd + a] = dx_sl[i * k_slopes + j];
            }
            for (a, &j) in keep_z_fd.iter().enumerate() {
                z_fd[i * pz_fd + a] = dz_sl[i * k_z + j];
            }
            if include_const {
                x_fd[i * px_fd + k_sl_fd] = 1.0;
                z_fd[i * pz_fd + k_z_fd] = 1.0;
            }
        }
        let (b_fd_act, bread, res_fd, rss) =
            solve_2sls(&x_fd, &z_fd, &dy, n_fd, px_fd, pz_fd, include_const)?;
        let df_r_conv = ((n_fd as f64) - (px_fd as f64)).max(1.0);
        let s2 = rss / df_r_conv;
        let (v_fd_act, fd_n_clust, fd_clustvar, df_r) = match &iv_vce {
            XtIvVce::Conventional => (
                bread.iter().map(|&v| v * s2).collect(),
                None,
                None,
                df_r_conv,
            ),
            XtIvVce::Robust => {
                let g = n_g_fd.max(1);
                let scale = ((n_fd.saturating_sub(1) as f64) / df_r_conv)
                    * ((g as f64) / ((g - 1).max(1) as f64));
                let v = solve_2sls_cluster_vce(
                    &x_fd,
                    &z_fd,
                    &res_fd,
                    &bread,
                    n_fd,
                    px_fd,
                    pz_fd,
                    &fd_panel_cids,
                    g,
                    scale,
                    include_const,
                );
                (
                    v,
                    Some(g),
                    Some(panel_var.clone()),
                    (g.saturating_sub(1)).max(1) as f64,
                )
            }
            XtIvVce::Cluster(cv) => {
                let (cids, n_cl) = cluster_groups(session, cv, &sample, &fd_sample_rows)?;
                // Panels must be nested within clusters in `xtivreg, fd`
                let mut seen_panel_cluster: Vec<Option<usize>> = vec![None; n_g_fd];
                for (&p_id, &cid) in fd_panel_cids.iter().zip(&cids) {
                    if let Some(prev) = seen_panel_cluster[p_id] {
                        if prev != cid {
                            return Err(SessionError::runtime(
                                498,
                                format!("panels are not nested within clusters ({cv})"),
                            ));
                        }
                    } else {
                        seen_panel_cluster[p_id] = Some(cid);
                    }
                }
                let g = n_cl.max(1);
                let scale = ((n_fd.saturating_sub(1) as f64) / df_r_conv)
                    * ((g as f64) / ((g - 1).max(1) as f64));
                let v = solve_2sls_cluster_vce(
                    &x_fd,
                    &z_fd,
                    &res_fd,
                    &bread,
                    n_fd,
                    px_fd,
                    pz_fd,
                    &cids,
                    g,
                    scale,
                    include_const,
                );
                (
                    v,
                    Some(g),
                    Some(cv.clone()),
                    (g.saturating_sub(1)).max(1) as f64,
                )
            }
        };

        // Compute `sigma_u`, `sigma_e`, `rho`, `r2_w`, `r2_b`, `r2_o` on `fd` estimation rows
        let cons_fd = if include_const {
            b_fd_act[k_sl_fd]
        } else {
            0.0
        };
        let mut u_fd_panels = Vec::with_capacity(n_g_fd);
        let mut y_fd_all = Vec::with_capacity(n_fd);
        let mut xb_fd_all = Vec::with_capacity(n_fd);
        let mut y_fd_w = Vec::with_capacity(n_fd);
        let mut xb_fd_w = Vec::with_capacity(n_fd);
        let mut cy_fd = Vec::with_capacity(n_fd);
        let mut cxb_fd = Vec::with_capacity(n_fd);
        for rows_p in &fd_panel_rows {
            let m = rows_p.len() as f64;
            let mut sum_y = 0.0;
            let mut sum_xb = 0.0;
            let mut sum_u = 0.0;
            let mut py = Vec::with_capacity(rows_p.len());
            let mut pxb = Vec::with_capacity(rows_p.len());
            let mut acc_y = 0.0;
            let mut acc_xbc = 0.0;
            for &curr in rows_p {
                let yv = y[curr];
                let mut xbv = 0.0;
                for (a, &j) in keep_x_fd.iter().enumerate() {
                    xbv += x_sl[curr * k_slopes + j] * b_fd_act[a];
                }
                y_fd_all.push(yv);
                xb_fd_all.push(xbv);
                py.push(yv);
                pxb.push(xbv);
                sum_y += yv;
                sum_xb += xbv;
                sum_u += yv - xbv;
                acc_y += yv;
                acc_xbc += xbv + cons_fd;
                cy_fd.push(acc_y);
                cxb_fd.push(acc_xbc);
            }
            u_fd_panels.push(sum_u / m);
            let ym = sum_y / m;
            let xm = sum_xb / m;
            for (yv, xbv) in py.into_iter().zip(pxb) {
                y_fd_w.push(yv - ym);
                xb_fd_w.push(xbv - xm);
            }
        }
        let u_fd_mean = u_fd_panels.iter().sum::<f64>() / (u_fd_panels.len().max(1) as f64);
        let var_u_fd = u_fd_panels
            .iter()
            .map(|&u| (u - u_fd_mean).powi(2))
            .sum::<f64>()
            / ((u_fd_panels.len().saturating_sub(1)).max(1) as f64);
        let s2_e = rss / df_r.max(1.0);
        let sig_u_fd = var_u_fd.sqrt();
        let sig_e_fd = s2_e.sqrt();
        let rho_fd = var_u_fd / (var_u_fd + s2_e).max(1e-15);
        let r2_w_fd = pearson_r2(&y_fd_w, &xb_fd_w);
        let r2_b_fd = pearson_r2(&cy_fd, &cxb_fd);
        let r2_o_fd = pearson_r2(&y_fd_all, &xb_fd_all);

        // Stripes for `fd`: `D.<term>` (or `oD.<term>` if omitted) for slopes, `_cons` if included
        let keep_fd_set: BTreeSet<usize> = keep_x_fd.iter().copied().collect();
        let mut cols = Vec::with_capacity(k_slopes + usize::from(include_const));
        let mut fd_act_cols = Vec::with_capacity(px_fd);
        for (sl_i, &c) in kept_end.iter().enumerate() {
            let term = format!("D.{}", exp_end.spec.columns[c].stripe.1);
            let mut col = make_plain_col(&term, &term);
            if keep_fd_set.contains(&sl_i) {
                fd_act_cols.push(cols.len());
            } else {
                col.mark_omitted();
            }
            cols.push(col);
        }
        for (ex_i, &c) in kept_exog.iter().enumerate() {
            let sl_i = k_end + ex_i;
            let term = format!("D.{}", exp_exog.spec.columns[c].stripe.1);
            let mut col = make_plain_col(&term, &term);
            if keep_fd_set.contains(&sl_i) {
                fd_act_cols.push(cols.len());
            } else {
                col.mark_omitted();
            }
            cols.push(col);
        }
        if include_const {
            fd_act_cols.push(cols.len());
            cols.push(make_cons_col(""));
        }
        let k_total_fd = cols.len();
        let (b_fd, v_fd) = embed(&b_fd_act, &v_fd_act, &fd_act_cols, k_total_fd);
        let stripes: Vec<(String, String)> = cols.iter().map(|c| c.stripe.clone()).collect();
        let design = FittedDesignSpec {
            equation: String::new(),
            columns: cols,
            factor_levels: BTreeMap::new(),
            include_constant: include_const,
            aliases: None,
            alias_snapshot: None,
        };
        let non_cons: Vec<usize> = fd_act_cols.iter().take(k_sl_fd).copied().collect();
        let (chi2, df_test) = wald_invsym(&b_fd, &v_fd, k_total_fd, &non_cons);
        let rank = sym_invsym_pivoted(&v_fd_act, px_fd).1;
        let df_m = rank.saturating_sub(usize::from(include_const)) as f64;
        let mut scalars = BTreeMap::new();
        put(&mut scalars, "N", n_fd as f64);
        put(&mut scalars, "N_g", n_g_fd as f64);
        put(
            &mut scalars,
            "g_min",
            g_counts_fd.iter().copied().min().unwrap_or(0) as f64,
        );
        put(
            &mut scalars,
            "g_max",
            g_counts_fd.iter().copied().max().unwrap_or(0) as f64,
        );
        put(
            &mut scalars,
            "g_avg",
            (n_fd as f64) / (n_g_fd.max(1) as f64),
        );
        put(&mut scalars, "sigma_u", sig_u_fd);
        put(&mut scalars, "sigma_e", sig_e_fd);
        put(&mut scalars, "rho", rho_fd);
        put(&mut scalars, "rss", rss);
        put(&mut scalars, "r2_w", r2_w_fd);
        put(&mut scalars, "r2_b", r2_b_fd);
        put(&mut scalars, "r2_o", r2_o_fd);
        put(&mut scalars, "df_m", df_m);
        if small {
            let f_stat = if rank == px_fd {
                chi2 / df_test as f64
            } else {
                f64::NAN
            };
            put(&mut scalars, "F", f_stat);
            put(&mut scalars, "df_r", df_r);
        } else {
            put(&mut scalars, "chi2", chi2);
        }
        put(&mut scalars, "N_clust", fd_n_clust.unwrap_or(n_g_fd) as f64);
        put(&mut scalars, "rank", rank as f64);
        put(&mut scalars, "rc", 0.0);

        let dep_fd = format!("d.{depvar}");
        let mut macros = BTreeMap::new();
        put_macros(
            &mut macros,
            &[
                ("cmd", "xtivreg"),
                ("cmdline", &format!("xtivreg {}", rest.trim())),
                ("depvar", &dep_fd),
                ("predict", "xtivreg_p"),
                ("title", "First-differenced IV regression"),
                ("model", "fd"),
                ("ivar", &panel_var),
                ("chi2type", "Wald"),
                ("properties", "b V"),
            ],
        );
        match &iv_vce {
            XtIvVce::Conventional => {}
            XtIvVce::Robust => {
                macros.insert("vce".to_string(), "robust".to_string());
                macros.insert("vcetype".to_string(), "Robust".to_string());
            }
            XtIvVce::Cluster(_) => {
                macros.insert("vce".to_string(), "cluster".to_string());
                macros.insert("vcetype".to_string(), "Robust".to_string());
            }
        }
        if let Some(cv) = fd_clustvar {
            macros.insert("clustvar".to_string(), cv);
        }
        let res = EstimationResult {
            cmd: "xtivreg".to_string(),
            depvar: dep_fd,
            title: "First-differenced IV regression".to_string(),
            stripes,
            b: b_fd,
            v: v_fd,
            scalars,
            macros,
            extra_matrices: BTreeMap::new(),
            esample: esample_fd,
            design,
            absorbed_fe: Vec::new(),
            absorbed_constant_shift: 0.0,
            prediction_link: PredictionLink::Linear,
            use_t_dist: small,
            areg_sample_signature: None,
            ml_model: None,
            anova_state: None,
        };
        return res.publish_owned_with_display(session, level, display);
    }

    // Build unified design spec `[endog, exog, _cons]` for `fe` / `be` / `re` / `ec2sls`
    let mut combined_cols = Vec::new();
    let mut end_idx_in_full = Vec::new();
    for (i, c) in exp_end.spec.columns.iter().enumerate() {
        if kept_end.contains(&i) {
            end_idx_in_full.push(combined_cols.len());
        }
        combined_cols.push(c.clone());
    }
    let mut exog_idx_in_full = Vec::new();
    for (i, c) in exp_exog.spec.columns.iter().enumerate() {
        if kept_exog.contains(&i) {
            exog_idx_in_full.push(combined_cols.len());
        }
        combined_cols.push(c.clone());
    }
    let cons_idx_in_full = combined_cols.len();
    if include_const {
        combined_cols.push(make_cons_col(""));
    }
    let mut factor_levels = exp_end.spec.factor_levels.clone();
    for (k, v) in exp_exog.spec.factor_levels {
        factor_levels.entry(k).or_insert(v);
    }
    let mut design = FittedDesignSpec {
        equation: String::new(),
        columns: combined_cols,
        factor_levels,
        include_constant: include_const,
        aliases: None,
        alias_snapshot: None,
    };

    // Helper: panel means and within-demeaned matrices
    let mut y_bar_p = vec![0.0; n_g];
    let mut x_bar_p = vec![0.0; n_g * k_slopes];
    let mut z_bar_p = vec![0.0; n_g * k_z];
    let mut y_w = vec![0.0; n];
    let mut x_w = vec![0.0; n * k_slopes];
    let mut z_w = vec![0.0; n * k_z];
    let y_grand: f64 = y.iter().sum::<f64>() / (n as f64);
    let mut x_grand = vec![0.0; k_slopes];
    let mut z_grand = vec![0.0; k_z];
    for i in 0..n {
        for j in 0..k_slopes {
            x_grand[j] += x_sl[i * k_slopes + j];
        }
        for j in 0..k_z {
            z_grand[j] += z_sl[i * k_z + j];
        }
    }
    for x_val in &mut x_grand {
        *x_val /= n as f64;
    }
    for z_val in &mut z_grand {
        *z_val /= n as f64;
    }
    for (p_idx, pg) in layout.panels.iter().enumerate() {
        let ti = pg.rows.len() as f64;
        let ym: f64 = pg.rows.iter().map(|&r| y[r]).sum::<f64>() / ti;
        y_bar_p[p_idx] = ym;
        for &r in &pg.rows {
            for j in 0..k_slopes {
                x_bar_p[p_idx * k_slopes + j] += x_sl[r * k_slopes + j];
            }
            for j in 0..k_z {
                z_bar_p[p_idx * k_z + j] += z_sl[r * k_z + j];
            }
        }
        for j in 0..k_slopes {
            x_bar_p[p_idx * k_slopes + j] /= ti;
        }
        for j in 0..k_z {
            z_bar_p[p_idx * k_z + j] /= ti;
        }
        for &r in &pg.rows {
            y_w[r] = y[r] - ym;
            for j in 0..k_slopes {
                x_w[r * k_slopes + j] = x_sl[r * k_slopes + j] - x_bar_p[p_idx * k_slopes + j];
            }
            for j in 0..k_z {
                z_w[r * k_z + j] = z_sl[r * k_z + j] - z_bar_p[p_idx * k_z + j];
            }
        }
    }

    // Screen within-panel time-invariant columns (e.g. `xti`) for FE 2SLS AND for internal FE
    // variance-component estimation inside `re` / `ec2sls`.
    let keep_x_fe = screen_matrix_cols(&x_w, &x_sl, n, k_slopes, false);
    let keep_z_fe = screen_matrix_cols(&z_w, &z_sl, n, k_z, false);
    let k_sl_fe = keep_x_fe.len();
    let k_z_fe = keep_z_fe.len();
    let mut y_fe = vec![0.0; n];
    let px_fe = k_sl_fe + 1;
    let pz_fe = k_z_fe + 1;
    let mut x_fe = vec![0.0; n * px_fe];
    let mut z_fe = vec![0.0; n * pz_fe];
    for i in 0..n {
        y_fe[i] = y_w[i] + y_grand;
        for (a, &j) in keep_x_fe.iter().enumerate() {
            x_fe[i * px_fe + a] = x_w[i * k_slopes + j] + x_grand[j];
        }
        x_fe[i * px_fe + k_sl_fe] = 1.0;
        for (a, &j) in keep_z_fe.iter().enumerate() {
            z_fe[i * pz_fe + a] = z_w[i * k_z + j] + z_grand[j];
        }
        z_fe[i * pz_fe + k_z_fe] = 1.0;
    }

    // Screen between-panel constant/collinear columns (e.g. `year` on balanced panels where
    // `mean_i(year)` is constant across all panels!) for BE 2SLS AND internal BE inside `re`/`ec2sls`.
    let keep_x_be = screen_matrix_cols(&x_bar_p, &x_bar_p, n_g, k_slopes, true);
    let keep_z_be = screen_matrix_cols(&z_bar_p, &z_bar_p, n_g, k_z, true);
    let k_sl_be = keep_x_be.len();
    let k_z_be = keep_z_be.len();
    let px_be = k_sl_be + 1;
    let pz_be = k_z_be + 1;
    let mut x_be = vec![0.0; n_g * px_be];
    let mut z_be = vec![0.0; n_g * pz_be];
    for p_idx in 0..n_g {
        for (a, &j) in keep_x_be.iter().enumerate() {
            x_be[p_idx * px_be + a] = x_bar_p[p_idx * k_slopes + j];
        }
        x_be[p_idx * px_be + k_sl_be] = 1.0;
        for (a, &j) in keep_z_be.iter().enumerate() {
            z_be[p_idx * pz_be + a] = z_bar_p[p_idx * k_z + j];
        }
        z_be[p_idx * pz_be + k_z_be] = 1.0;
    }

    let slope_idx_in_full: Vec<usize> = end_idx_in_full
        .iter()
        .chain(&exog_idx_in_full)
        .copied()
        .collect();
    let active_slope_pos: Vec<usize> = match model {
        XtIvModel::Fe => keep_x_fe.clone(),
        XtIvModel::Be => keep_x_be.clone(),
        XtIvModel::Re | XtIvModel::Ec2sls => (0..k_slopes).collect(),
        XtIvModel::Fd => unreachable!(),
    };
    let active_slope_set: BTreeSet<usize> = active_slope_pos.iter().copied().collect();
    for (sl_i, &col_idx) in slope_idx_in_full.iter().enumerate() {
        if !active_slope_set.contains(&sl_i) {
            design.mark_collinear_omitted(col_idx);
        }
    }
    let mut act_cols: Vec<usize> = active_slope_pos
        .iter()
        .map(|&sl_i| slope_idx_in_full[sl_i])
        .collect();
    if include_const {
        act_cols.push(cons_idx_in_full);
    }
    let k_total = design.n_cols();

    let mut obs_panel_cids = vec![0usize; n];
    for (p_idx, pg) in layout.panels.iter().enumerate() {
        for &r in &pg.rows {
            obs_panel_cids[r] = p_idx;
        }
    }
    let (obs_cids_opt, n_clust_obs_opt, clustvar_opt): (
        Option<Vec<usize>>,
        Option<usize>,
        Option<String>,
    ) = match &iv_vce {
        XtIvVce::Conventional => (None, None, None),
        XtIvVce::Robust => (Some(obs_panel_cids), Some(n_g), Some(panel_var.clone())),
        XtIvVce::Cluster(cv) => {
            let (cids, n_cl) = cluster_groups(session, cv, &sample, &all_rows)?;
            // Panels must be nested within clusters across all `xtivreg` estimators
            validate_panel_cluster_nesting(&layout, &cids, cv, false)?;
            (Some(cids), Some(n_cl), Some(cv.clone()))
        }
    };

    // The variance of the between fit and its rank. With fewer clusters than coefficients the rank,
    // not the number of coefficients, sets the degrees of freedom.
    let between_vce = |bread: &[f64], res: &[f64], rss: f64| -> (Vec<f64>, usize) {
        let df_r = ((n_g as f64) - (px_be as f64)).max(1.0);
        let Some((obs_cids, n_cl)) = obs_cids_opt.as_ref().zip(n_clust_obs_opt) else {
            let v: Vec<f64> = bread.iter().map(|&v| v * (rss / df_r)).collect();
            let rank = sym_invsym_pivoted(&v, px_be).1;
            return (v, rank);
        };
        let cids: Vec<usize> = layout
            .panels
            .iter()
            .map(|pg| obs_cids[pg.rows[0]])
            .collect();
        let mut v = solve_2sls_cluster_vce(
            &x_be, &z_be, res, bread, n_g, px_be, pz_be, &cids, n_cl, 1.0, true,
        );
        let rank = sym_invsym_pivoted(&v, px_be).1;
        let scale =
            (n_cl * n_g.saturating_sub(1)) as f64 / (df_r * n_g.saturating_sub(rank).max(1) as f64);
        for x in &mut v {
            *x *= scale;
        }
        (v, rank)
    };

    let (
        b_act,
        v_act,
        sigma_u,
        sigma_e,
        u_vals,
        model_str,
        title_str,
        df_m_out,
        df_r_opt,
        stat_val,
        rank_out,
        rss_opt,
    ) = match model {
        XtIvModel::Fe => {
            let (b_fe, bread_fe, res_fe, rss_fe) =
                solve_2sls(&x_fe, &z_fe, &y_fe, n, px_fe, pz_fe, true)?;
            let df_r = ((n as f64) - (n_g as f64) - (k_sl_fe as f64)).max(1.0);
            let sig2_e = rss_fe / df_r;
            let sig_e = sig2_e.sqrt();
            let v_fe: Vec<f64> = if let (Some(cids), Some(n_cl)) = (&obs_cids_opt, n_clust_obs_opt)
            {
                let g = n_cl.max(1);
                let scale = ((n.saturating_sub(1) as f64) / ((n as f64) - (px_fe as f64)).max(1.0))
                    * ((g as f64) / ((g - 1).max(1) as f64));
                solve_2sls_cluster_vce(
                    &x_fe, &z_fe, &res_fe, &bread_fe, n, px_fe, pz_fe, cids, g, scale, true,
                )
            } else {
                bread_fe.iter().map(|&v| v * sig2_e).collect()
            };

            let mut u_vals = vec![0.0; n_g];
            for p_idx in 0..n_g {
                let mut xb_m = b_fe[k_sl_fe];
                for (a, &j) in keep_x_fe.iter().enumerate() {
                    xb_m += x_bar_p[p_idx * k_slopes + j] * b_fe[a];
                }
                u_vals[p_idx] = y_bar_p[p_idx] - xb_m;
            }
            let u_mean: f64 = u_vals.iter().sum::<f64>() / (n_g.max(1) as f64);
            let var_u: f64 = u_vals.iter().map(|&u| (u - u_mean).powi(2)).sum::<f64>()
                / ((n_g - 1).max(1) as f64);
            let sig_u = var_u.sqrt();

            let slopes: Vec<usize> = (0..k_sl_fe).collect();
            let (wald_sl, df_test) = wald_invsym(&b_fe, &v_fe, px_fe, &slopes);
            let df_m_fe = (df_test + n_g) as f64;
            let (v_fe_ginv, rk_fe) = sym_invsym_pivoted(&v_fe, px_fe);
            let q = if small {
                wald_sl
            } else {
                let vb = mat_vec(&v_fe_ginv, &b_fe, px_fe);
                b_fe.iter()
                    .zip(&vb)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    .max(0.0)
            };
            let (stat, dfr) = if small {
                (q / df_test as f64, Some(df_r))
            } else {
                (q, None)
            };
            (
                b_fe,
                v_fe,
                sig_u,
                sig_e,
                u_vals,
                "fe",
                "Fixed-effects (within) IV regression",
                df_m_fe,
                dfr,
                stat,
                rk_fe,
                Some(rss_fe),
            )
        }
        XtIvModel::Be => {
            let (b_be, bread_be, res_be, rss_be) =
                solve_2sls(&x_be, &z_be, &y_bar_p, n_g, px_be, pz_be, true)?;
            let df_r = ((n_g as f64) - (px_be as f64)).max(1.0);
            let s2 = rss_be / df_r;
            let (v_be, rank_be) = between_vce(&bread_be, &res_be, rss_be);
            let slopes: Vec<usize> = (0..k_sl_be).collect();
            let (chi2, df_test) = wald_invsym(&b_be, &v_be, px_be, &slopes);
            let df_m_be = if obs_cids_opt.is_none() {
                k_sl_be
            } else {
                rank_be.saturating_sub(1)
            };
            // `small` has no effect on a robust or clustered `be` fit.
            let (stat, dfr) = if small && obs_cids_opt.is_none() {
                (chi2 / df_test as f64, Some(df_r))
            } else {
                (chi2, None)
            };
            (
                b_be,
                v_be,
                0.0,
                s2.sqrt(),
                res_be,
                "be",
                "Between-effects IV regression",
                df_m_be as f64,
                dfr,
                stat,
                rank_be,
                Some(rss_be),
            )
        }
        XtIvModel::Re | XtIvModel::Ec2sls => {
            let (_, _, _, rss_fe) = solve_2sls(&x_fe, &z_fe, &y_fe, n, px_fe, pz_fe, true)?;
            let (_, bread_be, res_be_u, rss_be) =
                solve_2sls(&x_be, &z_be, &y_bar_p, n_g, px_be, pz_be, true)?;

            // Exact Stata `xtivreg, re` / `ec2sls` unbalanced variance components (Baltagi-Chang / Swamy-Arora):
            // `rss_wu = sum_g T_g * (ybar_g - Xbar_g b_be)^2`
            let mut rss_wu = 0.0;
            for (p_idx, pg) in layout.panels.iter().enumerate() {
                let r = res_be_u[p_idx];
                rss_wu += (pg.rows.len() as f64) * r * r;
            }
            let (sig2_e, sig2_u) = if nosa {
                let se2 = rss_fe / ((n as f64) - (n_g as f64)).max(1.0);
                let su2 = ((rss_wu - (n_g as f64) * se2) / (n as f64).max(1.0)).max(0.0);
                (se2, su2)
            } else {
                let se2 = rss_fe / ((n as f64) - (n_g as f64) - (k_sl_fe as f64)).max(1.0);
                // Centered + equilibrated Swamy-Arora trace:
                // `tr( (sum_g T_g Xbar_g Xbar_g')^{-1} (sum_g T_g^2 Xbar_g Xbar_g') )`
                // Invariant to any invertible column transform `Xbar -> Xbar C`, so centering
                // non-constant columns removes conditioning blowup on near-constant `year_bar`.
                let t_vec: Vec<f64> = layout
                    .panels
                    .iter()
                    .map(|pg| pg.rows.len() as f64)
                    .collect();
                let t2_vec: Vec<f64> = t_vec.iter().map(|&t| t * t).collect();
                let t_sum: f64 = t_vec.iter().sum::<f64>().max(1.0);
                let mut x_be_s = vec![0.0; n_g * px_be];
                for j in 0..px_be {
                    if j + 1 == px_be {
                        for p_idx in 0..n_g {
                            x_be_s[p_idx * px_be + j] = x_be[p_idx * px_be + j];
                        }
                    } else {
                        let m_j: f64 = (0..n_g)
                            .map(|p_idx| t_vec[p_idx] * x_be[p_idx * px_be + j])
                            .sum::<f64>()
                            / t_sum;
                        let sd_j = ((0..n_g)
                            .map(|p_idx| t_vec[p_idx] * (x_be[p_idx * px_be + j] - m_j).powi(2))
                            .sum::<f64>()
                            / t_sum)
                            .sqrt();
                        let s_j = if sd_j.is_finite() && sd_j > 1e-30 {
                            sd_j
                        } else {
                            1.0
                        };
                        for p_idx in 0..n_g {
                            x_be_s[p_idx * px_be + j] = (x_be[p_idx * px_be + j] - m_j) / s_j;
                        }
                    }
                }
                let m1 = cross(&x_be_s, &x_be_s, &t_vec, n_g, px_be, px_be);
                let m2 = cross(&x_be_s, &x_be_s, &t2_vec, n_g, px_be, px_be);
                let (m1_inv, _) = match invert_sym(&m1, px_be) {
                    Some(inv) => (inv, px_be),
                    None => sym_invsym_pivoted(&m1, px_be),
                };
                let mut tr_tw = 0.0;
                for i in 0..px_be {
                    for j in 0..px_be {
                        tr_tw += m1_inv[i * px_be + j] * m2[j * px_be + i];
                    }
                }
                let denom = ((n as f64) - tr_tw).max(1.0);
                // Stata takes the rank of the between fit here only when the panels are unbalanced.
                let k_be = if layout.g_min == layout.g_max {
                    px_be
                } else {
                    between_vce(&bread_be, &res_be_u, rss_be).1
                };
                let su2 = ((rss_wu - (n_g as f64 - k_be as f64) * se2) / denom).max(0.0);
                (se2, su2)
            };
            let sig_e = sig2_e.sqrt();
            let sig_u = sig2_u.sqrt();

            // Quasi-demean `y`, `X`, and `Z`
            let px_re = k_slopes + 1;
            let mut y_gls = vec![0.0; n];
            let mut x_gls = vec![0.0; n * px_re];
            let mut thetas = vec![0.0; n_g];
            for (p_idx, pg) in layout.panels.iter().enumerate() {
                let ti = pg.rows.len() as f64;
                let th = 1.0 - sig_e / (ti * sig2_u + sig2_e).sqrt().max(1e-12);
                thetas[p_idx] = th;
                for &r in &pg.rows {
                    y_gls[r] = y[r] - th * y_bar_p[p_idx];
                    for j in 0..k_slopes {
                        x_gls[r * px_re + j] =
                            x_sl[r * k_slopes + j] - th * x_bar_p[p_idx * k_slopes + j];
                    }
                    x_gls[r * px_re + k_slopes] = 1.0 - th;
                }
            }

            let (b_re, bread_re, res_re, rss_re, z_used, pz_used) = if model == XtIvModel::Re {
                // G2SLS instruments: quasi-demeaned `[X_exog, Z_excl, 1]`
                let pz_re = k_z + 1;
                let mut z_gls = vec![0.0; n * pz_re];
                for (p_idx, pg) in layout.panels.iter().enumerate() {
                    let th = thetas[p_idx];
                    for &r in &pg.rows {
                        for j in 0..k_z {
                            z_gls[r * pz_re + j] =
                                z_sl[r * k_z + j] - th * z_bar_p[p_idx * k_z + j];
                        }
                        z_gls[r * pz_re + k_z] = 1.0 - th;
                    }
                }
                let (b, br, res, rss) = solve_2sls(&x_gls, &z_gls, &y_gls, n, px_re, pz_re, true)?;
                (b, br, res, rss, z_gls, pz_re)
            } else {
                // EC2SLS (Baltagi 1981): instruments `[Z_within + Z_grand, Z_between, (1 - theta_i)]`.
                // Adding the grand mean `z_grand` back to `z_w` matches Stata's `xtivreg, ec2sls`
                // on unbalanced panels (where `1 - theta_i` varies across panels and is not orthogonal
                // to a constant shift of the within instruments).
                let mut z_grand = vec![0.0; k_z];
                for r in 0..n {
                    for j in 0..k_z {
                        z_grand[j] += z_sl[r * k_z + j];
                    }
                }
                let inv_n = 1.0 / (n.max(1) as f64);
                for g in &mut z_grand {
                    *g *= inv_n;
                }
                let pz_ec = 2 * k_z + 1;
                let mut z_ec = vec![0.0; n * pz_ec];
                for (p_idx, pg) in layout.panels.iter().enumerate() {
                    let th = thetas[p_idx];
                    for &r in &pg.rows {
                        for j in 0..k_z {
                            z_ec[r * pz_ec + j] = z_w[r * k_z + j] + z_grand[j];
                            z_ec[r * pz_ec + k_z + j] = z_bar_p[p_idx * k_z + j];
                        }
                        z_ec[r * pz_ec + 2 * k_z] = 1.0 - th;
                    }
                }
                let (b, br, res, rss) = solve_2sls(&x_gls, &z_ec, &y_gls, n, px_re, pz_ec, true)?;
                (b, br, res, rss, z_ec, pz_ec)
            };

            let df_r_conv = ((n as f64) - (px_re as f64)).max(1.0);
            let s2_gls = rss_re / df_r_conv;
            let (v_re, df_r): (Vec<f64>, f64) = if let (Some(cids), Some(n_cl)) =
                (&obs_cids_opt, n_clust_obs_opt)
            {
                let g = n_cl.max(1);
                let scale = ((n.saturating_sub(1) as f64) / df_r_conv)
                    * ((g as f64) / ((g - 1).max(1) as f64));
                let v = solve_2sls_cluster_vce(
                    &x_gls, &z_used, &res_re, &bread_re, n, px_re, pz_used, cids, g, scale, true,
                );
                (v, g as f64)
            } else {
                // Stata `xtivreg, re small` posts `e(df_r) = N - df_m` (slopes only)
                (
                    bread_re.iter().map(|&v| v * s2_gls).collect(),
                    ((n as f64) - (k_slopes as f64)).max(1.0),
                )
            };

            let mut u_vals = vec![0.0; n_g];
            for p_idx in 0..n_g {
                let mut xb_m = b_re[k_slopes];
                for j in 0..k_slopes {
                    xb_m += x_bar_p[p_idx * k_slopes + j] * b_re[j];
                }
                u_vals[p_idx] = y_bar_p[p_idx] - xb_m;
            }

            let slopes: Vec<usize> = (0..k_slopes).collect();
            let (chi2, df_test) = wald_invsym(&b_re, &v_re, px_re, &slopes);
            let rank_re = sym_invsym_pivoted(&v_re, px_re).1;
            let (stat, dfr) = if small {
                (chi2 / df_test as f64, Some(df_r))
            } else {
                (chi2, None)
            };
            let (m_str, t_str) = if model == XtIvModel::Re {
                ("g2sls", "G2SLS random-effects IV regression")
            } else {
                ("ec2sls", "EC2SLS random-effects IV regression")
            };
            (
                b_re,
                v_re,
                sig_u,
                sig_e,
                u_vals,
                m_str,
                t_str,
                rank_re.saturating_sub(1) as f64,
                dfr,
                stat,
                rank_re,
                None,
            )
        }
        XtIvModel::Fd => unreachable!(),
    };

    let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();
    let n_act_sl = active_slope_pos.len();
    let mut xb_orig = vec![0.0; n];
    for i in 0..n {
        let mut v = if include_const { b_act[n_act_sl] } else { 0.0 };
        for (a, &j) in active_slope_pos.iter().enumerate() {
            v += x_sl[i * k_slopes + j] * b_act[a];
        }
        xb_orig[i] = v;
    }
    let (mut r2_w, mut r2_b, r2_o) = panel_r2_wbo(&layout, &y, &xb_orig);
    if model == XtIvModel::Fe {
        // Stata `xtivreg, fe` computes within R^2 as `1 - RSS_within / TSS_within`
        let tss_w: f64 = y_w.iter().map(|v| v * v).sum();
        let mut rss_w = 0.0;
        for i in 0..n {
            let mut fit_w = 0.0;
            for (a, &j) in keep_x_fe.iter().enumerate() {
                fit_w += x_w[i * k_slopes + j] * b_act[a];
            }
            let r = y_w[i] - fit_w;
            rss_w += r * r;
        }
        if tss_w > 0.0 {
            r2_w = (1.0 - rss_w / tss_w).max(0.0);
        }
    } else if model == XtIvModel::Be
        && let Some(rss_be) = rss_opt
    {
        // Stata `xtivreg, be` computes between R^2 as `1 - RSS_be / TSS_be`
        let yb_mean = y_bar_p.iter().sum::<f64>() / (n_g.max(1) as f64);
        let tss_b: f64 = y_bar_p.iter().map(|&v| (v - yb_mean).powi(2)).sum();
        if tss_b > 0.0 {
            r2_b = (1.0 - rss_be / tss_b).max(0.0);
        }
    }
    let rho = (sigma_u * sigma_u) / (sigma_u * sigma_u + sigma_e * sigma_e).max(1e-15);

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n as f64);
    put(&mut scalars, "N_g", n_g as f64);
    put(&mut scalars, "g_min", layout.g_min);
    put(&mut scalars, "g_avg", layout.g_avg);
    put(&mut scalars, "g_max", layout.g_max);
    if model != XtIvModel::Be {
        put(&mut scalars, "sigma_u", sigma_u);
        put(&mut scalars, "sigma_e", sigma_e);
        put(&mut scalars, "rho", rho);
    }
    if let Some(rss_v) = rss_opt {
        put(&mut scalars, "rss", rss_v);
    }
    put(&mut scalars, "r2_w", r2_w);
    put(&mut scalars, "r2_b", r2_b);
    put(&mut scalars, "r2_o", r2_o);
    put(&mut scalars, "df_m", df_m_out);
    if let Some(dfr) = df_r_opt {
        put(&mut scalars, "F", stat_val);
        put(&mut scalars, "df_r", dfr);
    } else {
        put(&mut scalars, "chi2", stat_val);
    }
    put(
        &mut scalars,
        "N_clust",
        n_clust_obs_opt.unwrap_or(n_g) as f64,
    );
    put(&mut scalars, "rank", rank_out as f64);
    put(&mut scalars, "rc", 0.0);

    let instd: Vec<String> = kept_end
        .iter()
        .map(|&c| exp_end.spec.columns[c].stripe.1.clone())
        .collect();
    let mut insts: Vec<String> = kept_exog
        .iter()
        .map(|&c| exp_exog.spec.columns[c].stripe.1.clone())
        .collect();
    for &c in &kept_excl {
        insts.push(exp_excl.spec.columns[c].stripe.1.clone());
    }

    let vce_name = match &iv_vce {
        XtIvVce::Conventional => "conventional",
        XtIvVce::Robust => "robust",
        XtIvVce::Cluster(_) => "cluster",
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "xtivreg"),
            ("version", "1.1.4"),
            ("cmdline", &format!("xtivreg {}", rest.trim())),
            ("depvar", &depvar),
            ("predict", "xtivreg_p"),
            ("title", title_str),
            ("model", model_str),
            ("ivar", &panel_var),
            ("vce", vce_name),
            ("instd", &instd.join(" ")),
            ("insts", &insts.join(" ")),
            ("chi2type", "Wald"),
            ("properties", "b V"),
        ],
    );
    if iv_vce != XtIvVce::Conventional {
        macros.insert("vcetype".to_string(), "Robust".to_string());
    }
    if let Some(cv) = clustvar_opt {
        macros.insert("clustvar".to_string(), cv);
    }

    let absorbed_fe = build_panel_u_absorbed(&panel_var, &layout, &u_vals);
    let res = EstimationResult {
        cmd: "xtivreg".to_string(),
        depvar,
        title: title_str.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: sample.kept_mask(),
        design,
        absorbed_fe,
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: small,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)
}

#[cfg(test)]
mod aie279_ar1_tests {
    use super::*;

    /// Numbers from -0.5 to 0.5 without a pattern.
    fn noise(k: usize) -> f64 {
        (k as f64 * 0.754_877_666_246_692_8 + 0.31).sin().abs() * 97.0 % 1.0 - 0.5
    }

    fn assert_same_bits(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (k, (x, y)) in got.iter().zip(want).enumerate() {
            let same = x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
            assert!(same, "{what}, cell {k}: {x:e} and {y:e}");
        }
    }

    #[test]
    fn xtpcse_pairs_of_rows_match_the_plain_sums_bit_for_bit() {
        let n_g = 7;
        for (full, levels) in [(0, 0), (1, 0), (3, 0), (5, 4), (2, 23), (17, 0), (0, 9)] {
            for (odd_x, odd_sigma) in [
                (1.0, 1.0),
                (f64::INFINITY, 0.5),
                (1e300, 1e300),
                (-0.0, -0.0),
            ] {
                let px = full + levels;
                // Panels of different length: panel `i` misses period `i`.
                let mut periods = vec![Vec::new(); 9];
                let mut x = Vec::new();
                for panel in 0..n_g {
                    for (t, period) in periods.iter_mut().enumerate().filter(|(t, _)| *t != panel) {
                        let row = x.len() / px.max(1);
                        period.push((panel, row));
                        x.extend((0..full).map(|c| noise(91 * row + c)));
                        let level = (row * row + t) % levels.max(1);
                        x.extend((0..levels).map(|c| f64::from(u8::from(c == level))));
                    }
                }
                let mut sigma: Vec<f64> = (0..n_g * n_g)
                    .map(|k| noise(k / n_g * (k % n_g) + 5 * (k / n_g + k % n_g)))
                    .collect();
                sigma[3] = 0.0;
                sigma[10] = odd_sigma;
                if let Some(cell) = x.get_mut(5) {
                    *cell = odd_x;
                }
                let mut want = vec![0.0; px * px];
                for period in &periods {
                    for &(i, ri) in period {
                        for &(j, rj) in period {
                            let s: f64 = sigma[i * n_g + j];
                            if s == 0.0 {
                                continue;
                            }
                            for a in 0..px {
                                let f = s * x[ri * px + a];
                                for b in 0..px {
                                    want[a * px + b] += f * x[rj * px + b];
                                }
                            }
                        }
                    }
                }
                let got = Arch::new().dispatch(PcseMeat {
                    x: &x,
                    px,
                    periods: &periods.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                    sigma: &sigma,
                    step: n_g,
                });
                let what = format!("{full} full, {levels} levels, {odd_x}");
                assert_same_bits(&got, &want, &what);

                // Rows that only meet themselves need the variances alone.
                let rows: Vec<(usize, usize)> = periods.concat();
                let of_one_row = |sigma: &[f64], step| {
                    Arch::new().dispatch(PcseMeat {
                        x: &x,
                        px,
                        periods: &rows.chunks(1).collect::<Vec<_>>(),
                        sigma,
                        step,
                    })
                };
                let variances: Vec<f64> = sigma.iter().copied().step_by(n_g + 1).collect();
                let mut diagonal = vec![0.0; n_g * n_g];
                for (cell, &variance) in diagonal.iter_mut().step_by(n_g + 1).zip(&variances) {
                    *cell = variance;
                }
                let (got, want) = (of_one_row(&variances, 0), of_one_row(&diagonal, n_g));
                assert_same_bits(&got, &want, &format!("{what}, variances"));
            }
        }
    }

    #[test]
    fn xtabond_instruments_without_zeros_match_whole_matrices_bit_for_bit() {
        for (periods, per, full) in [(1, 1, 0), (3, 2, 1), (9, 4, 3), (30, 3, 5)] {
            let m = periods * per + full + 1;
            let (mut got, mut want) = (vec![0.0; m * m], vec![0.0; m * m]);
            for panel in 0..3 {
                // The second panel has gaps.
                let slots: Vec<i64> = (0..periods as i64)
                    .filter(|s| panel != 1 || s % 4 != 2)
                    .collect();
                let (td, ti) = (slots.len(), 2 * slots.len() + 1);
                let mut z = vec![0.0; ti * m];
                for r in 0..ti {
                    let row = &mut z[r * m..(r + 1) * m];
                    let Some(&slot) = slots.get(r) else {
                        row[m - 1] = 1.0;
                        continue;
                    };
                    for c in 0..per {
                        row[slot as usize * per + c] = noise(panel * 1000 + r * per + c);
                    }
                    for c in 0..full {
                        row[periods * per + c] = [noise(r * 77 + c), 0.0, 1.0][(r + c) % 5 % 3];
                    }
                }
                let mut h = vec![0.0; ti * ti];
                for r in 0..ti {
                    h[r * ti + r] = if r < td { 2.0 } else { 1.0 };
                    for c in (0..td).filter(|&c| r < td && (slots[r] - slots[c]).abs() == 1) {
                        h[r * ti + c] = -1.0;
                    }
                }
                let hz = matmul(&h, &z, ti, ti, m);
                let mut rows = AbInstruments::default();
                for r in 0..ti {
                    for a in 0..m {
                        rows.push(a, z[r * m + a]);
                        for b in a..m {
                            want[a * m + b] += z[r * m + a] * hz[r * m + b];
                        }
                    }
                    rows.end_row();
                }
                rows.add_zhz(&slots, m, &mut got);
                for f in [0.7, 0.0, f64::INFINITY, f64::NAN] {
                    let (mut sum, mut plain) = (vec![0.25; m], vec![0.25; m]);
                    for r in 0..ti {
                        rows.add_row(r, f, &mut sum);
                        for (cell, z) in plain.iter_mut().zip(&z[r * m..]) {
                            *cell += z * f;
                        }
                    }
                    assert_same_bits(&sum, &plain, &format!("times {f}"));
                }
            }
            assert_same_bits(&got, &want, &format!("{periods} periods, {per} each"));
        }
    }

    #[test]
    fn ar1_gaps_and_quasi_differences_match_the_formulas_bit_for_bit() {
        let times = [3.0, 4.0, 5.0, 8.0, 11.0, 12.5, 12.5, 400.0, 401.0, 404.0];
        let x: Vec<f64> = (0..30).map(|i| f64::from(i * i % 17) - 7.3).collect();
        for rho in [0.0, 0.37, -0.62, 1.0 - 1e-10, 1e-10 - 1.0, 1.0, 1.4] {
            for delta in [1.0, 2.0, 0.5] {
                let mut gaps = Ar1Gaps::new(rho, delta);
                for k in 1..times.len() {
                    let gap = ((times[k] - times[k - 1]) / delta).round().max(1.0);
                    let rg = rho.powf(gap);
                    let sc = ((1.0 - rho * rho) / (1.0 - rg * rg).max(1e-12))
                        .max(0.0)
                        .sqrt();
                    let got = gaps.between(times[k - 1], times[k]);
                    assert_eq!(got.map(f64::to_bits), [rg, sc].map(f64::to_bits));
                    let mut out = vec![0.0; 30];
                    quasi_difference(&x, 3, [k - 1, k], got, &mut out);
                    for (c, out) in out.iter().enumerate() {
                        let in_row = c / 3 == k;
                        let want = if in_row {
                            sc * (x[c] - rg * x[c - 3])
                        } else {
                            0.0
                        };
                        assert_eq!(out.to_bits(), want.to_bits(), "rho={rho} k={k} c={c}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod aie279_xt_binary_hessian_tests {
    use super::*;

    #[test]
    fn xt_binary_re_analytic_hessian_matches_fd_across_kinds_and_methods() {
        let (gh_z, gh_lnw) = gauss_hermite_normal_log(12);
        let px = 3usize;
        let panels = vec![
            PanelGroup {
                key: FeKeyAtom::Int(1),
                label: "1".to_string(),
                rows: vec![0, 1, 2, 3],
                times: vec![1.0, 2.0, 3.0, 4.0],
            },
            PanelGroup {
                key: FeKeyAtom::Int(2),
                label: "2".to_string(),
                rows: vec![4, 5, 6],
                times: vec![1.0, 2.0, 3.0],
            },
            PanelGroup {
                key: FeKeyAtom::Int(3),
                label: "3".to_string(),
                rows: vec![7, 8, 9, 10],
                times: vec![1.0, 2.0, 3.0, 4.0],
            },
        ];
        let n = 11usize;
        let x: Vec<f64> = (0..n)
            .flat_map(|i| {
                let f = i as f64;
                [1.0, (f - 5.0) * 0.35, ((f * 1.7).sin()) * 0.8]
            })
            .collect();
        let y = vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        let w = vec![1.5, 1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0];
        let off = vec![0.1, -0.05, 0.0, 0.2, -0.1, 0.05, 0.0, 0.15, -0.2, 0.0, 0.05];
        let b = vec![-0.25, 0.6, -0.45, 0.35];

        for kind in [XtBinaryKind::Logit, XtBinaryKind::Probit] {
            for intmethod in [
                XtQuadMethod::Ghermite,
                XtQuadMethod::Aghermite,
                XtQuadMethod::Mvaghermite,
            ] {
                let prob = XtBinaryReMl {
                    kind,
                    x: &x,
                    y: &y,
                    w: &w,
                    off: &off,
                    px,
                    panels: &panels,
                    gh_z: gh_z.clone(),
                    gh_lnw: gh_lnw.clone(),
                    intmethod,
                    shares: PanelShares::new(1, [4, 3, 4].into_iter(), 12, |_| 0),
                    last: Mutex::new(None),
                };
                let (ll, grad, neg_h, adapts) = prob.eval_all_ll_grad_neg_h(&b).expect("eval");
                let grad_ref = prob.total_grad_with_adapts(&b, &adapts).expect("grad_ref");
                let neg_h_fd = neg_hessian_from_grad(&b, |bv| {
                    prob.total_grad_with_adapts(bv, &adapts).expect("fd grad")
                });
                assert!(ll.is_finite());
                for j in 0..b.len() {
                    assert!(
                        (grad[j] - grad_ref[j]).abs() < 1e-11,
                        "{kind:?} {intmethod:?} grad[{j}]: {} vs {}",
                        grad[j],
                        grad_ref[j]
                    );
                }
                for idx in 0..neg_h.len() {
                    assert!(
                        (neg_h[idx] - neg_h_fd[idx]).abs() < 1e-6,
                        "{kind:?} {intmethod:?} neg_h[{idx}]: {} vs {}",
                        neg_h[idx],
                        neg_h_fd[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn pooled_nb1_analytic_derivs_match_fd() {
        for px in [3usize, 10usize] {
            let n = 24;
            let mut x = vec![0.0; n * px];
            let mut y = vec![0.0; n];
            let mut w = vec![0.0; n];
            let mut off = vec![0.0; n];
            for i in 0..n {
                for j in 0..px {
                    x[i * px + j] = if j + 1 == px {
                        1.0
                    } else {
                        (((i * 7 + j * 13) % 11) as f64 - 5.0) * 0.2
                    };
                }
                y[i] = ((i * 5) % 9) as f64;
                w[i] = 1.0 + ((i % 3) as f64) * 0.5;
                off[i] = ((i % 5) as f64 - 2.0) * 0.08;
            }
            let mut b = vec![0.0; px + 1];
            for (j, bj) in b.iter_mut().enumerate().take(px) {
                *bj = if j + 1 == px {
                    0.4
                } else {
                    0.15 * ((j as f64) - 2.0) / (px as f64)
                };
            }
            b[px] = -0.35;
            let prob = PooledNb1Ml::new([&x, &y, &w, &off], n, px, 2);
            let got = prob.derivs(&b);
            let ll_ref = prob.loglik(&b);
            assert!(
                (got.ll - ll_ref).abs() < 1e-11,
                "px={px} ll: {} vs {}",
                got.ll,
                ll_ref
            );
            // 1. Analytic gradient vs central FD of `loglik` (h = 1e-6).
            for j in 0..b.len() {
                let h = 1e-6 * b[j].abs().max(1.0);
                let mut bp = b.clone();
                let mut bm = b.clone();
                bp[j] += h;
                bm[j] -= h;
                let g_fd = (prob.loglik(&bp) - prob.loglik(&bm)) / (2.0 * h);
                assert!(
                    (got.grad[j] - g_fd).abs() <= 1e-7 * g_fd.abs().max(1.0),
                    "px={px} grad[{j}]: {} vs {g_fd}",
                    got.grad[j],
                );
            }
            // 2. Analytic Hessian vs central FD of analytic gradient (exact to ~1e-8) AND vs direct
            //    2nd-order central FD of `loglik` with optimal h = 1e-4 (exact to ~1e-5).
            let neg_h_from_g = neg_hessian_from_grad(&b, |v| prob.derivs(v).grad);
            for (idx, (&got_v, &ref_v)) in got.neg_h.iter().zip(neg_h_from_g.iter()).enumerate() {
                assert!(
                    (got_v - ref_v).abs() <= 1e-7 * ref_v.abs().max(1.0),
                    "px={px} neg_h_from_g[{idx}]: {got_v} vs {ref_v}",
                );
            }
            let p = b.len();
            for j in 0..p {
                let h = 2e-4 * b[j].abs().max(1.0);
                let mut bp = b.clone();
                let mut bm = b.clone();
                bp[j] += h;
                bm[j] -= h;
                let neg_h_diag = -(prob.loglik(&bp) - 2.0 * ll_ref + prob.loglik(&bm)) / (h * h);
                assert!(
                    (got.neg_h[j * p + j] - neg_h_diag).abs() <= 5e-5 * neg_h_diag.abs().max(1.0),
                    "px={px} neg_h_diag[{j}]: {} vs {neg_h_diag}",
                    got.neg_h[j * p + j],
                );
            }
        }
    }
}

#[cfg(test)]
mod panel_reuse_tests {
    use super::*;

    #[test]
    fn linear_index_matches_one_sum_per_row() {
        let (n, px) = (11usize, 5usize);
        let x: Vec<f64> = (0..n * px)
            .map(|i| match i % 6 {
                0 => 0.0,
                1 => -0.0,
                _ => ((i * 7919) as f64).sin() * 1e3f64.powi((i % 3) as i32 - 1),
            })
            .collect();
        let off: Vec<f64> = (0..n).map(|r| [-0.0, 0.0, 0.3][r % 3]).collect();
        for beta in [[0.7, -0.3, 1e-9, 4e5, 0.11], [0.0; 5], [-0.0; 5]] {
            for len in 0..=n {
                let rows: Vec<usize> = (0..len).map(|k| (k * 4 + 3) % n).collect();
                let mut got = vec![9.0];
                linear_index(&x, &off, &rows, &beta, &mut got);
                let want: Vec<f64> = rows
                    .iter()
                    .map(|&r| {
                        let xr = &x[r * px..(r + 1) * px];
                        off[r] + xr.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>()
                    })
                    .collect();
                let bits = |v: &[f64]| v.iter().map(|e| e.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want));
            }
        }
    }

    #[test]
    fn panel_correlation_inverses_are_shared_only_by_equal_time_sets() {
        let t_dim = 4;
        let r_mat: Vec<f64> = (0..16)
            .map(|i: usize| 0.6f64.powi((i / 4).abs_diff(i % 4) as i32))
            .collect();
        let sets: [&[usize]; 6] = [&[0, 1, 2], &[0, 1, 3], &[0, 1, 2], &[2], &[3, 0], &[0, 3]];
        let mut cache = PanelCorrInverse::new(&r_mat, t_dim, None, true);
        for tidxs in sets {
            let m = tidxs.len();
            let r_i: Vec<f64> = (0..m * m)
                .map(|i| r_mat[tidxs[i / m] * t_dim + tidxs[i % m]])
                .collect();
            let want = invert_sym(&r_i, m).unwrap();
            assert_eq!(cache.get(tidxs).unwrap(), &want[..], "{tidxs:?}");
        }
        assert_eq!(cache.known.len(), 5);
    }

    /// The first observation and the third do not fit to each other. The third counts for nothing
    /// then.
    #[test]
    fn what_does_not_fit_counts_for_nothing() {
        let indefinite = [1.0, 0.6, 2.0, 0.6, 1.0, 0.0, 2.0, 0.0, 1.0];
        let mut cache = PanelCorrInverse::new(&indefinite, 3, None, false);
        let fits = cache.get(&[0, 1]).unwrap();
        for (got, want) in fits.iter().zip([1.5625, -0.9375, -0.9375, 1.5625]) {
            assert!((got - want).abs() < 1e-15, "{fits:?}");
        }
        assert_eq!(cache.get(&[0, 2]).unwrap(), [1.0, 0.0, 0.0, 0.0]);

        // The inverse of the whole matrix is not worked out twice.
        let of_all = sym_invsym_pivoted(&indefinite, 3).0;
        cache.of_all = Some(of_all.clone());
        let PanelInverse::Matrix(got) = cache.of_panel(&[0, 1, 2]).unwrap() else {
            panic!("no matrix");
        };
        assert_eq!(got, of_all);
        assert_eq!(cache.known.len(), 2);

        // The same with a long panel, whose correlation is not a matrix.
        let m = LONGEST_AS_MATRIX + 1;
        let rows: Vec<usize> = (0..m).collect();
        let x: Vec<f64> = (0..2 * m).map(|i| (i as f64 * 0.7).sin()).collect();
        let (facs, z) = (vec![1.5; m], vec![0.25; m]);
        for (rho, counting) in [(1.5, 1), (-1.0, 1), (f64::NAN, 1), (1.0 - 2e-10, 2)] {
            let corr = PanelCorrelation::Ar1(rho);
            let mut cache = PanelCorrInverse::new(&[], 0, Some(corr), false);
            let inverse = cache.of_panel(&rows).unwrap();
            assert_eq!(matches!(inverse, PanelInverse::OfFirst), counting == 1);
            let panel = GeePanel::new((&x, 2), &rows, None, &facs, &z, 2.0);
            let (mut h, mut g) = ([0.0; 4], [0.0; 2]);
            panel.add_equations(inverse, &mut h, &mut g);
            let mut meat = [0.0; 4];
            panel.add_outer_score(inverse, 3.0, &mut meat);
            // As the general way does it
            let r_inv = sym_invsym_pivoted(&corr.matrix(m), m).0;
            assert!((0..m).filter(|&i| r_inv[i * m + i] > 0.0).count() >= counting);
            let general = PanelInverse::Matrix(&r_inv);
            let (mut want_h, mut want_g) = ([0.0; 4], [0.0; 2]);
            panel.add_equations(general, &mut want_h, &mut want_g);
            let mut want_meat = [0.0; 4];
            panel.add_outer_score(general, 3.0, &mut want_meat);
            let got = h.iter().chain(&g).chain(&meat);
            for (got, want) in got.zip(want_h.iter().chain(&want_g).chain(&want_meat)) {
                assert!(
                    (got - want).abs() <= 1e-13 * want.abs(),
                    "{rho}: {got} {want}"
                );
            }
        }
    }
}

#[cfg(test)]
mod screen_tests {
    use super::*;

    /// Dummies of 12 levels, and columns that others almost or exactly add up to. Where the cross
    /// products decide, they keep what the residuals keep.
    #[test]
    fn the_cross_products_keep_what_the_residuals_keep() {
        let mut state = 7u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as f64 / f64::from(1u32 << 31) - 0.5
        };
        let k = 20;
        let (mut decided, mut left_out, mut open) = (0, 0, 0);
        for case in 0..240 {
            let n = [30, 75, 200][case % 3];
            let digits = (case / 3 % 14) as i32;
            let mut mat = vec![0.0; n * k];
            for row in mat.chunks_exact_mut(k) {
                row[(24.0 * (draw() + 0.5) * (draw() + 0.5)) as usize % 12] = 1.0;
                for v in &mut row[12..16] {
                    *v = draw();
                }
                row[13] *= 1e8;
                row[16] = row[12] + 2.0 * row[14] + 10f64.powi(-digits) * draw();
                row[17] = row[3] - row[4] + 0.25 * row[13] + 10f64.powi(-digits - 1) * draw();
                row[18] = [0.0, 1.0, 1e-13 * draw()][case % 3];
                row[19] = row[16] * 3.0 - row[0];
            }
            let has_const = case % 2 == 0;
            let squares = |j: usize| (0..n).map(|i| mat[i * k + j].powi(2)).sum::<f64>();
            let scales: Vec<f64> = (0..k)
                .map(|j| (squares(j) / n as f64).sqrt().max(1.0))
                .collect();
            let own: Vec<f64> = (0..k)
                .map(|j| (0..n).map(|i| (mat[i * k + j] / scales[j]).powi(2)).sum())
                .collect();
            let varies = |j: usize| own[j] > 1e-22 * n as f64;
            let least = |j: usize| 1e-18 * own[j].max(n as f64 * 1e-18);
            let shares: Vec<f64> = (0..k).map(|j| least(j) / own[j]).collect();
            let sure = screen_by_residuals(&mat, &scales, n, has_const, varies, least);
            assert_eq!(screen_matrix_cols(&mat, &mat, n, k, has_const), sure);
            let Some(quick) = screen_by_products(&mat, n, k, has_const, varies, &shares) else {
                open += 1;
                continue;
            };
            assert_eq!(quick, sure, "case {case}: n={n}, 1e-{digits}, {has_const}");
            decided += 1;
            left_out += k - quick.len();
        }
        assert!(decided > 120 && left_out > 240, "{decided} {left_out}");
        assert!(open > 0, "no column was close to the limit");
    }
}

#[cfg(test)]
mod panel_columns_tests {
    use super::*;

    /// A panel leaves out the dummies that are zero in all of its rows, and no bit changes.
    #[test]
    fn panels_with_few_dummies_give_the_bits_of_all_columns() {
        let (n, px, n_panels) = (300, 40, 50);
        let wave = |i: usize, f: f64| (i as f64 * f).sin();
        let mut x = vec![0.0; n * px];
        for (i, row) in x.chunks_exact_mut(px).enumerate() {
            // The last panel has no regressors.
            if i % n_panels < n_panels - 1 {
                row[1 + i * 7 % 39] = -0.5;
                row[1 + i * i % 39] = 1.0;
                row[0] = wave(i, 0.7);
            }
        }
        let panel = |g: usize| PanelGroup {
            key: FeKeyAtom::Int(g as i64),
            label: g.to_string(),
            rows: (g..n).step_by(n_panels).skip(g % 4).collect(),
            times: Vec::new(),
        };
        let panels: Vec<PanelGroup> = (0..n_panels).map(panel).collect();
        let y: Vec<f64> = (0..n).map(|i| (i * 7 % 5) as f64).collect();
        let w: Vec<f64> = (0..n).map(|i| 1.0 + (i % n_panels) as f64 / 7.0).collect();
        let off: Vec<f64> = (0..n).map(|i| wave(i, 0.4)).collect();
        let (all, few) = (
            DesignRows::all(&x, n, px),
            DesignRows::nonzero_of(&x, n, px),
        );
        let columns = PanelColumns::of(&few, px, panels.iter().map(|pg| &pg.rows[..]));
        assert!(columns.is_some());

        // Without regressors there is nothing to add.
        let nothing = GeePanel::new((&[], 0), &[0, 1], None, &[1.0; 2], &[1.0; 2], 1.0);
        nothing.add_equations(PanelInverse::Matrix(&[1.0; 4]), &mut [], &mut []);
        let one_pass = PanelInverse::Known(PanelCorrelation::Independent);
        nothing.add_equations(one_pass, &mut [], &mut []);
        nothing.add_outer_score(one_pass, 1.0, &mut []);
        for only_plain in [1.0, f64::INFINITY] {
            let known = PanelInverse::Known(PanelCorrelation::Exchangeable(0.4));
            let sums = |columns: Option<&PanelColumns>| {
                let (mut h, mut g) = (vec![0.0; px * px], vec![0.0; px]);
                let mut meat = vec![0.0; px * px];
                for (at, pg) in panels.iter().enumerate() {
                    let m = pg.rows.len();
                    let own = columns.map(|columns| columns.panel(at));
                    let facs: Vec<f64> = pg.rows.iter().map(|&i| 1.0 + wave(i, 0.9)).collect();
                    let mut z: Vec<f64> = pg.rows.iter().map(|&i| wave(i, 1.7)).collect();
                    if at == 7 {
                        z[0] *= only_plain;
                    }
                    let r_inv: Vec<f64> = (0..m * m).map(|i| wave(i, 0.3)).collect();
                    let panel = GeePanel::new((&x, px), &pg.rows, own, &facs, &z, w[at]);
                    for inverse in [PanelInverse::Matrix(&r_inv), known] {
                        panel.add_equations(inverse, &mut h, &mut g);
                        panel.add_outer_score(inverse, w[at] * w[at], &mut meat);
                    }
                }
                // The bits of what is not a number depend on the order of its factors.
                let bits = |v: &f64| if v.is_nan() { 1 } else { v.to_bits() };
                [h, g, meat].concat().iter().map(bits).collect::<Vec<_>>()
            };
            assert!(sums(None) == sums(columns.as_ref()), "{only_plain}");
        }
        let ln_factorial = ln_factorials(&y);
        let prob = |x, columns| XtPoissonFeMl {
            x,
            columns,
            y: &y,
            ln_factorial: &ln_factorial,
            w: &w,
            off: &off,
            panels: &panels,
            px,
        };
        let (plain, few) = (prob(&all, None), prob(&few, columns));
        let pooled = |rows| PooledPoissonMl {
            x: &x,
            rows,
            y: &y,
            ln_factorial: &ln_factorial,
            w: &w,
            off: &off,
            px,
            shares: PanelShares::new(1, (0..n).map(|_| 1), 1, |rows| rows),
        };
        let (plain_start, start) = (pooled(&all), pooled(few.x));
        for scale in [0.0, 0.8, -30.0, 1e70] {
            let b: Vec<f64> = (0..px).map(|j| wave(j + 1, 1.1) * scale).collect();
            let derivs = |prob: &dyn MlProblem| {
                let MlDerivs { ll, grad, neg_h } = prob.derivs(&b);
                [vec![ll, prob.loglik(&b)], grad, neg_h].concat()
            };
            let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&derivs(&plain)), bits(&derivs(&few)), "scale {scale}");
            assert_eq!(bits(&plain.panel_scores(&b)), bits(&few.panel_scores(&b)));
            assert_eq!(bits(&derivs(&plain_start)), bits(&derivs(&start)));
        }
    }
}

#[cfg(test)]
mod xtnbreg_tests {
    use super::*;

    /// The second derivatives of a small case, computed with 50 digits.
    #[test]
    fn second_derivatives_are_exact() {
        let x = [
            1.0, 0.5, 1.0, -1.25, 1.0, 2.0, 1.0, 0.25, 1.0, -0.5, 1.0, 1.5,
        ];
        let y = [0.0, 3.0, 70.0, 1.0, 0.0, 5.0];
        let panels = [0..3, 3..6].map(|rows| PanelGroup {
            key: FeKeyAtom::Int(rows.start as i64),
            label: String::new(),
            rows: rows.collect(),
            times: Vec::new(),
        });
        let of = |random: bool, b: &[f64]| {
            let ml = XtNbregMl {
                random,
                x: &x,
                y: &y,
                ln_factorial: &ln_factorials(&y),
                w: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                off: &[0.0; 6],
                panels: &panels,
                px: 2,
                shares: PanelShares::new(1, [3, 3].into_iter(), 1, |rows| rows),
            };
            ml.derivs(b)
        };
        let check = |found: &MlDerivs, ll: f64, upper: &[&[f64]]| {
            assert!((found.ll / ll - 1.0).abs() < 2e-13, "{} {ll}", found.ll);
            let p = upper.len();
            for (a, row) in upper.iter().enumerate() {
                for (c, &exact) in (a..).zip(*row) {
                    for own in [found.neg_h[a * p + c], found.neg_h[c * p + a]] {
                        assert!((own / exact - 1.0).abs() < 2e-13, "{a} {c}: {own} {exact}");
                    }
                }
            }
        };
        check(
            &of(true, &[0.25, -0.75, 1.25, 2.5]),
            -37.665_699_614_780_43,
            &[
                &[
                    12.533_724_816_846_33,
                    -9.627_447_842_850_642,
                    -4.643_566_209_498_655,
                    3.912_662_464_918_435,
                ],
                &[
                    11.370_694_087_274_47,
                    1.363_681_172_089_179_4,
                    -0.448_107_837_209_795_15,
                ],
                &[6.634_194_912_515_794, -4.477_768_441_470_362],
                &[3.433_148_484_155_101],
            ],
        );
        check(
            &of(false, &[0.25, -0.75]),
            -24.972_043_473_027_355,
            &[
                &[8.091_350_914_134_146, -9.365_790_998_472_235],
                &[12.510_314_362_537_312],
            ],
        );
    }

    /// The gradient has the bits of the plain formulas, and the second derivatives are its slopes.
    #[test]
    fn derivatives_belong_together() {
        let (n, n_panels) = (150, 23);
        let wave = |i: usize, f: f64| (i as f64 * f).sin();
        let panels: Vec<PanelGroup> = (0..n_panels)
            .map(|g| PanelGroup {
                key: FeKeyAtom::Int(g as i64),
                label: g.to_string(),
                // One long panel, and rows that do not lie side by side
                rows: (0..n)
                    .filter(|i| {
                        if i % 2 == 0 {
                            g == 4
                        } else {
                            i % n_panels == g
                        }
                    })
                    .collect(),
                times: Vec::new(),
            })
            .filter(|pg| !pg.rows.is_empty())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| [0.0, 1.0, 3.0, 0.0, 64.0, 65.0, 2.5, 2000.0][i * 7 % 8])
            .collect();
        let mut w = vec![1.0; n];
        for (g, pg) in panels.iter().enumerate() {
            pg.rows.iter().for_each(|&i| w[i] = 1.0 + g as f64 / 7.0);
        }
        let off: Vec<f64> = (0..n).map(|i| [0.0, -0.0, 0.3][i % 3]).collect();
        let ln_factorial = ln_factorials(&y);
        for (px, scale) in [0, 1, 3, 4, 5, 7, 16, 21, 38]
            .into_iter()
            .flat_map(|px| [(px, 0.0), (px, 0.4), (px, 90.0)])
        {
            let x: Vec<f64> = (0..n * px)
                .map(|i| if i % 5 == 0 { 0.0 } else { wave(i, 0.7) })
                .collect();
            for random in [true, false] {
                let ml = XtNbregMl {
                    random,
                    x: &x,
                    y: &y,
                    ln_factorial: &ln_factorial,
                    w: &w,
                    off: &off,
                    panels: &panels,
                    px,
                    shares: PanelShares::new(1, panels.iter().map(|_| 1), 1, |rows| rows),
                };
                let p = ml.dim();
                let b: Vec<f64> = (0..p).map(|j| wave(j + 1, 1.1) * scale).collect();
                let plain = |b: &[f64]| {
                    let mut g = vec![0.0; p];
                    for pg in &panels {
                        let lam = |&i: &usize| {
                            let xb = x[i * px..].iter().zip(&b[..px]).map(|(x, b)| x * b);
                            (off[i] + xb.sum::<f64>()).clamp(-25.0, 25.0).exp()
                        };
                        let lams: Vec<f64> = pg.rows.iter().map(lam).collect();
                        let sum_lam = lams.iter().fold(0.0, |sum, lam| sum + lam);
                        let sum_y = pg.rows.iter().fold(0.0, |sum, &i| sum + y[i]);
                        let wp = w[pg.rows[0]];
                        let mut d_sum = -digamma_diff(sum_y, sum_lam);
                        if random {
                            let [r, s] = [b[px].exp(), b[px + 1].exp()];
                            d_sum = -digamma_diff(s + sum_y, r + sum_lam);
                            g[px] += wp * r * (digamma_diff(s, r) + d_sum);
                            let d_s = -digamma_diff(sum_lam + sum_y, r + s);
                            g[px + 1] += wp * s * (digamma_diff(sum_y, s) + d_s);
                        }
                        for (&i, lam) in pg.rows.iter().zip(lams) {
                            let d = wp * lam * (d_sum + digamma_diff(y[i], lam));
                            for (g, x) in g[..px].iter_mut().zip(&x[i * px..]) {
                                *g += d * x;
                            }
                        }
                    }
                    g
                };
                let plain_ll = |pg: &PanelGroup| {
                    let [mut sum_lam, mut sum_y, mut inner] = [0.0; 3];
                    for &i in &pg.rows {
                        let xb = x[i * px..].iter().zip(&b[..px]).map(|(x, b)| x * b);
                        let lam = (off[i] + xb.sum::<f64>()).clamp(-25.0, 25.0).exp();
                        sum_lam += lam;
                        sum_y += y[i];
                        inner += ln_gamma_diff(y[i], lam) - ln_gamma(y[i] + 1.0);
                    }
                    let own = if random {
                        let [r, s] = [b[px], b[px + 1]].map(|ln| ln.clamp(-25.0, 25.0).exp());
                        ln_beta(r + sum_lam, s + sum_y) - ln_beta(r, s) + inner
                    } else {
                        ln_gamma(sum_y + 1.0) - ln_gamma_diff(sum_y, sum_lam) + inner
                    };
                    w[pg.rows[0]] * own
                };
                let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let lls: Vec<f64> = panels.iter().map(plain_ll).collect();
                assert_eq!(bits(&ml.panel_lls(&b)), bits(&lls), "{px} {scale} {random}");
                let found = ml.derivs(&b);
                if !random || scale < 25.0 {
                    assert_eq!(bits(&found.grad), bits(&plain(&b)), "{px} {scale} {random}");
                }
                assert!(found.neg_h.iter().all(|h| h.is_finite()));
                if scale < 25.0 {
                    let slopes = neg_hessian_from_grad(&b, |b| ml.derivs(b).grad);
                    let largest = slopes.iter().fold(1.0, |most: f64, h| most.max(h.abs()));
                    for (own, slope) in found.neg_h.iter().zip(&slopes) {
                        let apart = (own - slope).abs();
                        assert!(
                            apart < 1e-7 * largest,
                            "{px} {scale} {random}: {own} {slope}"
                        );
                    }
                }
            }
        }
    }
}
