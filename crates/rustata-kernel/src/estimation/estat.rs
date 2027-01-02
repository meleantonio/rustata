//! Pure-Rust `estat` dispatcher, black-box verified against StataNow/SE 19.5.
//!
//! - `estat ic [, n(#)]`: `r(S)` (`1 x 6`, row `.`, columns `N ll0 ll df AIC BIC`) from `e(N)`,
//!   `e(ll_0)`, `e(ll)` and `e(rank)`; no `e(ll)` is `_rc = 321`.
//! - `estat vce [, correlation]`: `r(V)` (the covariance or correlation matrix of `e(V)`).
//! - `estat summarize [, noweights]`: `r(stats)` (`mean sd min max`) of the dependent variable
//!   and the regressors over `e(sample)`, weighted like the model, plus an unweighted `_weight`
//!   row.
//! - After `ivregress`: `estat firststage` (`r(mineig)` Cragg–Donald, `r(singleresults)` /
//!   `r(multiresults)` Shea partial R²), `estat overid` (Sargan / Basmann / score, LIML
//!   Anderson–Rubin / Basmann F, GMM Hansen J), `estat endog [varlist]` (Durbin / Wu–Hausman,
//!   robust score / regression F, GMM C).
//! - Other subcommands are `_rc = 199`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rustata_mata::vectors::{add_scaled, dot, set_products};

use crate::commands::result_tables::{
    MatrixStyle, SummaryCells, SummaryHeader, SummaryTerm, estimation_summary, first_stage,
    information_criteria, named_matrix, shea_partial_r2, show, test_lines, weak_instruments,
};
use crate::commands::vars_egen::lookup_value_label;
use crate::commands::weak_instrument_values;
use crate::dataset::ts_ops::{
    canonical_term, is_ts_column_name, materialize_ts_columns, with_ts_columns,
};
use crate::dataset::types::stata_f64_sort_key;
use crate::dataset::{ColumnData, PackedDouble, StataDataset, StataNum, StataVariable};
use crate::estimation::WeightKind;
use crate::estimation::design_column::DesignColumn;
use crate::estimation::factor::{
    DesignRows, FactorAtom, FittedComponent, FittedDesignSpec, InteractionTerm, UnseenLevelPolicy,
    borrow_finite_column, expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::gram::{screen_collinear_sequential, stream_uncentered_gram};
use crate::estimation::hac::lag_partners;
use crate::estimation::ivregress::{
    IvEstimator, IvSetup, MomentSpec, cholesky, mat_vec_rect, moment_sum, prepare_iv, small_factor,
    split_iv_clause,
};
use crate::estimation::lagged::{Periods, values_at};
use crate::estimation::ml_common::{
    COLLINEAR_TOL, abbrev, chi2_tail, cluster_groups, cross, cross_vec, f_tail, in_key_order,
    invert, invert_sym, matmul, sym_eigen, sym_invsym_pivoted, symmetrize, transpose, wald_invsym,
};
use crate::estimation::result::EstimationResult;
use crate::estimation::sample::SampleIndexMap;
use crate::estimation::survival::{SweptRecords, log_frailties};
use crate::estimation::timeseries::{
    DeclaredSeries, PraisVce, SeriesKey, UR_PERFECT, kept_panels, not_one_panel, numbers,
    panel_numbers, prais_ols, prais_variance, read_call, time_not_set, tsset_names, ur_kept,
};
use crate::estimation::xb_rows::Covariance;
use crate::parallel::{CHUNK_SIZE, for_each_task};
use crate::runtime::ado_loader::split_option_tokens;
use crate::runtime::expr_ext::parse_display_format;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

/// Execute `estat subcommand [...]`.  A failing `estat` leaves nothing in `r()`.
pub fn exec_estat(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let done = exec_estat_subcommand(session, rest);
    if done.is_err() {
        session.r_returns_mut().clear();
    }
    done
}

fn exec_estat_subcommand(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let rest = rest.trim();
    let split_idx = rest.find(|c: char| c.is_whitespace() || c == ',');
    let (sub, args) = match split_idx {
        Some(idx) if rest.as_bytes()[idx] == b',' => (&rest[..idx], rest[idx..].trim()),
        Some(idx) => (&rest[..idx], rest[idx..].trim()),
        None => (rest, ""),
    };
    let sub_l = sub.to_ascii_lowercase();
    let args = args.to_string();
    if session.e_returns().get_macro("cmd").is_none() {
        return Err(no_estimates());
    }
    if sub_l.is_empty() {
        // A syntax error for `estat ,` and after the commands that summarize variables.
        let e = session.e_returns();
        let summary = ["mean", "proportion", "ratio", "total"].map(Some);
        let refused = match e.get_macro("cmd") {
            Some("xtreg") => false,
            cmd => {
                !rest.is_empty() || summary.contains(&cmd) || e.get_macro("prefix") == Some("svy")
            }
        };
        let rc = if refused { 198 } else { 321 };
        return Err(SessionError::runtime(rc, "subcommand required"));
    }
    if sub_l == "ic" {
        estat_ic(session, &args)
    } else if sub_l == "vce" {
        estat_vce(session, &args)
    } else if abbrev(&sub_l, "summarize", 2) {
        estat_summarize(session, &args)
    } else if abbrev(&sub_l, "firststage", 5) {
        estat_firststage(session, &args)
    } else if sub_l == "overid" {
        estat_overid(session, &args)
    } else if abbrev(&sub_l, "endogenous", 5) {
        estat_endog(session, &args)
    } else if sub_l == "vif" {
        estat_vif(session, &args, false)
    } else if abbrev(&sub_l, "hettest", 4) {
        estat_hettest(session, &args)
    } else if abbrev(&sub_l, "imtest", 3) {
        estat_imtest(session, &args)
    } else if abbrev(&sub_l, "phtest", 3) {
        estat_phtest(session, &args)
    } else if abbrev(&sub_l, "ovtest", 3) {
        estat_ovtest(session, &args)
    } else if abbrev(&sub_l, "bgodfrey", 3) {
        estat_bgodfrey(session, &args)
    } else if abbrev(&sub_l, "durbinalt", 3) {
        estat_durbinalt(session, &args)
    } else if abbrev(&sub_l, "bootstrap", 4) {
        estat_bootstrap(session, &args)
    } else if abbrev(&sub_l, "classification", 4) {
        estat_classification(session, &args)
    } else if sub_l == "gof" {
        estat_gof(session, &args)
    } else if abbrev(&sub_l, "dwatson", 3) {
        estat_dwatson(session, &args)
    } else if sub_l == "kmo" {
        estat_kmo(session, &args)
    } else if abbrev(sub.trim_end_matches(','), "common", 3) {
        estat_common(session, &args)
    } else if sub.trim_end_matches(',') == "icc" {
        estat_icc(session, &args)
    } else if sub.trim_end_matches(',') == "sd" {
        let e = session.e_returns();
        match e.get_macro("cmd").unwrap_or("") {
            "mean" => estat_sd_of_means(session, &args),
            "proportion" | "ratio" | "total" => Err(no_estimates()),
            "tabulate" => Err(SessionError::runtime(198, "invalid subcommand sd")),
            _ if e.get_macro("prefix") == Some("svy") => Err(no_estimates()),
            _ => crate::estimation::mixed_effects::estat_sd(session, &args),
        }
    } else if abbrev(&sub_l, "abond", 3) {
        estat_abond(session, &args)
    } else if abbrev(&sub_l, "sargan", 3) {
        estat_sargan(session, &args)
    } else if abbrev(sub.trim_end_matches(','), "residuals", 3) {
        estat_residuals(session, &args)
    } else if abbrev(sub.trim_end_matches(','), "teffects", 3) {
        estat_teffects(session, &args)
    } else if abbrev(sub, "eqgof", 3) {
        estat_eqgof(session, &args)
    } else if abbrev(sub.trim_end_matches(','), "mindices", 2) {
        estat_mindices(session, &args)
    } else if KNOWN_UNIMPLEMENTED.contains(&sub_l.as_str()) {
        Err(SessionError::not_implemented(format!(
            "estat {sub} is not implemented"
        )))
    } else {
        Err(SessionError::runtime(
            321,
            format!("invalid subcommand {sub}"),
        ))
    }
}

/// Valid Stata `estat` subcommands (for some estimator) this engine does not implement.
const KNOWN_UNIMPLEMENTED: &[&str] = &[
    "szroeter",
    "archlm",
    "esize",
    "concordance",
    "group",
    "wcorrelation",
    "lcmean",
    "lcprob",
    "sbknown",
    "sbsingle",
    "sbcusum",
    "mfx",
    "eform",
    "framework",
    "gofstat",
    "loadings",
    "smc",
    "structure",
    "anti",
    "rotatecompare",
];

/// The error of a command that needs the rows of `e(sample)` when none is left.
pub(crate) fn lost_sample(rc: i32) -> SessionError {
    SessionError::runtime(rc, "no observations of the estimation sample in the data")
}

/// The rows of `e(sample)`, or the error `rc`: `use` and a dropped `_est_<name>` take them away
/// (black-box).
fn sample_mask(session: &mut StataSession, rc: i32) -> Result<Vec<bool>, SessionError> {
    session.materialize_deferred_esample();
    let n = session.dataset().n_obs();
    let rows = session.e_sample();
    let rows = rows.filter(|rows| rows.len() == n && rows.contains(&true));
    Ok(rows.ok_or_else(|| lost_sample(rc))?.to_vec())
}

fn no_estimates() -> SessionError {
    SessionError::runtime(301, "last estimates not found")
}

/// `estat sd` after `mean` and `svy: mean`: the standard deviations of the variables, from the
/// variances that their means have in a simple random sample.
fn estat_sd_of_means(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main, options) = split_args(args);
    if !main.is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    // Every option can be negated and be given once; `verbose` and `legend` change nothing here.
    let mut given: Vec<(&str, bool)> = Vec::new();
    for option in split_option_tokens(options) {
        let name = option.name.as_str();
        let (positive, on) = match name.strip_prefix("no") {
            Some(rest) => (rest, false),
            None => (name, true),
        };
        let full = [
            ("variance", 3),
            ("srssubpop", 3),
            ("verbose", 4),
            ("legend", 1),
        ]
        .into_iter()
        .find(|&(full, min)| abbrev(positive, full, min) && option.arg.is_none())
        .filter(|(full, _)| given.iter().all(|(other, _)| other != full))
        .ok_or_else(|| SessionError::option_not_allowed(name))?;
        given.push((full.0, on));
    }
    let own = given.contains(&("srssubpop", true));
    let show_variances = given.contains(&("variance", true));

    let e = session.e_returns();
    let vce = e.get_macro("vce").unwrap_or("");
    let grouped = e.get_macro("over").is_some() || e.get_macro("subpop").is_some();
    let plain = e.get_macro("prefix") != Some("svy");
    if own && !grouped || plain && matches!(vce, "bootstrap" | "jackknife") {
        let message = "option srssubpop and replication variances are not allowed here";
        return Err(SessionError::runtime(322, message));
    }
    let first = |names: &[&str]| names.iter().find_map(|name| e.get_matrix(name));
    let number = |m: &StataMatrix, at: usize| match m.values.get(at) {
        Some(MatrixCell::Finite(x)) => *x,
        _ => f64::NAN,
    };
    let b = first(&["b"]).ok_or_else(no_estimates)?.clone();
    let variances: Vec<f64> = if let Some(sd) = first(&["sd"]) {
        (0..b.cols).map(|j| number(sd, j).powi(2)).collect()
    } else {
        let v = if own {
            first(&["V_srssubwr", "V_srssub", "V_srs", "V"])
        } else {
            first(&["V_srswr", "V_srs", "V"])
        };
        // Frequency weights count as observations.
        let rows = if plain {
            first(&["_N_subp", "_N"])
        } else {
            first(&["_N"])
        };
        let (v, rows) = v.zip(rows).ok_or_else(no_estimates)?;
        (0..b.cols)
            .map(|j| number(v, j * v.cols + j) * number(rows, j))
            .collect()
    };
    let sds: Vec<f64> = variances.iter().map(|v| v.sqrt()).collect();
    let means: Vec<f64> = (0..b.cols).map(|j| number(&b, j)).collect();
    let row = |values: &[f64]| {
        let mut row = b.clone();
        row.row_stripes = vec![(String::new(), "y1".to_string())];
        row.values = values.iter().map(|&v| cell(v)).collect();
        row
    };
    let (label, shown) = if show_variances {
        ("Variance", &variances)
    } else {
        ("Std. dev.", &sds)
    };
    let mut lines = vec![
        String::new(),
        format!("{:>24} | {:>10} {label:>11}", "", "Mean"),
    ];
    for (j, (eq, name)) in b.col_stripes.iter().enumerate() {
        let label = format!("{eq}:{name}");
        let [mean, spread] = [means[j], shown[j]].map(|x| format!("{x:.7}"));
        lines.push(format!(
            "{:>24} | {mean:>10} {spread:>11}",
            label.trim_start_matches(':')
        ));
    }
    let (mean, sd, variance) = (row(&means), row(&sds), row(&variances));
    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix("mean", mean);
    r.set_matrix("sd", sd);
    r.set_matrix("variance", variance);
    if own {
        r.set_macro("srssubpop", "srssubpop");
    }
    for line in lines {
        session.write_output_line(&line);
    }
    Ok(())
}

fn e_scalar(session: &StataSession, name: &str) -> Option<f64> {
    match session.e_returns().get_scalar(name) {
        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
        _ => None,
    }
}

fn cell(v: f64) -> MatrixCell {
    if v.is_finite() {
        MatrixCell::Finite(v)
    } else {
        MatrixCell::Missing(StataMissing::Dot)
    }
}

fn plain_matrix(rows: &[String], cols: &[String], vals: &[f64]) -> StataMatrix {
    StataMatrix::new(
        rows.len(),
        cols.len(),
        rows.iter().map(|r| (String::new(), r.clone())).collect(),
        cols.iter().map(|c| (String::new(), c.clone())).collect(),
        vals.iter().map(|&v| cell(v)).collect(),
    )
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_string()).collect()
}

fn split_args(args: &str) -> (&str, &str) {
    let (a, b) = crate::commands::split_options(args);
    (a.trim(), b.trim())
}

// ---------------------------------------------------------------------------------------------
// estat ic / vce / summarize
// ---------------------------------------------------------------------------------------------

fn estat_ic(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (_, opts) = split_args(args);
    let mut n_override = None;
    for opt in split_option_tokens(opts) {
        let lower = opt.name.to_ascii_lowercase();
        if lower == "n" && opt.arg.is_some() {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            n_override = Some(
                raw.parse::<f64>()
                    .map_err(|_| SessionError::syntax(format!("n({raw}) invalid")))?,
            );
        } else if lower == "all" {
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let Some(ll) = e_scalar(session, "ll") else {
        return Err(SessionError::runtime(
            321,
            "estat ic not valid: e(ll) not found",
        ));
    };
    let n = n_override
        .or_else(|| e_scalar(session, "N"))
        .unwrap_or(f64::NAN);
    let ll0 = e_scalar(session, "ll_0").unwrap_or(f64::NAN);
    // Parameters are counted by `e(rank)`, else by the rank of `e(V)`: none after an empty-RHS
    // `clogit`. `factor` posts neither and counts its free loadings in `e(df_m)`.
    let df = if session.e_returns().get_macro("cmd") == Some("factor") {
        e_scalar(session, "df_m")
    } else {
        e_scalar(session, "rank").or_else(|| {
            let rank = |v: &StataMatrix| {
                let value = |cell: &MatrixCell| match cell {
                    MatrixCell::Finite(x) => *x,
                    MatrixCell::Missing(_) => f64::NAN,
                };
                let cells: Vec<f64> = v.values.iter().map(value).collect();
                sym_invsym_pivoted(&cells, v.rows).1
            };
            Some(session.e_returns().get_matrix("V").map_or(0, rank) as f64)
        })
    }
    .unwrap_or(f64::NAN);
    let aic = -2.0 * ll + 2.0 * df;
    let bic = -2.0 * ll + n.ln() * df;
    session.r_returns_mut().clear();
    session.r_returns_mut().set_matrix(
        "S",
        plain_matrix(
            &names(&["."]),
            &names(&["N", "ll0", "ll", "df", "AIC", "BIC"]),
            &[n, ll0, ll, df, aic, bic],
        ),
    );
    let name = session
        .e_returns()
        .get_macro("_estimates_name")
        .unwrap_or(".")
        .to_string();
    let rows = [(name, [n, ll0, ll, df, aic, bic])];
    session.write_output_line(&information_criteria(&rows, n_override.is_some()));
    Ok(())
}

fn estat_vce(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main, opts) = split_args(args);
    let mut corr = false;
    let (mut block, mut diag, mut lines) = (false, false, true);
    let mut format: Option<String> = None;
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    for opt in split_option_tokens(opts) {
        let lower = opt.name.to_ascii_lowercase();
        if abbrev(&lower, "correlation", 3) || lower == "rho" {
            corr = true;
        } else if abbrev(&lower, "covariance", 3) {
            corr = false;
        } else if lower == "block" {
            block = true;
        } else if lower == "diag" {
            diag = true;
        } else if lower == "nolines" {
            lines = false;
        } else if abbrev(&lower, "format", 3) {
            format = opt.arg.map(|arg| arg.trim().to_string());
        } else if abbrev(&lower, "equation", 2) {
            return Err(SessionError::not_implemented(
                "estat vce, equation() is not implemented",
            ));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let Some(v) = session.e_returns().get_matrix("V").cloned() else {
        return Err(SessionError::runtime(321, "e(V) not found"));
    };
    let mut out = v.clone();
    if corr {
        let k = v.rows;
        let val = |c: &MatrixCell| match c {
            MatrixCell::Finite(x) => *x,
            _ => f64::NAN,
        };
        let diag: Vec<f64> = (0..k).map(|i| val(&v.values[i * k + i])).collect();
        for i in 0..k {
            for j in 0..k {
                let d = (diag[i] * diag[j]).sqrt();
                let r = if d > 0.0 {
                    val(&v.values[i * k + j]) / d
                } else {
                    f64::NAN
                };
                out.values[i * k + j] = cell(r);
            }
        }
    }
    let table = session.output_enabled().then(|| {
        let format = format
            .filter(|format| parse_display_format(format).is_some())
            .unwrap_or_else(|| if corr { "%8.4f" } else { "%10.0g" }.to_string());
        let style = MatrixStyle {
            corner: "e(V)",
            format: &format,
            indent: 0,
            line_size: session.linesize(),
            lines_between_equations: lines,
            lower: true,
        };
        vce_tables(session, &v, &out, corr, block, diag, &style)
    });
    let out = drop_base(session, &out);
    session.r_returns_mut().clear();
    session.r_returns_mut().set_matrix("V", out);
    if let Some(table) = table {
        session.write_output_line(&table);
    }
    Ok(())
}

/// Which coefficients of a model are base levels, empty cells or omitted for another reason.
struct CoefficientStates {
    /// What the design of the model says, by name.
    design: BTreeMap<String, SummaryCells>,
    /// The terms of every equation, each with its variables in alphabetical order.
    terms: BTreeSet<(String, Vec<String>)>,
}

/// The variables of a coefficient, and what the small letters before each one say: whether it is a
/// factor at its base level, and whether it is omitted.
fn variables_of(name: &str) -> impl Iterator<Item = (String, bool, bool)> {
    name.split('#').map(|part| {
        let (operators, var) = part.rsplit_once('.').unwrap_or(("", part));
        let marks = operators.trim_start_matches(|c: char| c.is_ascii_digit());
        let level = marks.len() < operators.len();
        let series = marks.trim_start_matches(|c: char| c.is_ascii_lowercase());
        let marks = &marks[..marks.len() - series.len()];
        let kind = if level { "i" } else { "c" };
        let at_base = level && marks.contains('b') && !marks.contains("bn");
        (
            format!("{kind}{series}.{var}"),
            at_base,
            marks.contains('o'),
        )
    })
}

/// The name of a coefficient without the small letters that mark bases, omitted and continuous
/// variables.
fn without_marks(name: &str) -> String {
    let part = |part: &str| {
        let (operators, var) = part.rsplit_once('.').unwrap_or(("", part));
        operators.replace(|c: char| c.is_ascii_lowercase(), "") + "." + var
    };
    name.split('#').map(part).collect::<Vec<_>>().join("#")
}

/// The term of a coefficient without the variables that `left_out` names by position.
fn term_of(name: &str, left_out: &dyn Fn(usize) -> bool) -> Vec<String> {
    let mut term: Vec<String> = (variables_of(name).enumerate())
        .filter(|(at, _)| !left_out(*at))
        .map(|(_, (variable, ..))| variable)
        .collect();
    term.sort();
    term
}

impl CoefficientStates {
    fn new<'a>(
        session: &StataSession,
        stripes: impl IntoIterator<Item = &'a (String, String)>,
    ) -> Self {
        let columns = session.active_estimation().map(|est| &est.design.columns);
        let state = |c: &crate::estimation::factor::FittedColumnSpec| match c {
            c if c.is_empty => Some(SummaryCells::Empty),
            c if c.is_base => Some(SummaryCells::Base),
            c if c.is_omitted => Some(SummaryCells::Omitted),
            _ => None,
        };
        let design = (columns.into_iter().flatten())
            .filter_map(|c| Some((c.stripe.1.clone(), state(c)?)))
            .collect();
        let terms = (stripes.into_iter())
            .map(|(equation, name)| (equation.clone(), term_of(name, &|_| false)))
            .collect();
        CoefficientStates { design, terms }
    }

    /// `None` for an estimated coefficient. A cell of a product is a base level if the factors at
    /// their base can be left out of it: `1b.g#1.h` in `h g#h`, but not in `g#h`.
    fn of(&self, (equation, name): &(String, String)) -> Option<SummaryCells> {
        let design = self.design.get(name).copied();
        if design == Some(SummaryCells::Empty) {
            return design;
        }
        let variables: Vec<_> = variables_of(name).collect();
        let bases: Vec<usize> = (0..variables.len().min(16))
            .filter(|&i| variables[i].1)
            .collect();
        let base = !bases.is_empty()
            && (bases.len() == variables.len()
                || (1..1usize << bases.len()).any(|some| {
                    let left_out = |at| {
                        (bases.iter().position(|&b| b == at)).is_some_and(|b| some >> b & 1 == 1)
                    };
                    (self.terms).contains(&(equation.clone(), term_of(name, &left_out)))
                }));
        match variables.iter().any(|v| v.2) {
            _ if base => Some(SummaryCells::Base),
            true => Some(SummaryCells::Omitted),
            false => design.filter(|_| bases.is_empty()),
        }
    }
}

/// The tables of `estat vce`: the matrix of all coefficients but base levels, or one for every
/// equation (`diag`) or every pair of equations (`block`).
fn vce_tables(
    session: &StataSession,
    v: &StataMatrix,
    shown: &StataMatrix,
    corr: bool,
    block: bool,
    diag: bool,
    style: &MatrixStyle,
) -> String {
    let k = v.cols;
    let states = CoefficientStates::new(session, &v.col_stripes);
    let keep: Vec<usize> = (0..k)
        .filter(|&j| states.of(&v.col_stripes[j]) != Some(SummaryCells::Base))
        .collect();
    let fixed = |j: usize| v.values[j * k + j] == MatrixCell::Finite(0.0);
    let value = |i: usize, j: usize| match corr && (fixed(i) || fixed(j)) {
        true => MatrixCell::Missing(StataMissing::Dot),
        false => shown.values[i * k + j],
    };
    let part = |rows: &[usize], cols: &[usize], equations: bool| {
        let names = |of: &[usize]| -> Vec<(String, String)> {
            let name = |&j: &usize| {
                let (equation, name) = &v.col_stripes[j];
                let equation = if equations { equation.as_str() } else { "" };
                // `bn` marks a factor without a base.
                let name = name.replace("bn.", ".").replace("bno.", "o.");
                (equation.to_string(), name)
            };
            of.iter().map(name).collect()
        };
        let values = (rows.iter())
            .flat_map(|&i| cols.iter().map(move |&j| (i, j)))
            .map(|(i, j)| value(i, j))
            .collect();
        StataMatrix::new(rows.len(), cols.len(), names(rows), names(cols), values)
    };
    let command = session.e_returns().get_macro("cmd").unwrap_or("");
    let name = if corr { "Correlation" } else { "Covariance" };
    let mut out = format!("\n{name} matrix of coefficients of {command} model\n");
    if !block && !diag {
        return out + &named_matrix(&part(&keep, &keep, true), style);
    }
    let style = MatrixStyle {
        corner: "",
        indent: 4,
        ..style.clone()
    };
    let mut equations: Vec<(String, Vec<usize>)> = Vec::new();
    for &j in &keep {
        // An extra parameter such as `/lnsigma` is an equation of its own.
        let equation = match (v.col_stripes[j].0.as_str(), &v.col_stripes[j].1) {
            ("", _) => "_".to_string(),
            ("/", name) => format!("/{name}"),
            (equation, _) => equation.to_string(),
        };
        match equations.last_mut() {
            Some((name, columns)) if *name == equation => columns.push(j),
            _ => equations.push((equation, vec![j])),
        }
    }
    let mut tables: Vec<String> = Vec::new();
    for (i, (row, rows)) in equations.iter().enumerate() {
        for (column, cols) in &equations[if diag { i } else { 0 }..=i] {
            let title = match (diag, row == column) {
                (true, _) => format!("  {} matrix of equation {row} ", name.to_lowercase()),
                (_, true) if row == "_" => name.to_string(),
                (_, true) => format!("  {name}s of equation {row}"),
                _ => format!("  {name}s of equation {row} (row) by equation {column} (column)"),
            };
            let table = part(rows, cols, false);
            let n = rows.len();
            // A symmetric block shows its lower triangle, like every symmetric matrix.
            let alike = |a: &MatrixCell, b: &MatrixCell| match (a, b) {
                (MatrixCell::Finite(a), MatrixCell::Finite(b)) => {
                    (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
                }
                (a, b) => a == b,
            };
            let lower = n == cols.len()
                && (0..n).all(|a| {
                    (0..a).all(|b| alike(&table.values[a * n + b], &table.values[b * n + a]))
                });
            let style = MatrixStyle {
                lower,
                ..style.clone()
            };
            tables.push(format!("\n{title}\n{}", named_matrix(&table, &style)));
        }
    }
    out += &tables.join("\n");
    out
}

/// `true` for a base (`1b.g`) or omitted (`o.x`, `2o.g`) coefficient stripe.
fn is_base_or_omitted(name: &str) -> bool {
    name.split('#').any(|c| {
        c.rsplit_once('.').is_some_and(|(ops, _)| {
            let ops = ops.to_ascii_lowercase();
            ops.contains('o')
                || (ops.ends_with('b') && ops.starts_with(|ch: char| ch.is_ascii_digit()))
        })
    })
}

/// `(equation, factor variable)` pairs whose base level (`1b.g`) appears among `stripes`.
fn dropped_base_factors(stripes: &[(String, String)]) -> Vec<(String, String)> {
    stripes
        .iter()
        .filter_map(|(eq, name)| {
            let (ops, var) = name.rsplit_once('.')?;
            (!name.contains('#')
                && ops.ends_with('b')
                && ops[..ops.len() - 1].chars().all(|c| c.is_ascii_digit()))
            .then(|| (eq.clone(), var.to_string()))
        })
        .collect()
}

/// `#bn.var` for the first remaining level of a factor in `pending` (consuming it); `eq = ""`
/// matches any equation.
fn bn_label(pending: &mut Vec<(String, String)>, eq: &str, name: &str) -> Option<String> {
    let (ops, var) = name.rsplit_once('.')?;
    if name.contains('#') || ops.is_empty() || !ops.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let pos = pending
        .iter()
        .position(|(e, v)| (eq.is_empty() || e == eq) && v == var)?;
    let (_, var_name) = pending.remove(pos);
    if eq.is_empty() {
        pending.retain(|(_, v)| v != &var_name);
    }
    Some(format!("{ops}bn.{var}"))
}

/// The level of a factor in a part of a coefficient name, the marks and time-series operators behind
/// it, and the factor with these operators: `(2, "oL", "L.g")` for `2oL.g`.
fn level_of(part: &str) -> Option<(u64, &str, String)> {
    let (ops, var) = part.rsplit_once('.')?;
    let (level, ops) = ops.split_at(ops.chars().take_while(char::is_ascii_digit).count());
    let lags = ops.trim_start_matches("bn").trim_start_matches(['b', 'o']);
    Some((level.parse().ok()?, ops, format!("{lags}.{var}")))
}

/// Black-box Stata 19.5 `estat vce`: base levels are left out, omitted coefficients are not. If two or
/// more levels of a factor are left, and no `#b.` in any equation, the first one is written `#bn.`.
fn drop_base(session: &StataSession, m: &StataMatrix) -> StataMatrix {
    let states = CoefficientStates::new(session, &m.col_stripes);
    let (keep, dropped): (Vec<usize>, Vec<usize>) =
        (0..m.cols).partition(|&j| states.of(&m.col_stripes[j]) != Some(SummaryCells::Base));
    let levels = |columns: &[usize]| -> Vec<(u64, &str, String)> {
        let parts = columns.iter().flat_map(|&j| m.col_stripes[j].1.split('#'));
        parts.filter_map(level_of).collect()
    };
    let is_base = |ops: &str| ops.starts_with('b') && !ops.starts_with("bn");
    let without_base: HashSet<String> = (levels(&dropped).into_iter())
        .filter_map(|(_, ops, factor)| is_base(ops).then_some(factor))
        .collect();
    let mut left: HashMap<String, BTreeSet<u64>> = HashMap::new();
    let mut with_base = HashSet::new();
    for (level, ops, factor) in levels(&keep) {
        if is_base(ops) {
            with_base.insert(factor);
        } else {
            left.entry(factor).or_default().insert(level);
        }
    }
    left.retain(|factor, levels| {
        levels.len() > 1 && without_base.contains(factor) && !with_base.contains(factor)
    });
    let label = |part: &str| {
        let marked = level_of(part).and_then(|(level, ops, factor)| {
            let first = left.get(&factor)?.first() == Some(&level) && !ops.starts_with('b');
            let (_, var) = part.rsplit_once('.')?;
            first.then(|| format!("{level}bn{ops}.{var}"))
        });
        marked.unwrap_or_else(|| part.to_string())
    };
    let stripe = |&j: &usize| {
        let (eq, name) = &m.col_stripes[j];
        let parts: Vec<String> = name.split('#').map(label).collect();
        (eq.clone(), parts.join("#"))
    };
    let stripes: Vec<(String, String)> = keep.iter().map(stripe).collect();
    let k = keep.len();
    let cells = (keep.iter()).flat_map(|&i| keep.iter().map(move |&j| m.values[i * m.cols + j]));
    StataMatrix::new(k, k, stripes.clone(), stripes, cells.collect())
}

fn numeric_at(session: &StataSession, var: &str, row: usize) -> Option<f64> {
    match session
        .dataset()
        .variable(var)
        .and_then(|v| v.data().get_num(row))
    {
        Some(crate::dataset::StataNum::Finite(v)) => Some(v),
        _ => None,
    }
}

/// Mean, standard deviation, minimum and maximum of every column of a fitted design over `rows`,
/// with the arithmetic that [`estat_summarize`] uses for a variable. The rows are read twice, however
/// many columns there are, and no column is stored.
fn design_column_stats(
    design: &mut DesignRows<'_>,
    rows: &[usize],
    weights: Option<&[f64]>,
) -> Result<Vec<[f64; 4]>, SessionError> {
    let weight = |i: usize| weights.map_or(1.0, |w| w[i]);
    let total: f64 = (0..rows.len()).map(weight).sum();
    // Black-box Stata 19.5: r(498) once a regressor of such a model is missing.
    let missing = || SessionError::runtime(498, "missing values among the regressors");
    let mut stats: Vec<[f64; 4]> = Vec::new();
    for (i, &row) in rows.iter().enumerate() {
        let x = design.get(row)?.ok_or_else(missing)?;
        // `Iterator::sum` starts at -0.0.
        stats.resize(x.len(), [-0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY]);
        let w = weight(i);
        for ([sum, _, min, max], &v) in stats.iter_mut().zip(x) {
            *sum += v * w;
            *min = min.min(v);
            *max = max.max(v);
        }
    }
    for [mean, ..] in &mut stats {
        *mean /= total;
    }
    for (i, &row) in rows.iter().enumerate() {
        let x = design.get(row)?.ok_or_else(missing)?;
        let w = weight(i);
        for ([mean, squares, ..], &v) in stats.iter_mut().zip(x) {
            *squares += w * (v - *mean) * (v - *mean);
        }
    }
    for [_, sd, ..] in &mut stats {
        *sd = (*sd / (total - 1.0)).sqrt();
    }
    Ok(stats)
}

fn estat_summarize(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (varlist_raw, opts) = split_args(args);
    let mut noweights = false;
    let mut show_equation = false;
    let (mut show_labels, mut show_header) = (false, true);
    for opt in split_option_tokens(opts) {
        let lower = opt.name.to_ascii_lowercase();
        if abbrev(&lower, "noweights", 4) {
            noweights = true;
        } else if abbrev(&lower, "equation", 2) {
            show_equation = true;
        } else if abbrev(&lower, "labels", 3) {
            show_labels = true;
        } else if abbrev(&lower, "noheader", 5) {
            show_header = false;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let est = session
        .active_estimation()
        .cloned()
        .ok_or_else(|| SessionError::runtime(321, "estat summarize not available"))?;
    let mut vars: Vec<String> = Vec::new();
    for dv in est
        .macros
        .get("depvar")
        .map(String::as_str)
        .unwrap_or(est.depvar.as_str())
        .split_whitespace()
    {
        if !vars.iter().any(|v| v == dv) {
            vars.push(dv.to_string());
        }
    }
    for (eq, name) in &est.stripes {
        if name == "_cons"
            || name.starts_with('/')
            || eq.starts_with('/')
            || is_base_or_omitted(name)
            // Black-box: `arima` leaves out its lag terms, and `L.x` too, but not `L2.x`.
            || (est.cmd == "arima" && (eq.starts_with("ARMA") || name.chars().nth(1) == Some('.')))
        {
            continue;
        }
        if !vars.iter().any(|v| v == name) {
            vars.push(name.clone());
        }
    }
    // The table also has the interactions at the base of a factor, unlike `r(stats)`.
    let states = CoefficientStates::new(session, &est.stripes);
    let at_base: Vec<String> = (est.stripes.iter())
        .filter(|stripe| is_base_or_omitted(&stripe.1) && states.of(stripe).is_none())
        .map(|stripe| stripe.1.clone())
        .collect();
    // Black-box Stata 19.5: base / omitted levels are left out and the first remaining level of
    // such a factor is labelled `#bn.var`.
    let mut pending = dropped_base_factors(&est.stripes);
    let labels: Vec<String> = vars
        .iter()
        .map(|name| bn_label(&mut pending, "", name).unwrap_or_else(|| name.clone()))
        .collect();
    let rows: Vec<usize> = sample_mask(session, 498)?
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect();
    // Weights.
    let wtype = est.macros.get("wtype").cloned();
    let wvar = est
        .macros
        .get("wexp")
        .map(|e| e.trim_start_matches('=').trim().to_string());
    let weights: Option<Vec<f64>> = match (&wtype, &wvar) {
        (Some(_), Some(var)) if !noweights => {
            if session.dataset().variable(var).is_none() {
                return Err(SessionError::not_implemented(
                    "estat summarize with a weight expression is not implemented",
                ));
            }
            Some(
                rows.iter()
                    .map(|&r| numeric_at(session, var, r).unwrap_or(0.0))
                    .collect(),
            )
        }
        _ => None,
    };
    let n = rows.len() as f64;
    let norm: Option<Vec<f64>> = weights.as_ref().map(|w| {
        if wtype.as_deref() == Some("fweight") || wtype.as_deref() == Some("iweight") {
            w.clone()
        } else {
            let s: f64 = w.iter().sum();
            w.iter().map(|x| x * n / s).collect()
        }
    });
    let stats_of = |vals: &[f64], w: Option<&[f64]>| -> [f64; 4] {
        let ones = vec![1.0; vals.len()];
        let w = w.unwrap_or(&ones);
        let sw: f64 = w.iter().sum();
        let mean = vals.iter().zip(w).map(|(x, a)| x * a).sum::<f64>() / sw;
        let ss: f64 = vals
            .iter()
            .zip(w)
            .map(|(x, a)| a * (x - mean) * (x - mean))
            .sum();
        let sd = (ss / (sw - 1.0)).sqrt();
        let min = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        [mean, sd, min, max]
    };
    let mut out_vals: Vec<f64> = Vec::new();
    let mut base_vals: Vec<f64> = Vec::new();
    let mut out_row_stripes: Vec<(String, String)> = Vec::new();
    if est.cmd == "teffects" {
        let vl = varlist_raw.trim();
        if !vl.is_empty() {
            let expanded_str =
                crate::estimation::factor::expand_plain_wildcards(session.dataset(), vl)?;
            let parsed = crate::estimation::factor::parse_factor_varlist(&expanded_str)?;
            let dummy_sample = crate::estimation::sample::SampleIndexMap::from_kept_rows(
                session.dataset().n_obs(),
                rows.clone(),
            );
            let exp = crate::estimation::factor::expand_design_matrix(
                session.dataset(),
                &dummy_sample,
                &parsed,
                "",
                false,
            )?;
            let stripes: Vec<(String, String)> =
                exp.spec.columns.iter().map(|c| c.stripe.clone()).collect();
            let mut pending = dropped_base_factors(&stripes);
            for (c, col_spec) in exp.spec.columns.iter().enumerate() {
                if col_spec.is_omitted {
                    continue;
                }
                let lbl = bn_label(&mut pending, "", &col_spec.stripe.1)
                    .unwrap_or_else(|| col_spec.stripe.1.clone());
                out_row_stripes.push((String::new(), lbl));
                out_vals.extend(stats_of(&exp.full_columns[c], norm.as_deref()));
            }
        } else {
            let dep = est
                .macros
                .get("depvar")
                .cloned()
                .unwrap_or_else(|| est.depvar.clone());
            let tvar = est.macros.get("tvar").cloned().unwrap_or_default();
            let trt_lvl = match est.scalars.get("treated") {
                Some(StataScalar::Float(v)) => *v,
                _ => 1.0,
            };
            let eq_label = if est.macros.get("stat").map(String::as_str) == Some("atet") {
                "ATET"
            } else {
                "ATE"
            };
            if !dep.is_empty() && session.dataset().variable(&dep).is_some() {
                let vals: Vec<f64> = rows
                    .iter()
                    .map(|&r| numeric_at(session, &dep, r).unwrap_or(f64::NAN))
                    .collect();
                out_row_stripes.push((
                    if show_equation {
                        "depvar".to_string()
                    } else {
                        String::new()
                    },
                    dep,
                ));
                out_vals.extend(stats_of(&vals, norm.as_deref()));
            }
            if !tvar.is_empty() && session.dataset().variable(&tvar).is_some() {
                let vals: Vec<f64> = rows
                    .iter()
                    .map(|&r| {
                        numeric_at(session, &tvar, r)
                            .map_or(f64::NAN, |v| if v == trt_lvl { 1.0 } else { 0.0 })
                    })
                    .collect();
                out_row_stripes.push((
                    if show_equation {
                        eq_label.to_string()
                    } else {
                        String::new()
                    },
                    format!(
                        "{}.{tvar}",
                        crate::estimation::ml_common::fmt_value(trt_lvl)
                    ),
                ));
                out_vals.extend(stats_of(&vals, norm.as_deref()));
            }
        }
    } else {
        let mut design_stats: Option<Vec<[f64; 4]>> = None;
        for var in vars.iter().chain(&at_base) {
            let stats = if let Some(column) = session.dataset().variable(var) {
                let value = |&row: &usize| match column.data().get_num(row) {
                    Some(StataNum::Finite(v)) => v,
                    _ => f64::NAN,
                };
                let vals: Vec<f64> = rows.iter().map(value).collect();
                stats_of(&vals, norm.as_deref())
            } else if let Some(c) = est.stripes.iter().position(|s| &s.1 == var) {
                if design_stats.is_none() {
                    check_design_levels(session.dataset(), &est.design, &rows)?;
                    let mut design = est.design.rows(session.dataset());
                    design_stats = Some(design_column_stats(&mut design, &rows, norm.as_deref())?);
                }
                let of_column = design_stats.as_ref().and_then(|stats| stats.get(c));
                of_column.copied().unwrap_or([f64::NAN; 4])
            } else {
                return Err(SessionError::not_implemented(format!(
                    "estat summarize for {var} is not implemented"
                )));
            };
            out_vals.extend(stats);
        }
        base_vals = out_vals.split_off(4 * vars.len());
        // Black-box: after `arima` the rows have equations.
        let equation = |row| match (est.cmd == "arima", row) {
            (false, _) => String::new(),
            (true, 0) => "depvar".to_string(),
            (true, _) => est.design.equation.clone(),
        };
        let labels = labels.into_iter().enumerate();
        out_row_stripes = labels.map(|(row, r)| (equation(row), r)).collect();
    }
    let table = session.output_enabled().then(|| {
        let rows_of = |names: &[String]| -> Vec<(String, [f64; 4])> {
            let values = out_vals.chunks(4).chain(base_vals.chunks(4));
            (names.iter().zip(values))
                .map(|(name, four)| (name.clone(), std::array::from_fn(|s| four[s])))
                .collect()
        };
        let teffects = est.cmd == "teffects";
        let terms = match teffects {
            true => {
                let names: Vec<String> = out_row_stripes.iter().map(|s| s.1.clone()).collect();
                let mut terms = summary_terms(session, &est, &rows_of(&names), false);
                for (term, (equation, _)) in terms.iter_mut().zip(&out_row_stripes) {
                    term.equation.clone_from(equation);
                }
                terms
            }
            false => {
                let by_equation = show_equation || est.cmd == "arima";
                let names = [&vars[..], &at_base].concat();
                summary_terms(session, &est, &rows_of(&names), by_equation)
            }
        };
        let macros = session.e_returns();
        let clusters = macros.get_macro("clustvar").and_then(|name| {
            cluster_sizes(session, name, &rows, wtype.as_deref(), wvar.as_deref())
        });
        let header = SummaryHeader {
            command: macros.get_macro("cmd").unwrap_or(""),
            n: e_scalar(session, "N").unwrap_or(n),
            clusters,
        };
        let expression = macros.get_macro("wexp").unwrap_or("").trim();
        estimation_summary(
            show_header.then_some(&header),
            clusters.is_some(),
            &terms,
            show_equation || matches!(est.cmd.as_str(), "arima" | "mvreg"),
            show_labels,
            session.linesize(),
            weights.as_ref().map(|w| (stats_of(w, None), expression)),
        )
    });
    if let Some(w) = &weights {
        out_row_stripes.push((
            if show_equation && est.cmd == "teffects" {
                "weight".to_string()
            } else {
                String::new()
            },
            "_weight".into(),
        ));
        out_vals.extend(stats_of(w, None));
    }
    let col_stripes: Vec<(String, String)> = ["mean", "sd", "min", "max"]
        .iter()
        .map(|s| (String::new(), (*s).to_string()))
        .collect();
    let stats_mat = StataMatrix::new(
        out_row_stripes.len(),
        4,
        out_row_stripes,
        col_stripes,
        out_vals.iter().map(|&v| cell(v)).collect(),
    );
    session.r_returns_mut().clear();
    session.r_returns_mut().set_matrix("stats", stats_mat);
    if let Some(table) = table {
        session.write_output_line(&table);
    }
    Ok(())
}

/// The terms that `estat summarize` shows: the dependent variables and the coefficients of the
/// model with their statistics in `stats`, omitted ones and base levels included.
fn summary_terms(
    session: &StataSession,
    est: &EstimationResult,
    stats: &[(String, [f64; 4])],
    by_equation: bool,
) -> Vec<SummaryTerm> {
    let data = session.dataset();
    let label_of = |var: &str| {
        let label = data.variable(var).and_then(|v| v.label.clone());
        label.unwrap_or_default()
    };
    let term = |equation: &str, name: &str, cells: SummaryCells| {
        let parts = name
            .split('#')
            .map(|part| part.rsplit_once('.').unwrap_or(("", part)));
        let level_labels = (parts.clone())
            .filter_map(|(operators, var)| {
                let end = operators.find(|c: char| !c.is_ascii_digit());
                let level: f64 = operators[..end.unwrap_or(operators.len())].parse().ok()?;
                let text = data
                    .variable(var)
                    .and_then(|v| lookup_value_label(data, v, StataNum::Finite(level)));
                Some(text.map(str::to_string))
            })
            .collect();
        let vars: Vec<&str> = parts.map(|(_, var)| var).collect();
        SummaryTerm {
            equation: equation.to_string(),
            name: name.to_string(),
            level_labels,
            cells,
            label: if let [var] = vars[..] {
                label_of(var)
            } else {
                String::new()
            },
        }
    };
    let several_outcomes = est.cmd == "mvreg";
    let states = CoefficientStates::new(session, &est.stripes);
    let depvars = est.macros.get("depvar").unwrap_or(&est.depvar);
    let is_outcome = |name: &str| depvars.split_whitespace().any(|v| v == name);
    let of_outcomes = if several_outcomes { "yvars" } else { "depvar" };
    let teffects = est.cmd == "teffects";
    let mut terms: Vec<SummaryTerm> = (stats.iter())
        .filter(|(name, _)| teffects || is_outcome(name))
        .map(|(name, values)| term(of_outcomes, name, SummaryCells::Values(*values)))
        .collect();
    if teffects {
        return terms;
    }
    for stripe @ (equation, name) in &est.stripes {
        let lag_of_arima = est.cmd == "arima"
            && (equation.starts_with("ARMA") || name.chars().nth(1) == Some('.'));
        let constant = name.ends_with("_cons");
        if constant || equation.starts_with('/') || name.starts_with('/') || lag_of_arima {
            continue;
        }
        let equation = match equation.as_str() {
            _ if several_outcomes => "xvars",
            "" => "_",
            name => name,
        };
        let state = states.of(stripe);
        // Black-box Stata 19.5: a factor level or a product given twice in an equation is shown
        // once, although it is omitted the second time, as `2o.g` after `2.g`. A variable or a lag
        // is shown again, as omitted.
        let product = name.contains('#') || name.starts_with(|c: char| c.is_ascii_digit());
        let repeated = |t: &SummaryTerm| match t.equation == equation {
            true if product && state.is_some() => without_marks(&t.name) == without_marks(name),
            same => t.name == *name && (same || !by_equation),
        };
        if terms.iter().any(repeated) {
            continue;
        }
        let cells = match state {
            Some(cells) => cells,
            None => match stats.iter().find(|row| row.0 == *name) {
                Some((_, values)) => SummaryCells::Values(*values),
                None => continue,
            },
        };
        terms.push(term(equation, name, cells));
    }
    terms
}

/// How many clusters the estimation sample has, and the smallest, the mean and the largest number
/// of observations in one. `None` without a single cluster variable.
fn cluster_sizes(
    session: &StataSession,
    name: &str,
    rows: &[usize],
    weight_type: Option<&str>,
    weight: Option<&str>,
) -> Option<[f64; 4]> {
    let data = session.dataset();
    data.variable(name.trim())?;
    let weight = weight.filter(|_| weight_type == Some("fweight"));
    let sample = SampleIndexMap::from_kept_rows(data.n_obs(), rows.to_vec());
    let all: Vec<usize> = (0..rows.len()).collect();
    let (groups, count) = cluster_groups(session, name.trim(), &sample, &all).ok()?;
    let mut sizes = vec![0.0; count];
    for (&group, &row) in groups.iter().zip(rows) {
        let size = weight.map_or(Some(1.0), |weight| numeric_at(session, weight, row));
        sizes[group] += size.unwrap_or(0.0);
    }
    let count = count as f64;
    let total: f64 = sizes.iter().sum();
    let min = sizes.iter().copied().fold(f64::INFINITY, f64::min);
    let max = sizes.iter().copied().fold(0.0, f64::max);
    (count > 0.0).then_some([count, min, total / count, max])
}

// ---------------------------------------------------------------------------------------------
// IV helpers
// ---------------------------------------------------------------------------------------------

/// The fitted `ivregress` model on today's data.
struct IvFit {
    setup: IvSetup,
    /// Residuals of `e(b)`.
    u: Vec<f64>,
    /// Fitted regressors; `setup.k` counts those still independent.
    k: usize,
    /// Fitted instruments, and the excluded ones among them, without the factor levels that no
    /// observation has any more; `setup.l` counts those still independent.
    l: usize,
    n_excl: usize,
    /// The rows without a missing value after a HAC VCE, if some of them are not in the sample.
    all: Option<AllRows>,
}

/// The panel and the time of each row, and the step between times.
pub(super) type TimeLayout = (Vec<i64>, Vec<f64>, f64);

/// Rows in and outside of the sample. The weight of those outside is zero, so that coefficients come
/// from the sample alone.
struct AllRows {
    x: Vec<f64>,
    z: Vec<f64>,
    y: Vec<f64>,
    w: Vec<f64>,
    ts: TimeLayout,
}

/// The `rows` of today's data for the model `s`, whose slopes are the variables `x`.
fn all_rows(
    session: &StataSession,
    s: &IvSetup,
    x: &[String],
    rows: &[usize],
) -> Result<AllRows, SessionError> {
    let depvar = session.e_returns().get_macro("depvar").unwrap_or("");
    let [time, panel] = tsset_names(session);
    let column = |name: &str| -> Result<Vec<f64>, SessionError> {
        let values = numbers(session, name)?;
        Ok(rows.iter().map(|&row| values[row]).collect())
    };
    let table = |names: &mut dyn Iterator<Item = &str>| -> Result<Vec<f64>, SessionError> {
        let columns = names.map(|name| match name {
            "_cons" => Ok(vec![1.0; rows.len()]),
            name => column(name),
        });
        let columns = columns.collect::<Result<Vec<_>, _>>()?;
        Ok((0..rows.len())
            .flat_map(|i| columns.iter().map(move |c| c[i]))
            .collect())
    };
    let slope = |&c: &usize| x.get(c).map_or("_cons", String::as_str);
    let mut w = vec![0.0; session.dataset().n_obs()];
    for (&row, &weight) in s.md.sample.kept_rows().iter().zip(&s.w) {
        w[row] = weight;
    }
    let panels = match panel.is_empty() {
        true => vec![0; rows.len()],
        false => column(&panel)?.iter().map(|p| p.to_bits() as i64).collect(),
    };
    let delta = s.ts.as_ref().map_or(1.0, |ts| ts.2);
    Ok(AllRows {
        x: table(&mut s.cols.iter().map(slope))?,
        z: table(&mut s.z_names.iter().map(String::as_str))?,
        y: column(depvar)?,
        w: rows.iter().map(|&row| w[row]).collect(),
        ts: (panels, column(&time)?, delta),
    })
}

fn changed_data() -> SessionError {
    SessionError::runtime(459, "data have changed since estimation")
}

/// Black-box Stata 19.5: a factor variable of the model that is a string by now is r(109), one
/// with a noninteger or negative value among `rows` r(452).
fn check_levels(ds: &StataDataset, var: &str, rows: &[usize]) -> Result<(), SessionError> {
    let Some(variable) = ds.variable(var) else {
        return Ok(());
    };
    if !variable.storage_type().is_numeric() {
        let text = format!("{var}: string variables may not be used as factor variables");
        return Err(SessionError::type_mismatch(text));
    }
    let refused = |&row: &usize| {
        let value = variable.data().get_num(row);
        matches!(value, Some(StataNum::Finite(v)) if v < 0.0 || v.fract() != 0.0)
    };
    if rows.iter().any(refused) {
        let text = format!("{var}: factor variables may not contain noninteger or negative values");
        return Err(SessionError::runtime(452, text));
    }
    Ok(())
}

/// Checks every variable that the fit used or named (omitted instruments are on the command line
/// only), and returns the rows where none is missing. Black-box Stata 19.5: factors need valid
/// levels outside the sample too.
fn check_iv_variables(session: &mut StataSession) -> Result<Vec<bool>, SessionError> {
    let missing = || SessionError::runtime(301, "last estimates not found");
    let design = &session.active_estimation().ok_or_else(missing)?.design;
    let e = |name| session.e_returns().get_macro(name).unwrap_or("");
    let (_, _, typed) = split_iv_clause(split_args(e("cmdline")).0)?;
    let typed = expand_plain_wildcards(session.dataset(), &(typed + " " + e("insts")))?;
    let insts = parse_factor_varlist(&typed)?.terms;
    let insts = insts.iter().flat_map(|term| &term.atoms);
    let insts = insts.map(|atom| (canonical_term(atom.var_name()), atom.is_factor()));
    let fitted = design.columns.iter().flat_map(|c| &c.components);
    let fitted = fitted.filter_map(|part| match part {
        FittedComponent::FactorLevel { var, .. } => Some((var.clone(), true)),
        FittedComponent::Continuous { var, .. } => Some((var.clone(), false)),
        FittedComponent::Constant => None,
    });
    let depvar = std::iter::once((canonical_term(e("depvar")), false));
    let variables: BTreeSet<(String, bool)> = insts.chain(fitted).chain(depvar).collect();
    let rows: Vec<usize> = (0..session.dataset().n_obs()).collect();
    let mut complete = vec![true; rows.len()];
    for (var, is_factor) in &variables {
        materialize_ts_columns(session, std::slice::from_ref(var))?;
        for (row, value) in complete.iter_mut().zip(numbers(session, var)?) {
            *row &= !value.is_nan();
        }
        if *is_factor {
            check_levels(session.dataset(), var, &rows)?;
        }
    }
    Ok(complete)
}

const IV_COLUMN: &str = "__estat_iv";
const NO_OVERID: &str = "no overidentifying restrictions";

/// Variables that hold the fitted design columns `terms` on today's data. A column such as `2.g`
/// becomes a temporary variable, so new and vanished levels leave the list of columns alone.
fn iv_columns(session: &mut StataSession, terms: &[String]) -> Result<Vec<String>, SessionError> {
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        let parsed = parse_factor_varlist(term)?;
        let [InteractionTerm { atoms, .. }] = &parsed.terms[..] else {
            return Err(changed_data());
        };
        if let [FactorAtom::Continuous { var, .. }] = &atoms[..] {
            out.push(var.clone());
            continue;
        }
        materialize_ts_columns(session, &parsed.referenced_variables())?;
        let mut column = vec![1.0; session.dataset().n_obs()];
        for atom in atoms {
            let values = numbers(session, atom.var_name())?;
            for (cell, v) in column.iter_mut().zip(values) {
                *cell *= match atom {
                    FactorAtom::SingleLevel { level, .. } if !v.is_nan() => {
                        f64::from(v == *level as f64)
                    }
                    _ => v,
                };
            }
        }
        let name = format!("{IV_COLUMN}{}", session.dataset().n_vars());
        let column = column.into_iter().map(PackedDouble::from_f64_lossy);
        let column = StataVariable::new(name.clone(), ColumnData::Double(column.collect()));
        session.dataset_mut().add_variable(column)?;
        out.push(name);
    }
    Ok(out)
}

/// Black-box Stata 19.5: the tests after `ivregress` keep the fitted columns, evaluate them on
/// today's data in `e(sample)`, and take the residuals of the stored `e(b)`.
fn iv_setup(session: &mut StataSession, what: &str) -> Result<IvFit, SessionError> {
    if session.e_returns().get_macro("cmd") != Some("ivregress") {
        return Err(SessionError::runtime(
            321,
            format!("estat {what} not valid"),
        ));
    }
    session.materialize_deferred_esample();
    let e = session.e_returns();
    let text = |name| e.get_macro(name).unwrap_or("").to_string();
    let missing = || SessionError::runtime(301, "last estimates not found");
    let design = &session.active_estimation().ok_or_else(missing)?.design;
    let b = e.get_matrix("b").ok_or_else(missing)?;
    // Endogenous columns, exogenous columns, `_cons`; then the excluded instruments.
    let (mut names, mut beta) = (Vec::new(), Vec::new());
    for c in design.active_col_indices() {
        names.push(design.columns[c].stripe.1.clone());
        beta.push(match b.values.get(c) {
            Some(MatrixCell::Finite(v)) => *v,
            _ => 0.0,
        });
    }
    let k = names.len();
    let slopes = k - usize::from(design.include_constant);
    names.truncate(slopes);
    let n_endog = text("instd").split_whitespace().count().min(slopes);
    let n_included = text("exogr").split_whitespace().count();
    let excluded = text("insts");
    let excluded = excluded.split_whitespace().skip(n_included);
    names.extend(excluded.map(str::to_string));
    let cmdline = text("cmdline");
    let (command, options) = split_args(&cmdline);
    let estimator = command.split_whitespace().nth(1).unwrap_or("");
    let weight = match text("wtype") {
        kind if kind.is_empty() => kind,
        kind => format!("[{kind}{}]", text("wexp")),
    };
    let tail = format!("if e(sample) {weight}, {options}");
    let head = format!("{estimator} {}", text("depvar"));
    let original = session.dataset().clone();
    let fit = with_ts_columns(session, true, |session| {
        let complete = check_iv_variables(session)?;
        let columns = iv_columns(session, &names)?;
        let (x, z) = columns.split_at(slopes);
        let (endog, exog) = x.split_at(n_endog);
        let instrumented = match endog.is_empty() && z.is_empty() {
            true => String::new(),
            false => format!("({} = {})", endog.join(" "), z.join(" ")),
        };
        let line = format!("{head} {} {instrumented} {tail}", exog.join(" "));
        let setup = prepare_iv(session, &line)?;
        let rows = setup.md.sample.kept_rows();
        // Stata leaves out the rows where an omitted variable is missing by now.
        if rows.iter().any(|&row| !complete[row]) {
            return Err(changed_data());
        }
        let filled = |name: &&String| {
            let zero = |&row: &usize| numeric_at(session, name, row) == Some(0.0);
            !(name.starts_with(IV_COLUMN) && rows.iter().all(zero))
        };
        let n_excl = z.iter().filter(filled).count();
        let n_exog = exog.iter().filter(filled).count() + usize::from(k > slopes);
        let valued: Vec<usize> = (0..complete.len()).filter(|&row| complete[row]).collect();
        let hac = matches!(setup.vce_spec, MomentSpec::Hac { .. });
        let all = (hac && valued.len() > rows.len())
            .then(|| all_rows(session, &setup, x, &valued))
            .transpose()?;
        Ok((setup, n_exog + n_excl, n_excl, all))
    });
    if session.dataset().n_vars() != original.n_vars() {
        session.set_dataset(original);
    }
    let (mut setup, l, n_excl, all) = fit?;
    // With importance weights `2sls` divides by the sum of the weights and stores it cut.
    let n_obs = trunc_iweight_sum(setup.n_eff);
    let same_n = e_scalar(session, "N").is_none_or(|n| (n - n_obs).abs() <= 1e-9);
    if !same_n || setup.k_total != k || setup.k_endog != n_endog {
        return Err(changed_data());
    }
    for (stripe, name) in setup.stripes.iter_mut().zip(names) {
        stripe.1 = name;
    }
    let columns = &setup.md.expanded.full_columns;
    let xb = |i: usize| -> f64 { (0..k).map(|c| columns[c][i] * beta[c]).sum() };
    let u = (0..setup.n).map(|i| setup.y[i] - xb(i)).collect();
    Ok(IvFit {
        setup,
        u,
        k,
        l,
        n_excl,
        all,
    })
}

/// Columns `idx` of a row-major `n x p` matrix.
fn take_cols(m: &[f64], n: usize, p: usize, idx: &[usize]) -> Vec<f64> {
    let q = idx.len();
    let mut out = vec![0.0; n * q];
    for i in 0..n {
        for (a, &c) in idx.iter().enumerate() {
            out[i * q + a] = m[i * p + c];
        }
    }
    out
}

/// Horizontal concatenation `[a, b]`.
fn hcat(a: &[f64], pa: usize, b: &[f64], pb: usize, n: usize) -> Vec<f64> {
    let p = pa + pb;
    let mut out = vec![0.0; n * p];
    for i in 0..n {
        out[i * p..i * p + pa].copy_from_slice(&a[i * pa..(i + 1) * pa]);
        out[i * p + pa..(i + 1) * p].copy_from_slice(&b[i * pb..(i + 1) * pb]);
    }
    out
}

/// Weighted least-squares fit of each column of `v` (`n x q`) on `m` (`n x p`): residuals and
/// coefficients (`p x q`).
fn ls_fit(
    m: &[f64],
    p: usize,
    v: &[f64],
    q: usize,
    w: &[f64],
    n: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if p == 0 {
        return Some((v.to_vec(), Vec::new()));
    }
    let mm = cross(m, m, w, n, p, p);
    let inv = invert_sym(&mm, p)?;
    let mv = cross(m, v, w, n, p, q);
    let coef = matmul(&inv, &mv, p, p, q);
    let fitted = matmul(m, &coef, n, p, q);
    Some((v.iter().zip(&fitted).map(|(a, b)| a - b).collect(), coef))
}

/// 2SLS of `y` on `x` (`n x p`) with instruments `z` (`n x m`): `(b, xhat, (xhat'W xhat)^{-1})`.
fn tsls(
    x: &[f64],
    p: usize,
    z: &[f64],
    m: usize,
    y: &[f64],
    w: &[f64],
    n: usize,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let (_, coef) = ls_fit(z, m, x, p, w, n)?;
    let xhat = matmul(z, &coef, n, m, p);
    let a = cross(&xhat, &xhat, w, n, p, p);
    let a_inv = invert_sym(&a, p)?;
    let c = cross_vec(&xhat, y, w, n, p);
    Some((mat_vec_rect(&a_inv, &c, p, p), xhat, a_inv))
}

fn resid_of(x: &[f64], p: usize, b: &[f64], y: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| y[i] - (0..p).map(|a| x[i * p + a] * b[a]).sum::<f64>())
        .collect()
}

fn wss(u: &[f64], w: &[f64]) -> f64 {
    u.iter().zip(w).map(|(a, b)| b * a * a).sum()
}

/// `u' W P_Z u`.
fn proj_ss(z: &[f64], m: usize, u: &[f64], w: &[f64], n: usize) -> Option<f64> {
    let zz = cross(z, z, w, n, m, m);
    let inv = invert_sym(&zz, m)?;
    let zu = cross_vec(z, u, w, n, m);
    let t = mat_vec_rect(&inv, &zu, m, m);
    Some(zu.iter().zip(&t).map(|(a, b)| a * b).sum())
}

/// Quadratic form `g' S^{-1} g`.
fn quad_inv(g: &[f64], s: &[f64], q: usize) -> Option<f64> {
    let inv = invert_sym(s, q)?;
    let t = mat_vec_rect(&inv, g, q, q);
    Some(g.iter().zip(&t).map(|(a, b)| a * b).sum())
}

fn singular() -> SessionError {
    SessionError::runtime(506, "matrix not positive definite")
}

/// Black-box Stata 19.5: a single cluster has no standard errors to test with.
fn several_clusters(vce: &MomentSpec, s: &IvSetup) -> Result<(), SessionError> {
    match (vce, &s.cluster_info) {
        (MomentSpec::Cluster(_), Some((_, 0 | 1, _))) => {
            Err(SessionError::runtime(504, "matrix has missing values"))
        }
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------
// estat firststage
// ---------------------------------------------------------------------------------------------

/// Black-box Stata 19.5: `r(mineigcv)`, the critical values of Stock and Yogo for the bias and the
/// size of 2SLS and the size of LIML. They end at 3 endogenous regressors and 30 instruments.
fn critical_values(endogenous: usize, excluded: usize) -> StataMatrix {
    let none = [f64::NAN; 4];
    let row = format!("r{excluded}");
    let (rows, first, values) = match endogenous {
        1..=3 if excluded <= 30 => {
            let size = if endogenous < 3 {
                row.clone()
            } else {
                "r1".into()
            };
            let values =
                weak_instrument_values::lookup(endogenous, excluded).map(|row| row.unwrap_or(none));
            (
                vec![row, size.clone(), size],
                4 * endogenous - 3,
                values.concat(),
            )
        }
        _ => (names(&["r1", "r2", "r1", "r1"]), 1, none.repeat(4)),
    };
    let cols: Vec<String> = (first..first + 4).map(|i| format!("c{i}")).collect();
    plain_matrix(&rows, &cols, &values)
}

/// Black-box Stata 19.5: only `estat endogenous` takes variables after `ivregress`.
fn no_varlist(session: &StataSession, words: &str) -> Result<(), SessionError> {
    let ivregress = session.e_returns().get_macro("cmd") == Some("ivregress");
    match ivregress && !words.trim().is_empty() {
        true => Err(SessionError::runtime(101, "varlist not allowed")),
        false => Ok(()),
    }
}

#[allow(clippy::too_many_lines)]
fn estat_firststage(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (words, opts) = split_args(args);
    no_varlist(session, words)?;
    let (mut force_nonrobust, mut all) = (false, false);
    for opt in split_option_tokens(opts) {
        match opt.name.as_str() {
            "forcenonrobust" if !force_nonrobust => force_nonrobust = true,
            "all" if !all => all = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let fit = iv_setup(session, "firststage")?;
    let s = fit.setup;
    let (n, l, k) = (s.n, s.l, s.k);
    let sw: f64 = s.w.iter().sum();
    // Black-box Stata 19.5: with importance weights it divides by their sum, also after `liml` and
    // `gmm`, which round it. The other tests take the number of the fit.
    let importance = s.weight_kind == Some(WeightKind::Importance);
    let nf = if importance { sw } else { s.n_eff };
    let left = nf - l as f64;
    if importance && left == 0.0 {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }
    let k2 = s.n_excl as f64;
    let ke = s.k_endog;
    if ke == 0 {
        return Err(SessionError::runtime(198, "no endogenous regressors"));
    }
    let z1_idx: Vec<usize> = (0..s.excl_start).collect();
    let z1 = take_cols(&s.z, n, l, &z1_idx);
    let xe = take_cols(&s.x, n, k, &s.endog_pos);
    let (ru, coef_u) = ls_fit(&s.z, l, &xe, ke, &s.w, n).ok_or_else(singular)?;
    let (rr, _) = ls_fit(&z1, s.excl_start, &xe, ke, &s.w, n).ok_or_else(singular)?;
    // Black-box Stata 19.5: robust with probability weights, also after `gmm, vce(unadjusted)`.
    let vce = match (&s.vce_spec, s.weight_kind) {
        (MomentSpec::Unadjusted, Some(WeightKind::Probability)) => MomentSpec::Robust,
        (vce, _) => vce.clone(),
    };
    let robust = vce != MomentSpec::Unadjusted;
    let lags = match &vce {
        MomentSpec::Hac { lags, .. } => *lags as f64,
        _ => f64::NAN,
    };
    let has_cons = s.cons_col.is_some();
    let mut single = Vec::new();
    for j in 0..ke {
        let col = |m: &[f64]| -> Vec<f64> { (0..n).map(|i| m[i * ke + j]).collect() };
        let xj = col(&xe);
        let uj = col(&ru);
        let rj = col(&rr);
        let ssr_u = wss(&uj, &s.w);
        let ssr_r = wss(&rj, &s.w);
        let mean = if has_cons {
            xj.iter().zip(&s.w).map(|(a, b)| a * b).sum::<f64>() / sw
        } else {
            0.0
        };
        let tss: f64 = xj
            .iter()
            .zip(&s.w)
            .map(|(a, b)| b * (a - mean) * (a - mean))
            .sum();
        // Black-box Stata 19.5: no R-squared without a constant, and no negative adjusted one.
        let r2 = if has_cons {
            1.0 - ssr_u / tss
        } else {
            f64::NAN
        };
        let adj = 1.0 - (1.0 - r2) * (nf - 1.0) / left;
        let adj = if adj < 0.0 { f64::NAN } else { adj };
        let pr2 = (ssr_r - ssr_u) / ssr_r;
        let (f, df1, df2) = if robust {
            // Wald test of the excluded instruments with the model's robust VCE type.
            let zz = cross(&s.z, &s.z, &s.w, n, l, l);
            let zz_inv = invert_sym(&zz, l).ok_or_else(singular)?;
            let ctx = s.ctx();
            let meat = moment_sum(&vce, &s.z, l, &uj, &ctx, nf);
            let mut v = matmul(&matmul(&zz_inv, &meat, l, l, l), &zz_inv, l, l, l);
            let factor = small_factor(&vce, true, nf, l, ctx.clusters);
            for e in &mut v {
                *e *= factor;
            }
            let idx: Vec<usize> = (s.excl_start..s.excl_start + s.n_excl).collect();
            let bj: Vec<f64> = (0..l).map(|a| coef_u[a * ke + j]).collect();
            // Fewer clusters than instruments test fewer of them.
            let (chi2, rank) = wald_invsym(&bj, &v, l, &idx);
            let df2 = match (&vce, &s.cluster_info) {
                (MomentSpec::Cluster(_), Some((_, g, _))) => *g as f64 - 1.0,
                _ => left,
            };
            (chi2 / rank as f64, rank as f64, df2)
        } else if left < 0.0 {
            (f64::NAN, 0.0, left)
        } else {
            (((ssr_r - ssr_u) / k2) / (ssr_u / left), k2, left)
        };
        single.push([r2, adj, pr2, f, df1, df2, f_tail(df1, df2, f), lags]);
    }
    let mut tables: Vec<String> = Vec::new();
    let term = |j: usize| s.stripes[s.cols[s.endog_pos[j]]].1.clone();
    if ke == 1 || all {
        several_clusters(&vce, &s)?;
        let row = |(j, v): (usize, &[f64; 8])| (term(j), [v[0], v[1], v[2], v[3], v[6]]);
        let rows: Vec<_> = single.iter().enumerate().map(row).collect();
        let clusters = match (&s.vce_spec, &s.cluster_info) {
            (MomentSpec::Cluster(_), Some((_, g, _))) => {
                Some((*g, session.e_returns().get_macro("clustvar").unwrap_or("")))
            }
            _ => None,
        };
        // The sum of the weights as Stata shows it, 39.8 and not 39.80000000000001.
        let df = [single[0][4], single[0][5]].map(|x| show(x, "%9.0g").trim().parse().unwrap_or(x));
        // Black-box Stata 19.5: the table does not say so when only the weights make it robust.
        let titled = s.vce_spec != MomentSpec::Unadjusted;
        let mut table = first_stage(&rows, df, titled, clusters);
        if let Some(kernel) = hac_kernel(session, &s) {
            table = table.replacen("       Robust", "         HAC", 1);
            let vce = if ke > 1 { "HAC VCEs:" } else { "HAC VCE:" };
            table += &format!("\n  {vce:<15}{kernel}");
        }
        tables.push(table);
    }
    // Shea partial R^2: [(X'WX)^{-1}]_jj / [(Xhat'W Xhat)^{-1}]_jj.
    let mut shea_rows: Vec<(String, [f64; 2])> = Vec::new();
    if ke > 1 || all {
        let sxx = cross(&s.x, &s.x, &s.w, n, k, k);
        let sxx_inv = invert_sym(&sxx, k);
        let coef = ls_fit(&s.z, l, &s.x, k, &s.w, n);
        if let (Some(sxx_inv), Some((_, coef))) = (sxx_inv, coef) {
            let xhat = matmul(&s.z, &coef, n, l, k);
            let a = cross(&xhat, &xhat, &s.w, n, k, k);
            if let Some(a_inv) = invert_sym(&a, k) {
                for (j, &pos) in s.endog_pos.iter().enumerate() {
                    let shea = sxx_inv[pos * k + pos] / a_inv[pos * k + pos];
                    // Black-box Stata 19.5: only this one cuts the sum of importance weights, and
                    // it leaves out the constant when it counts the terms of the first stage.
                    let count = trunc_iweight_sum(nf);
                    let terms = (fit.l - usize::from(has_cons)) as f64;
                    let adj = 1.0 - (1.0 - shea) * (count - 1.0) / (count - terms);
                    shea_rows.push((term(j), [shea, adj]));
                }
            }
        }
        if shea_rows.is_empty() && ke > 1 {
            session.r_returns_mut().clear();
            return Err(singular());
        }
        if !shea_rows.is_empty() {
            tables.push(shea_partial_r2(&shea_rows));
        }
    }
    let r = session.r_returns_mut();
    r.clear();
    // `forcenonrobust` posts the (nonrobust) statistic after a robust VCE too; only frequency
    // weights get it (black-box Stata 19.5).
    if (!robust || force_nonrobust) && matches!(s.weight_kind, None | Some(WeightKind::Frequency)) {
        // Cragg–Donald minimum eigenvalue statistic. Black-box Stata 19.5: a model without a
        // constant takes it as if there were no exogenous regressors.
        let (ru, rr, terms) = if has_cons {
            (ru, rr, l)
        } else {
            let idx: Vec<usize> = (s.excl_start..s.excl_start + s.n_excl).collect();
            let z2 = take_cols(&s.z, n, l, &idx);
            let (ru, _) = ls_fit(&z2, s.n_excl, &xe, ke, &s.w, n).ok_or_else(singular)?;
            (ru, xe, s.n_excl)
        };
        let sigma: Vec<f64> = cross(&ru, &ru, &s.w, n, ke, ke)
            .into_iter()
            .map(|x| x / (nf - terms as f64))
            .collect();
        let a: Vec<f64> = cross(&rr, &rr, &s.w, n, ke, ke)
            .iter()
            .zip(cross(&ru, &ru, &s.w, n, ke, ke))
            .map(|(r, u)| (r - u) / k2)
            .collect();
        let lc = cholesky(&sigma, ke).ok_or_else(singular)?;
        let lc_inv = invert(&lc, ke).ok_or_else(singular)?;
        let mut g = matmul(
            &matmul(&lc_inv, &a, ke, ke, ke),
            &transpose(&lc_inv, ke, ke),
            ke,
            ke,
            ke,
        );
        symmetrize(&mut g, ke);
        let (vals, _) = sym_eigen(&g, ke);
        let mineig = vals.iter().copied().fold(f64::INFINITY, f64::min);
        // Missing once a fitted instrument has become collinear.
        let mineig = if fit.l == l { mineig } else { f64::NAN };
        r.set_scalar("mineig", StataScalar::from_f64(mineig));
        r.set_matrix("mineigcv", critical_values(ke, s.n_excl));
        tables.push(weak_instruments(mineig, ke, s.n_excl));
    }
    if ke == 1 || all {
        let rows: Vec<String> = (1..=ke).map(|i| format!("r{i}")).collect();
        let cols: Vec<String> = (1..=8).map(|i| format!("c{i}")).collect();
        r.set_matrix(
            "singleresults",
            plain_matrix(&rows, &cols, &single.concat()),
        );
    }
    if !shea_rows.is_empty() {
        let vals: Vec<f64> = shea_rows.iter().flat_map(|row| row.1).collect();
        let rows: Vec<String> = shea_rows.into_iter().map(|row| row.0).collect();
        r.set_matrix(
            "multiresults",
            plain_matrix(&rows, &names(&["partial_R2", "adj_partial_R2"]), &vals),
        );
    }
    // One more empty line ends the tables.
    session.write_output_line(&(tables.join("\n\n") + "\n"));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat overid
// ---------------------------------------------------------------------------------------------

/// Black-box Stata 19.5: the tests that take out lags look at the times of all the data again. Times
/// that are not whole need data marked as sorted by panel and time.
fn whole_times(session: &StataSession) -> Result<(), SessionError> {
    let names = tsset_names(session);
    let [time, panel] = &names;
    let times = numbers(session, time)?;
    let keys = [panel, time].into_iter().filter(|name| !name.is_empty());
    let sorted = session.dataset().sort_keys();
    let in_order = keys.enumerate().all(|(i, key)| sorted.get(i) == Some(key));
    if !in_order && times.iter().any(|t| t.is_finite() && t.fract() != 0.0) {
        return Err(SessionError::runtime(5, "not sorted"));
    }
    // Each kind of missing value is a panel of its own.
    let panels = match panel.is_empty() {
        true => vec![0; times.len()],
        false => (numbers(session, panel)?.iter())
            .map(|p| p.to_bits())
            .collect(),
    };
    let mut seen = HashSet::new();
    let mut timed = times.iter().zip(panels).filter(|(time, _)| !time.is_nan());
    if !timed.all(|(time, panel)| seen.insert((panel, time.to_bits()))) {
        return Err(SessionError::runtime(451, "repeated time values in sample"));
    }
    Ok(())
}

/// Wooldridge (1995) score statistic `(sum w u r)' M^{-1} (sum w u r)`. Black-box Stata 19.5: it is
/// `N - RSS` of a weighted regression of one on `u r`, so `M` takes the weights once. After a HAC
/// VCE these are first the residuals of a regression on their own `lags` lags, without a constant.
/// Rows with a weight of zero give lags only.
fn robust_score(
    session: &StataSession,
    (w, ts): (&[f64], Option<&TimeLayout>),
    u: &[f64],
    r: &[f64],
    q: usize,
    lags: usize,
) -> Result<f64, SessionError> {
    let n = u.len();
    let mut scores: Vec<f64> = (0..n * q).map(|c| r[c] * u[c / q]).collect();
    let mut w = w.to_vec();
    if let (1.., Some((panel, times, delta))) = (lags, ts) {
        whole_times(session)?;
        let enough = |rows: usize| match rows {
            0 => Err(SessionError::runtime(2000, "no observations")),
            n if n <= q * lags => Err(SessionError::runtime(2001, "insufficient observations")),
            n => Ok(n),
        };
        // The first rows have no lags. This also keeps a huge `lags()` from a long search.
        enough(n.saturating_sub(lags))?;
        let row = |i: &usize| scores[i * q..(i + 1) * q].iter().copied();
        let partners = lag_partners(panel, times, *delta, lags);
        let complete = |i: &usize| w[*i] > 0.0 && partners[*i].len() == lags;
        let rows: Vec<usize> = (0..n).filter(complete).collect();
        let n = enough(rows.len())?;
        let before = rows.iter().flat_map(|&i| &partners[i]);
        let before: Vec<f64> = before.flat_map(|(_, j)| row(j)).collect();
        let now: Vec<f64> = rows.iter().flat_map(row).collect();
        w = rows.iter().map(|&i| w[i]).collect();
        let scale = n as f64 / w.iter().sum::<f64>();
        w.iter_mut().for_each(|w| *w *= scale);
        scores = ls_fit(&before, q * lags, &now, q, &w, n)
            .ok_or_else(singular)?
            .0;
    }
    let n = w.len();
    let sums = cross_vec(&scores, &vec![1.0; n], &w, n, q);
    quad_inv(&sums, &cross(&scores, &scores, &w, n, q, q), q).ok_or_else(singular)
}

/// "Bartlett kernel with 2 lags" after a HAC VCE.
fn hac_kernel(session: &StataSession, s: &IvSetup) -> Option<String> {
    let MomentSpec::Hac { lags, .. } = &s.vce_spec else {
        return None;
    };
    let kernel = session.e_returns().get_macro("hac_kernel")?;
    Some(format!("{kernel} kernel with {}", lag_count(*lags)))
}

fn lag_count(lags: usize) -> String {
    format!("{lags} lag{}", if lags == 1 { "" } else { "s" })
}

/// Puts `note` below the line of `test`.
fn note_below(table: &mut String, test: &str, note: &str) {
    if let Some(at) = table.find(test) {
        let end = table[at..].find('\n').map_or(table.len(), |len| at + len);
        table.insert_str(end, &format!("\n    ({note})"));
    }
}

fn prewhitening(lags: f64) -> String {
    match lags as usize {
        0 => "No prewhitening performed".to_string(),
        lags => format!("Prewhitening performed with {}", lag_count(lags)),
    }
}

/// The options of the IV score tests. `lags` is 1 without the option.
struct ScoreOptions {
    force_nonrobust: bool,
    lags: Option<usize>,
}

fn parse_score_opts(session: &StataSession, opts: &str) -> Result<ScoreOptions, SessionError> {
    let e = session.e_returns();
    let ivregress = e.get_macro("cmd") == Some("ivregress");
    let gmm = e.get_macro("estimator") == Some("gmm");
    let (mut force_weights, mut force_nonrobust, mut lags) = (false, false, None);
    let mut unknown = None;
    for opt in split_option_tokens(opts) {
        match (opt.name.as_str(), opt.arg.is_some()) {
            ("l" | "la" | "lag" | "lags", _) if ivregress && !gmm => {
                let number = opt.arg.as_deref().and_then(|arg| arg.trim().parse().ok());
                let number = number.filter(|x: &f64| x.fract() == 0.0 && (0.0..1e6).contains(x));
                let number = number.ok_or_else(|| SessionError::syntax("lags() needs a number"))?;
                if lags.replace(number as usize).is_some() {
                    return Err(SessionError::syntax("lags() given twice"));
                }
            }
            ("forceweights", false) => force_weights = true,
            ("forcenonrobust", false) if !force_nonrobust => force_nonrobust = true,
            _ => unknown = unknown.or(Some(opt.name)),
        }
    }
    // Black-box Stata 19.5: the weights are refused before other options, the estimator and the model.
    let weight = e.get_macro("wtype").unwrap_or("");
    if ivregress && !force_weights && matches!(weight, "aweight" | "iweight" | "pweight") {
        let text = format!("{weight}s need option forceweights");
        return Err(SessionError::runtime(498, text));
    }
    if let Some(name) = unknown {
        return Err(SessionError::option_not_allowed(&name));
    }
    if ivregress && gmm && force_nonrobust {
        return Err(SessionError::option_not_allowed("forcenonrobust"));
    }
    Ok(ScoreOptions {
        force_nonrobust,
        lags,
    })
}

impl ScoreOptions {
    /// How many lags the robust score test takes out: `lags()` is only for `2sls` with a HAC VCE.
    fn lags_after(&self, s: &IvSetup) -> Result<usize, SessionError> {
        let hac = matches!(s.vce_spec, MomentSpec::Hac { .. }) && s.estimator == IvEstimator::Tsls;
        match self.lags {
            Some(_) if !hac => Err(SessionError::option_not_allowed("lags()")),
            lags => Ok(lags.unwrap_or(usize::from(hac))),
        }
    }
}

fn estat_overid(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (words, opts) = split_args(args);
    no_varlist(session, words)?;
    let options = parse_score_opts(session, opts)?;
    let force_nonrobust = options.force_nonrobust;
    if session.e_returns().get_macro("cmd") == Some("gmm") {
        return crate::estimation::gmm::estat_overid(session);
    }
    let e = session.e_returns();
    if e.get_macro("cmd") == Some("ivregress") && e.get_macro("estimator") == Some("gmm") {
        return gmm_overid(session);
    }
    let fit = iv_setup(session, "overid")?;
    let (s, u) = (fit.setup, fit.u);
    let q = fit.n_excl.saturating_sub(s.k_endog);
    let lags = options.lags_after(&s)?;
    // As many instruments as rows fit every row.
    if q == 0 || s.n <= fit.l {
        return Err(SessionError::runtime(498, NO_OVERID));
    }
    // Black-box Stata 19.5: without `forcenonrobust` there is no test after a clustered VCE and
    // after robust LIML.
    let robust = s.vce_spec != MomentSpec::Unadjusted;
    let clustered = matches!(s.vce_spec, MomentSpec::Cluster(_));
    let hac = matches!(s.vce_spec, MomentSpec::Hac { .. });
    if !force_nonrobust && (clustered || (robust && s.estimator == IvEstimator::Liml)) {
        return Err(SessionError::runtime(
            498,
            "estat overid not available with this VCE",
        ));
    }
    let qf = q as f64;
    let (n, l, k) = (s.n, s.l, s.k);
    // Black-box Stata 19.5: `2sls` cuts the sum of importance weights here. `liml` rounded it.
    let nf = trunc_iweight_sum(s.n_eff);
    let mut out: Vec<(&str, f64)> = Vec::new();
    match s.estimator {
        IvEstimator::Liml => {
            let kappa = e_scalar(session, "kappa").unwrap_or(f64::NAN);
            let df_d = nf - fit.l as f64;
            let basmann = (kappa - 1.0) * df_d / qf;
            let ar = n as f64 * (kappa - 1.0);
            out.push(("basmann_df_d", df_d));
            out.push(("basmann_df_n", qf));
            out.push(("basmann", basmann));
            out.push(("p_basmann", f_tail(qf, df_d, basmann)));
            out.push(("ar_df", qf));
            out.push(("ar", ar));
            out.push(("p_ar", chi2_tail(qf, ar)));
        }
        // `gmm_overid()` has the tests after `gmm`.
        IvEstimator::Tsls | IvEstimator::Gmm => {
            out.push(("df", qf));
            if robust && !clustered {
                if fit.n_excl != s.n_excl {
                    return Err(changed_data());
                }
                // Score residuals: q excluded instruments partialled on the fitted regressors.
                let (_, coef) = ls_fit(&s.z, l, &s.x, k, &s.w, n).ok_or_else(singular)?;
                let xhat = matmul(&s.z, &coef, n, l, k);
                let idx: Vec<usize> = (s.excl_start..s.excl_start + q).collect();
                let zq = take_cols(&s.z, n, l, &idx);
                let (r, _) = ls_fit(&xhat, k, &zq, q, &s.w, n).ok_or_else(singular)?;
                let score = robust_score(session, (&s.w, s.ts.as_ref()), &u, &r, q, lags)?;
                if hac {
                    out.push(("lags", lags as f64));
                }
                out.push(("score", score));
                out.push(("p_score", chi2_tail(qf, score)));
            }
            if !robust || force_nonrobust {
                let uu = wss(&u, &s.w);
                let pz = proj_ss(&s.z, l, &u, &s.w, n).ok_or_else(singular)?;
                // Black-box Stata 19.5: `e(rss)` stays that of the fit when the data changed.
                let rss = e_scalar(session, "rss").unwrap_or(uu);
                let explained = pz + (rss - uu);
                let sargan = nf * explained / rss;
                let basmann = (nf - l as f64) * explained / (uu - pz);
                if !robust {
                    out.push(("score", sargan));
                    out.push(("p_score", chi2_tail(qf, sargan)));
                }
                if nf > 0.0 {
                    out.push(("basmann", basmann));
                    out.push(("p_basmann", chi2_tail(qf, basmann)));
                }
                out.push(("sargan", sargan));
                out.push(("p_sargan", chi2_tail(qf, sargan)));
            }
        }
    }
    post_overid(session, &out, &s.vce_spec)
}

/// Black-box Stata 19.5: `J` is a stored result. Its degrees of freedom count the fitted terms,
/// without factor levels and cells that the whole dataset no longer has; r(111) with none left.
fn gmm_overid(session: &mut StataSession) -> Result<(), SessionError> {
    let q = with_ts_columns(session, true, |session| {
        let rows = check_iv_variables(session)?.len().max(1);
        let there = |atom: &FactorAtom, row| match atom {
            FactorAtom::SingleLevel { var, level, .. } => {
                numeric_at(session, var, row) == Some(*level as f64)
            }
            _ => !atom.is_factor(),
        };
        let left = |term: &&InteractionTerm| {
            (0..rows).any(|row| term.atoms.iter().all(|atom| there(atom, row)))
        };
        let count = |name| {
            parse_factor_varlist(session.e_returns().get_macro(name).unwrap_or(""))
                .map(|list| list.terms.iter().filter(left).count())
        };
        let instd = count("instd")?;
        let iv = session.e_returns().get_macro("instd") > Some("");
        match count("insts")?.saturating_sub(count("exogr")?) {
            n if iv && n.min(instd) == 0 => Err(SessionError::runtime(111, "no level is left")),
            n if n <= instd => Err(SessionError::runtime(498, NO_OVERID)),
            n => Ok((n - instd) as f64),
        }
    })?;
    let j = e_scalar(session, "J").unwrap_or(f64::NAN);
    let out = [("J_df", q), ("HansenJ", j), ("p_HansenJ", chi2_tail(q, j))];
    post_overid(session, &out, &MomentSpec::Unadjusted)
}

fn post_overid(
    session: &mut StataSession,
    out: &[(&str, f64)],
    vce: &MomentSpec,
) -> Result<(), SessionError> {
    let r = session.r_returns_mut();
    r.clear();
    for &(name, v) in out {
        r.set_scalar(name, StataScalar::Float(v));
    }
    let get = |name: &str| (out.iter().find(|x| x.0 == name)).map_or(f64::NAN, |x| x.1);
    let has = |name: &str| out.iter().any(|x| x.0 == name);
    if has("HansenJ") {
        let (df, j, p) = (get("J_df"), get("HansenJ"), get("p_HansenJ"));
        session.write_output_line(&format!(
            "\n  Test of overidentifying restriction:\n\n  Hansen's J chi2({df}) = {} (p = {})",
            show(j, "%8.0g").trim(),
            show(p, "%6.4f")
        ));
        return Ok(());
    }
    let df = get(if has("ar_df") { "ar_df" } else { "df" });
    let mut tests: Vec<(String, f64, f64)> = Vec::new();
    let mut add = |name: String, value: &str, p: &str| {
        if has(value) {
            tests.push((name, get(value), get(p)));
        }
    };
    add(format!("Anderson-Rubin chi2({df})"), "ar", "p_ar");
    let robust = *vce != MomentSpec::Unadjusted;
    let sargan = if robust { "Sargan" } else { "Sargan (score)" };
    add(format!("{sargan} chi2({df})"), "sargan", "p_sargan");
    let basmann = match has("basmann_df_d") {
        true => format!("Basmann F({df}, {})", get("basmann_df_d")),
        false => format!("Basmann chi2({df})"),
    };
    add(basmann, "basmann", "p_basmann");
    if robust {
        add(format!("Score chi2({df})"), "score", "p_score");
    }
    let title = match tests.len() {
        1 => "Test of overidentifying restrictions:",
        _ => "Tests of overidentifying restrictions:",
    };
    let mut table = test_lines(title, 22, &tests);
    if has("lags") {
        note_below(&mut table, "Score chi2", &prewhitening(get("lags")));
    }
    if has("sargan") && matches!(vce, MomentSpec::Cluster(_)) {
        table += "\n\n  robust tests of overidentifying restrictions after 2SLS\n  estimation not \
                  available with cluster-robust standard errors";
    }
    session.write_output_line(&table);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat endog
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn estat_endog(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (varlist, opts) = split_args(args);
    let options = parse_score_opts(session, opts)?;
    let force_nonrobust = options.force_nonrobust;
    let fit = iv_setup(session, "endogenous")?;
    let (s, u) = (fit.setup, fit.u);
    if s.estimator == IvEstimator::Liml {
        return Err(SessionError::runtime(
            321,
            "estat endogenous not valid after liml",
        ));
    }
    let lags = options.lags_after(&s)?;
    if options.lags == Some(0) {
        return Err(SessionError::syntax("lags() needs a positive number"));
    }
    // Black-box Stata 19.5: the C statistic needs the moment covariance of `wmatrix()`.
    let importance = s.weight_kind == Some(WeightKind::Importance);
    if s.estimator == IvEstimator::Gmm && importance && s.wm_spec != MomentSpec::Unadjusted {
        return Err(SessionError::runtime(
            101,
            "iweights not allowed with this weight matrix",
        ));
    }
    let (n, l, k) = (s.n, s.l, s.k);
    // Black-box Stata 19.5: `2sls` cuts the sum of importance weights here. `gmm` rounded it.
    let nf = trunc_iweight_sum(s.n_eff);
    let endog_names: Vec<String> = s
        .endog_pos
        .iter()
        .map(|&p| s.stripes[s.cols[p]].1.clone())
        .collect();
    let tested_pos: Vec<usize> = if varlist.is_empty() {
        s.endog_pos.clone()
    } else {
        let mut out = Vec::new();
        for v in varlist.split_whitespace() {
            let Some(i) = endog_names.iter().position(|e| e == v) else {
                return Err(SessionError::runtime(
                    498,
                    format!("{v} is not an endogenous regressor"),
                ));
            };
            out.push(s.endog_pos[i]);
        }
        out
    };
    let q = tested_pos.len();
    if s.estimator == IvEstimator::Gmm && q == 0 {
        return Err(SessionError::runtime(102, "no endogenous regressors"));
    }
    // The robust tests are of all endogenous regressors.
    let robust = s.vce_spec != MomentSpec::Unadjusted;
    if s.estimator == IvEstimator::Gmm {
    } else if robust && s.k_endog == 0 {
        return Err(SessionError::runtime(100, "no endogenous regressors"));
    } else if robust && q < s.k_endog && !force_nonrobust {
        return Err(SessionError::runtime(
            498,
            "robust tests of a subset of endogenous regressors are not available",
        ));
    }
    let qf = q as f64;
    let xt = take_cols(&s.x, n, k, &tested_pos);
    // Instruments with the tested regressors treated as exogenous.
    let zt = hcat(&s.z, l, &xt, q, n);
    let lt = l + q;
    let (vhat, _) = ls_fit(&s.z, l, &xt, q, &s.w, n).ok_or_else(singular)?;
    let mut out: Vec<(&str, f64)> = Vec::new();
    if s.estimator == IvEstimator::Gmm {
        // Difference-in-Hansen C statistic with the restricted model's moment covariance.
        let (b1, _, _) = tsls(&s.x, k, &zt, lt, &s.y, &s.w, n).ok_or_else(singular)?;
        let u1 = resid_of(&s.x, k, &b1, &s.y, n);
        let ctx = s.wm_ctx();
        let wm = s.wm_spec.clone();
        let st: Vec<f64> = moment_sum(&wm, &zt, lt, &u1, &ctx, nf)
            .into_iter()
            .map(|x| x / nf)
            .collect();
        let j_of = |zm: &[f64], m: usize, smat: &[f64]| -> Option<f64> {
            let wmat = invert_sym(smat, m)?;
            let sxz = cross(&s.x, zm, &s.w, n, k, m);
            let t = matmul(&sxz, &wmat, k, m, m);
            let bm = matmul(&t, &transpose(&sxz, k, m), k, m, k);
            let bm_inv = invert_sym(&bm, k)?;
            let szy = cross_vec(zm, &s.y, &s.w, n, m);
            let b = mat_vec_rect(&bm_inv, &mat_vec_rect(&t, &szy, k, m), k, k);
            let u = resid_of(&s.x, k, &b, &s.y, n);
            let g: Vec<f64> = cross_vec(zm, &u, &s.w, n, m)
                .into_iter()
                .map(|x| x / nf)
                .collect();
            let wg = mat_vec_rect(&wmat, &g, m, m);
            Some(nf * g.iter().zip(&wg).map(|(a, b)| a * b).sum::<f64>())
        };
        let j_r = j_of(&zt, lt, &st).ok_or_else(singular)?;
        let sub: Vec<f64> = (0..l)
            .flat_map(|a| (0..l).map(move |c| (a, c)))
            .map(|(a, c)| st[a * lt + c])
            .collect();
        let j_u = j_of(&s.z, l, &sub).ok_or_else(singular)?;
        let c = j_r - j_u;
        out.push(("df", qf));
        out.push(("C", c));
        out.push(("p_C", chi2_tail(qf, c)));
    } else {
        // Restricted: tested regressors exogenous.
        let (br, xhat_r, _) = tsls(&s.x, k, &zt, lt, &s.y, &s.w, n).ok_or_else(singular)?;
        let ur = resid_of(&s.x, k, &br, &s.y, n);
        // Augmented: control-function residuals added as regressors.
        let xa = hcat(&s.x, k, &vhat, q, n);
        let ka = k + q;
        let (ba, xhat_a, a_inv) = tsls(&xa, ka, &zt, lt, &s.y, &s.w, n).ok_or_else(singular)?;
        let ua = resid_of(&xa, ka, &ba, &s.y, n);
        out.push(("df", qf));
        if !robust || force_nonrobust {
            let df_r = nf - (fit.k + q) as f64;
            // Black-box Stata 19.5: the second term is the model sum of squares of a regression of
            // the stored model's residuals on the instruments, so their mean is taken out.
            let sw: f64 = s.w.iter().sum();
            let mean = match s.cons_col {
                Some(_) => u.iter().zip(&s.w).map(|(a, b)| a * b).sum::<f64>() / sw,
                None => 0.0,
            };
            let qd = proj_ss(&zt, lt, &ur, &s.w, n).ok_or_else(singular)?
                - (proj_ss(&s.z, l, &u, &s.w, n).ok_or_else(singular)? - sw * mean * mean);
            let ssr_r = wss(&ur, &s.w);
            let wu = match df_r {
                0.0 => f64::NAN,
                _ => (qd / qf) / ((ssr_r - qd) / df_r),
            };
            let durbin = match nf {
                0.0 => f64::NAN,
                _ => qd / (ssr_r / nf),
            };
            out.push(("wudf_r", df_r));
            out.push(("wu", wu));
            out.push(("p_wu", f_tail(qf, df_r, wu)));
            out.push(("durbin", durbin));
            out.push(("p_durbin", chi2_tail(qf, durbin)));
        }
        if robust && q == s.k_endog {
            several_clusters(&s.vce_spec, &s)?;
            let df_r = nf - ka as f64;
            let ctx = s.ctx();
            let meat = moment_sum(&s.vce_spec, &xhat_a, ka, &ua, &ctx, nf);
            let mut v = matmul(&matmul(&a_inv, &meat, ka, ka, ka), &a_inv, ka, ka, ka);
            let factor = small_factor(&s.vce_spec, true, nf, ka, ctx.clusters);
            for e in &mut v {
                *e *= factor;
            }
            let idx: Vec<usize> = (k..ka).collect();
            let (chi2, rank) = wald_invsym(&ba, &v, ka, &idx);
            let df_d = match (&s.vce_spec, &s.cluster_info) {
                (MomentSpec::Cluster(_), Some((_, g, _))) => *g as f64 - 1.0,
                _ => df_r,
            };
            let df_n = rank as f64;
            let reg_f = chi2 / df_n;
            out.push(("regFdf_d", df_d));
            out.push(("regFdf_n", df_n));
            out.push(("regF", reg_f));
            out.push(("p_regF", f_tail(df_n, df_d, reg_f)));
            // Black-box Stata 19.5: no score test with a clustered VCE.
            if !matches!(s.vce_spec, MomentSpec::Cluster(_)) {
                // Black-box Stata 19.5: the lags of this test come from rows outside of the sample
                // as well.
                let score = if let (1.., Some(all)) = (lags, &fit.all) {
                    let (n, w) = (all.y.len(), &all.w);
                    let xt = take_cols(&all.x, n, k, &tested_pos);
                    let zt = hcat(&all.z, l, &xt, q, n);
                    let (vhat, _) = ls_fit(&all.z, l, &xt, q, w, n).ok_or_else(singular)?;
                    let (b, xhat, _) =
                        tsls(&all.x, k, &zt, lt, &all.y, w, n).ok_or_else(singular)?;
                    let u = resid_of(&all.x, k, &b, &all.y, n);
                    let (r, _) = ls_fit(&xhat, k, &vhat, q, w, n).ok_or_else(singular)?;
                    robust_score(session, (w, Some(&all.ts)), &u, &r, q, lags)?
                } else {
                    let (r, _) = ls_fit(&xhat_r, k, &vhat, q, &s.w, n).ok_or_else(singular)?;
                    robust_score(session, (&s.w, s.ts.as_ref()), &ur, &r, q, lags)?
                };
                if let MomentSpec::Hac { .. } = s.vce_spec {
                    out.push(("lags", lags as f64));
                    out.push(("hac_score", score));
                    out.push(("p_hac_score", chi2_tail(qf, score)));
                } else {
                    out.push(("r_score", score));
                    out.push(("p_r_score", chi2_tail(qf, score)));
                }
            }
        }
    }
    let r = session.r_returns_mut();
    r.clear();
    for &(name, v) in &out {
        r.set_scalar(name, StataScalar::Float(v));
    }
    let get = |name: &str| (out.iter().find(|x| x.0 == name)).map_or(f64::NAN, |x| x.1);
    let has = |name: &str| out.iter().any(|x| x.0 == name);
    let mut tests: Vec<(String, f64, f64)> = Vec::new();
    let regression = match has("hac_score") {
        true => "HAC regression F",
        false => "Robust regression F",
    };
    for (value, p, title, df, df2) in [
        ("durbin", "p_durbin", "Durbin (score) chi2", "df", None),
        ("wu", "p_wu", "Wu-Hausman F", "df", Some("wudf_r")),
        ("r_score", "p_r_score", "Robust score chi2", "df", None),
        ("hac_score", "p_hac_score", "HAC score chi2", "df", None),
        ("regF", "p_regF", regression, "regFdf_n", Some("regFdf_d")),
        ("C", "p_C", "GMM C statistic chi2", "df", None),
    ] {
        if has(value) {
            let df = get(df);
            let name = match df2 {
                Some(df2) => format!("{title}({df},{})", get(df2)),
                None => format!("{title}({df})"),
            };
            tests.push((name, get(value), get(p)));
        }
    }
    let (title, width) = match s.estimator {
        IvEstimator::Gmm => (
            "Test of endogeneity (orthogonality conditions)\n  H0: Variables are exogenous",
            23,
        ),
        _ => ("Tests of endogeneity\n  H0: Variables are exogenous", 31),
    };
    let mut table = test_lines(title, width, &tests);
    if let Some(kernel) = hac_kernel(session, &s) {
        note_below(&mut table, "HAC score", &prewhitening(get("lags")));
        table = table.replacen("\n  HAC regression", "\n\n  HAC regression", 1);
        note_below(&mut table, "HAC regression", &format!("Based on {kernel}"));
    }
    if has("regF")
        && let (MomentSpec::Cluster(_), Some((_, g, _))) = (&s.vce_spec, &s.cluster_info)
    {
        let name = session.e_returns().get_macro("clustvar").unwrap_or("");
        table += &format!("\n    (Adjusted for {g} clusters in {name})");
    }
    session.write_output_line(&table);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat vif / hettest / imtest / phtest (and standalone `vif` / `hettest` aliases)
// ---------------------------------------------------------------------------------------------

/// `vif`, the old form of `estat vif`. A failing one leaves nothing in `r()`.
pub fn exec_vif(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let done = match session.e_returns().get_macro("cmd") {
        Some(_) => estat_vif(session, rest, true),
        None => Err(no_estimates()),
    };
    if done.is_err() {
        session.r_returns_mut().clear();
    }
    done
}

/// Standalone `hettest` alias for `estat hettest`.
pub fn exec_hettest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    if session.e_returns().get_macro("cmd").is_none() {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    estat_hettest(session, rest)
}

/// Extract active OLS design matrix (non-omitted slopes, sample rows, response `y`, fitted `yhat`,
/// residuals `e`, and stripe names) from the last fitted linear model.
struct OlsDiagData {
    n: usize,
    sample_rows: Vec<usize>,
    n_eff: f64,
    wsum: f64,
    weights: Vec<f64>,
    wtype: String,
    vce: String,
    vcetype: String,
    has_factors: bool,
    names: Vec<String>,
    cols: Vec<Vec<f64>>,
    has_cons: bool,
    yhat: Vec<f64>,
    resid: Vec<f64>,
    /// Residual variance `e(rss) / N` of the fit, which stays when the data change.
    s2: f64,
    /// Whether today's data still give every value of the design, and valid factor levels.
    values: Result<(), SessionError>,
    levels: Result<(), SessionError>,
}

impl OlsDiagData {
    /// Behind the refusals of options and models, as in Stata. Tests that only use the residuals
    /// accept invalid levels there; within interactions it cuts off decimals, which is refused.
    fn check(&self, uses_regressors: bool) -> Result<(), SessionError> {
        if uses_regressors || self.names.iter().any(|name| name.contains('#')) {
            self.levels.clone()?;
        }
        self.values.clone()
    }
}

/// [`check_levels`] for every factor variable of the fitted design.
fn check_design_levels(
    ds: &StataDataset,
    design: &FittedDesignSpec,
    rows: &[usize],
) -> Result<(), SessionError> {
    let parts = design.columns.iter().flat_map(|c| &c.components);
    let vars = parts.filter_map(|part| match part {
        FittedComponent::FactorLevel { var, .. } => Some(var.as_str()),
        _ => None,
    });
    let vars: BTreeSet<&str> = vars.collect();
    vars.iter().try_for_each(|var| check_levels(ds, var, rows))
}

/// Truncate an `iweight` sum matching Stata's integer sample-size rule while avoiding
/// IEEE-754 under-truncation on exact integer weight sums (e.g. `227.99999999999994 -> 228`). The
/// allowance stays below one also for sums of 1e12 and more.
pub(super) fn trunc_iweight_sum(wsum: f64) -> f64 {
    (wsum + (1e-12 * wsum.abs().max(1.0)).min(1e-3)).trunc()
}

/// The time-series terms of the active model, such as `L.y`.
fn model_ts_terms(session: &StataSession) -> Vec<String> {
    if let Some(model) = session.active_estimation() {
        let mut terms = Vec::new();
        if crate::dataset::ts_ops::is_ts_column_name(&model.depvar) {
            terms.push(model.depvar.clone());
        }
        for col in &model.design.columns {
            for comp in &col.components {
                let vn_opt = match comp {
                    crate::estimation::factor::FittedComponent::Continuous { var, .. }
                    | crate::estimation::factor::FittedComponent::FactorLevel { var, .. } => {
                        Some(var.as_str())
                    }
                    crate::estimation::factor::FittedComponent::Constant => None,
                };
                if let Some(vn) = vn_opt
                    && crate::dataset::ts_ops::is_ts_column_name(vn)
                    && !terms.iter().any(|t| t == vn)
                {
                    terms.push(vn.to_string());
                }
            }
        }
        terms
    } else {
        Vec::new()
    }
}

fn extract_ols_diag(
    session: &mut StataSession,
    cmd_label: &str,
) -> Result<OlsDiagData, SessionError> {
    let ts_terms = model_ts_terms(session);
    if ts_terms.is_empty() {
        extract_ols_diag_inner(session, cmd_label)
    } else {
        crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
            crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
            extract_ols_diag_inner(session, cmd_label)
        })
    }
}

/// The columns of `design` for `rows`, read one variable after another; those of omitted columns stay
/// empty. `None` where a value is missing or an error has to be told.
fn design_columns(
    ds: &StataDataset,
    design: &FittedDesignSpec,
    rows: &[usize],
) -> Option<Vec<Vec<f64>>> {
    if design.columns.iter().any(|c| c.drops_predicted_obs) {
        return None;
    }
    let all_rows = rows.len() == ds.n_obs();
    let mut read: BTreeMap<&str, Cow<'_, [f64]>> = BTreeMap::new();
    // A missing value counts in an omitted column too.
    for part in design.columns.iter().flat_map(|c| &c.components) {
        if let FittedComponent::Continuous { var, .. } | FittedComponent::FactorLevel { var, .. } =
            part
            && !read.contains_key(var.as_str())
        {
            let source = ds.variable(var)?;
            if !source.storage_type().is_numeric() {
                return None;
            }
            let values = borrow_finite_column(source.data(), rows, all_rows, var).ok()?;
            read.insert(var, values);
        }
    }
    let columns = design.columns.iter().map(|column| {
        if column.is_omitted {
            return Vec::new();
        }
        let mut out = vec![1.0; rows.len()];
        for part in &column.components {
            match part {
                FittedComponent::Constant => {}
                FittedComponent::Continuous { var, .. } => {
                    let values = read[var.as_str()].iter();
                    out.iter_mut().zip(values).for_each(|(out, v)| *out *= v);
                }
                FittedComponent::FactorLevel { var, level, .. } => {
                    let values = read[var.as_str()].iter();
                    for (out, &v) in out.iter_mut().zip(values) {
                        *out = if v == *level as f64 { *out } else { 0.0 };
                    }
                }
            }
        }
        out
    });
    Some(columns.collect())
}

fn extract_ols_diag_inner(
    session: &mut StataSession,
    cmd_label: &str,
) -> Result<OlsDiagData, SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    let accepted = cmd_label == "vif" || e_cmd == "newey" && cmd_label == "estat durbinalt";
    if e_cmd != "regress" && !accepted {
        return Err(SessionError::runtime(
            321,
            format!("{cmd_label} is only valid after regress"),
        ));
    }
    let wtype = session
        .e_returns()
        .get_macro("wtype")
        .unwrap_or("")
        .trim()
        .to_string();
    let wexp = session
        .e_returns()
        .get_macro("wexp")
        .unwrap_or("")
        .trim()
        .to_string();
    crate::estimation::sample::refuse_random_weight(&wexp)?;
    let vce = session
        .e_returns()
        .get_macro("vce")
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let vcetype = session
        .e_returns()
        .get_macro("vcetype")
        .unwrap_or("")
        .trim()
        .to_string();
    // `OlsDiagData::check` gives the error when no row is left.
    let sample = sample_mask(session, 2000);
    let model = session
        .active_estimation()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let ds = session.dataset();
    let sample_rows: Vec<usize> = sample
        .iter()
        .flatten()
        .enumerate()
        .filter_map(|(i, &s)| s.then_some(i))
        .collect();
    let n = sample_rows.len();
    if n < 2 && sample.is_ok() {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    // Black-box Stata 19.5: the outcome does not matter for `vif`, not even a dropped one.
    let needs_y = cmd_label != "vif" || ds.n_obs() == 0;
    let y_var = ds.variable(&model.depvar);
    if needs_y && y_var.is_none() {
        let text = format!("variable {} not found", model.depvar);
        return Err(SessionError::runtime(111, text));
    }
    let mut y = Vec::with_capacity(n);
    let mut values = Ok(());
    for &r in &sample_rows {
        let Some(StataNum::Finite(v)) = y_var.and_then(|y| y.data().get_num(r)) else {
            if needs_y {
                values = Err(changed_data());
            }
            y.push(0.0);
            continue;
        };
        y.push(v);
    }

    let mut weights = vec![1.0; n];
    if !wtype.is_empty() {
        let rhs = wexp.strip_prefix('=').unwrap_or(&wexp).trim();
        let w_ast = crate::runtime::expr::parse_expr(rhs)?;
        for (idx, &r) in sample_rows.iter().enumerate() {
            match crate::runtime::expr::eval_expr(&w_ast, session, Some(r))? {
                crate::dataset::StataValue::Numeric(crate::dataset::StataNum::Finite(w))
                    if w.is_finite() && w > 0.0 =>
                {
                    weights[idx] = w;
                }
                _ => {
                    return Err(SessionError::runtime(
                        459,
                        "weight data have changed since estimation",
                    ));
                }
            }
        }
        if wtype == "aweight" {
            let wsum: f64 = weights.iter().sum();
            if wsum > 0.0 {
                let scale = (n as f64) / wsum;
                for w in &mut weights {
                    *w *= scale;
                }
            }
        }
    }
    let wsum: f64 = weights.iter().sum();
    let n_eff: f64 = if wtype == "fweight" {
        wsum
    } else if wtype == "iweight" {
        // Black-box Stata 19.5: `regress [iw=w]` stores `floor(sum(w))` as `e(N)` / `df_r` basis.
        trunc_iweight_sum(wsum)
    } else {
        n as f64
    };

    let mut full_cols = design_columns(ds, &model.design, &sample_rows).unwrap_or_else(|| {
        let mut full_cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n); model.design.columns.len()];
        let mut rows = model.design.rows(ds);
        for &r in &sample_rows {
            match rows.get(r).and_then(|raw| raw.ok_or_else(changed_data)) {
                Ok(raw) => full_cols.iter_mut().zip(raw).for_each(|(c, &v)| c.push(v)),
                Err(error) => {
                    values = Err(error);
                    full_cols.iter_mut().for_each(|c| c.push(0.0));
                }
            }
        }
        full_cols
    });

    let mut yhat = vec![0.0; n];
    let mut names = Vec::new();
    let mut cols = Vec::new();
    let mut has_cons = false;
    let mut has_factors = false;
    for (j, col_spec) in model.design.columns.iter().enumerate() {
        let b_j = model.b.get(j).copied().unwrap_or(0.0);
        if b_j.is_finite() && !col_spec.is_omitted {
            for i in 0..n {
                yhat[i] += full_cols[j][i] * b_j;
            }
        }
        if col_spec.is_omitted {
            continue;
        }
        let stripe = model
            .stripes
            .get(j)
            .map(|(_, s)| s.clone())
            .unwrap_or_default();
        if stripe == "_cons" {
            has_cons = true;
            continue;
        }
        if stripe.contains('.') || stripe.contains('#') {
            has_factors = true;
        }
        names.push(stripe);
        cols.push(std::mem::take(&mut full_cols[j]));
    }
    let resid: Vec<f64> = y.iter().zip(&yhat).map(|(yi, yh)| yi - yh).collect();
    let rss = e_scalar(session, "rss").unwrap_or_else(|| wss(&resid, &weights));
    Ok(OlsDiagData {
        s2: rss / e_scalar(session, "N").unwrap_or(n_eff),
        values: sample.and(values),
        levels: check_design_levels(ds, &model.design, &sample_rows),
        n,
        sample_rows,
        n_eff,
        wsum,
        weights,
        wtype,
        vce,
        vcetype,
        has_factors,
        names,
        cols,
        has_cons,
        yhat,
        resid,
    })
}

#[cfg(test)]
thread_local! {
    static OLD_LOOPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// An orthonormal basis of `x_cols` (columns of length `n`) and the columns it comes from, via
/// reorthogonalized weighted Modified Gram-Schmidt (cleanly drops exact and near-collinear
/// auxiliary columns such as dummy squares or factor interactions without matrix inversion failure).
fn aux_ols_basis(x_cols: &[Vec<f64>], weights: &[f64]) -> (Vec<Vec<f64>>, Vec<usize>) {
    #[cfg(test)]
    OLD_LOOPS.set(OLD_LOOPS.get() + 1);
    let n = weights.len();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut kept = Vec::new();
    for (j, col) in x_cols.iter().enumerate() {
        if col.len() != n {
            continue;
        }
        let orig_norm2: f64 = col.iter().zip(weights).map(|(&c, &w)| w * c * c).sum();
        if !orig_norm2.is_finite() || orig_norm2 <= 1e-24 {
            continue;
        }
        let mut u = col.clone();
        // Two passes of Modified Gram-Schmidt for numerical stability.
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = q
                    .iter()
                    .zip(&u)
                    .zip(weights)
                    .map(|((&qi, &ui), &wi)| wi * qi * ui)
                    .sum();
                for (ui, &qi) in u.iter_mut().zip(q) {
                    *ui -= dot * qi;
                }
            }
        }
        let res_norm2: f64 = u.iter().zip(weights).map(|(&ui, &wi)| wi * ui * ui).sum();
        if res_norm2.is_finite() && res_norm2 > 1e-11 * orig_norm2 {
            let inv_norm = 1.0 / res_norm2.sqrt();
            for ui in &mut u {
                *ui *= inv_norm;
            }
            basis.push(u);
            kept.push(j);
        }
    }
    (basis, kept)
}

/// Solve weighted least squares of `y` on `x_cols`, returning `(fitted, rank)`.
fn aux_ols_fit_w(x_cols: &[Vec<f64>], y: &[f64], weights: &[f64]) -> (Vec<f64>, usize) {
    let (basis, kept) = aux_ols_basis(x_cols, weights);
    let rank = kept.len();
    let mut yhat = vec![0.0; y.len()];
    for q in &basis {
        let proj: f64 = q
            .iter()
            .zip(y)
            .zip(weights)
            .map(|((&qi, &yi), &wi)| wi * qi * yi)
            .sum();
        for (yh, &qi) in yhat.iter_mut().zip(q) {
            *yh += proj * qi;
        }
    }
    (yhat, rank)
}

/// A column of an auxiliary regression: a stored one, or the product of two of them, of which a pass
/// over the rows only writes out the part it is at.
#[derive(Clone, Copy)]
enum AuxColumn<'a> {
    Stored(&'a [f64]),
    Product(&'a [f64], &'a [f64]),
}

impl AuxColumn<'_> {
    fn values(self) -> Vec<f64> {
        self.part(0, self.n_rows(), &mut Vec::new()).to_vec()
    }
}

impl<'a> From<&'a [f64]> for AuxColumn<'a> {
    fn from(values: &'a [f64]) -> Self {
        Self::Stored(values)
    }
}

impl<'a> DesignColumn<'a> for AuxColumn<'a> {
    fn n_rows(self) -> usize {
        let (Self::Stored(x) | Self::Product(x, _)) = self;
        x.len()
    }

    fn whole(self) -> &'a [f64] {
        match self {
            Self::Stored(x) => x,
            Self::Product(..) => unreachable!("only read by parts"),
        }
    }

    fn listed(self, _: usize, _: usize) -> Option<(&'a [u32], &'a [f64])> {
        None
    }

    fn within(self, _: usize, _: usize) -> Self {
        self
    }

    fn part<'b>(self, lo: usize, hi: usize, buffer: &'b mut Vec<f64>) -> &'b [f64]
    where
        'a: 'b,
    {
        match self {
            Self::Stored(x) => &x[lo..hi],
            Self::Product(a, b) => {
                set_products(buffer, &a[lo..hi], &b[lo..hi]);
                buffer
            }
        }
    }
}

/// What [`aux_ols_fit_w`] computes, for regressions of several outcomes on leading columns of one
/// list, from one matrix of their cross products.
///
/// A column of which the ones before it leave little is replaced by its residuals, so that the
/// cross products do not lose the digits that matter.
struct AuxDesign<'a> {
    /// The regressors, `size` of them, and the outcomes.
    columns: Vec<AuxColumn<'a>>,
    size: usize,
    /// What the regressors are measured by: weighted sums of squares.
    squares: Vec<f64>,
    /// The residuals in place of a column, and how far rounding can have moved them.
    residuals: Vec<Option<(Vec<f64>, f64)>>,
    /// `None` if they are all 1.
    w: Option<&'a [f64]>,
    threads: usize,
    /// Cross products of all columns, row by row.
    products: Vec<f64>,
    /// The columns that are not left out.
    kept: Vec<usize>,
    /// The Cholesky factor of the cross products of `kept`, row by row up to the diagonal.
    factor: Vec<Vec<f64>>,
}

/// What [`AuxDesign::place`] finds out about a column.
enum Placed {
    KeptOrLeftOut,
    /// Little is left of it. Its coefficients on the columns kept. It is among those kept if that
    /// is certain.
    Poor(Vec<f64>),
    /// It is too close to the limit.
    Unknown,
}

impl<'a> AuxDesign<'a> {
    const LEAST_SQUARES: f64 = 1e-24;
    const LEAST_SHARE: f64 = 1e-11;
    /// Closer to a limit than this share of it, the old loop decides.
    const CLOSE: f64 = 1e-3;
    /// The share of a sum of columns that it may be off, by a bound that is far above what rounding
    /// does. The old loop decides above it.
    const EXACT: f64 = 1e-7;

    /// `None` where rounding could change which columns are left out. `squares` are the sums of
    /// squares to measure the regressors by, if not their own.
    fn new(
        session: &StataSession,
        regressors: &[AuxColumn<'a>],
        squares: Option<Vec<f64>>,
        outcomes: &[&'a [f64]],
        w: &'a [f64],
    ) -> Result<Option<Self>, SessionError> {
        let (threads, cancel) = (session.processors(), session.cancel_token());
        let w = w.iter().any(|&w| w != 1.0).then_some(w);
        let mut columns = regressors.to_vec();
        columns.extend(outcomes.iter().map(|&y| AuxColumn::Stored(y)));
        let products = stream_uncentered_gram(&columns, None, w, threads, cancel)?.gram;
        let own = products.iter().step_by(columns.len() + 1).copied();
        let mut design = Self {
            size: regressors.len(),
            squares: squares.unwrap_or_else(|| own.collect()),
            residuals: vec![None; columns.len()],
            columns,
            w,
            threads,
            products,
            kept: Vec::new(),
            factor: Vec::new(),
        };
        let mut first = 0;
        for _ in 0..4 * design.size {
            let mut poor = Vec::new();
            for j in first..design.size {
                if cancel.is_cancelled() {
                    return Err(SessionError::interrupted());
                }
                match design.place(j) {
                    Placed::KeptOrLeftOut => {}
                    Placed::Poor(b) => {
                        poor.push((j, b));
                        // The next ones depend on whether it is kept.
                        if design.kept.last() != Some(&j) {
                            break;
                        }
                    }
                    Placed::Unknown => return Ok(None),
                }
            }
            let Some(&(j, _)) = poor.first() else {
                return Ok(Some(design));
            };
            design.replace(&poor);
            // With better columns, again from the first of them.
            first = j;
            let before = design.kept.partition_point(|&j| j < first);
            design.kept.truncate(before);
            design.factor.truncate(before);
        }
        Ok(None)
    }

    fn product(&self, a: usize, b: usize) -> f64 {
        self.products[a * self.columns.len() + b]
    }

    fn column(&self, j: usize) -> AuxColumn<'_> {
        match &self.residuals[j] {
            Some((values, _)) => AuxColumn::Stored(values),
            None => self.columns[j],
        }
    }

    /// Whether [`aux_ols_fit_w`] leaves out a column if it leaves out all below `norm` of what is
    /// left of it. `None` if that is too close.
    fn is_below_limit(&self, j: usize, norm: f64) -> Option<bool> {
        let limit = Self::LEAST_SHARE * self.squares[j];
        let share = norm * norm / limit;
        ((share - 1.0).abs() > Self::CLOSE).then_some(share < 1.0)
    }

    /// The share of the norms in a sum of columns by which rounding can move it.
    fn steps(&self) -> f64 {
        (1000 + 16 * self.size) as f64 * f64::EPSILON
    }

    /// How far rounding can have moved the residuals in place of column `j`.
    fn moved(&self, j: usize) -> f64 {
        self.residuals[j].as_ref().map_or(0.0, |(_, moved)| *moved)
    }

    /// How far the first columns kept, times their coefficients `b`, can be from where they should
    /// be: a small residual that rounding moved counts as often as its coefficient is large.
    fn drift(&self, b: &[f64]) -> f64 {
        let moved = self.kept.iter().map(|&i| self.moved(i));
        b.iter().zip(moved).map(|(b, moved)| b.abs() * moved).sum()
    }

    /// Whether the residuals in place of a column are exact enough for every sum of the columns.
    fn is_exact(&self) -> bool {
        let is_exact = |&j: &usize| self.moved(j) <= Self::EXACT * self.product(j, j).sqrt();
        self.kept.iter().all(is_exact)
    }

    /// Keep column `j`, or leave it out as [`aux_ols_fit_w`] does.
    fn place(&mut self, j: usize) -> Placed {
        /// The share of a column that must be left for its cross products to be used.
        const ENOUGH: f64 = 1e-4;

        let size = self.squares[j] / Self::LEAST_SQUARES;
        if size <= 1.0 - Self::CLOSE {
            return Placed::KeptOrLeftOut;
        }
        let moved = self.moved(j);
        let own = self.product(j, j);
        if self.is_below_limit(j, own.sqrt() + moved) == Some(true) {
            return Placed::KeptOrLeftOut;
        }
        let mut row: Vec<f64> = self.kept.iter().map(|&i| self.product(j, i)).collect();
        self.solve_lower(&mut row);
        let left = own - dot(&row, &row);
        // Rounding changes a cross product by a tiny share of the norms of its columns, and so what
        // is left by as much of the norms times the coefficients of the regression on `kept`.
        let mut b = row.clone();
        self.solve_upper(&mut b);
        let reach = own.sqrt() + self.sizes(&b).sum::<f64>();
        let rounding = self.steps() * reach * reach;
        let moved = moved + self.drift(&b);
        if !(size > 1.0 + Self::CLOSE && rounding.is_finite() && moved.is_finite()) {
            return Placed::Unknown;
        }
        let most = (left.max(0.0) + rounding).sqrt() + moved;
        if self.is_below_limit(j, most) == Some(true) {
            return Placed::KeptOrLeftOut;
        }
        let least = (left - rounding).max(0.0).sqrt() - moved;
        let kept = self.is_below_limit(j, least.max(0.0)) == Some(false);
        if kept {
            row.push(left.sqrt());
            self.kept.push(j);
            self.factor.push(row);
        }
        if left - rounding <= ENOUGH * own {
            Placed::Poor(b)
        } else if kept {
            Placed::KeptOrLeftOut
        } else {
            Placed::Unknown
        }
    }

    /// Replaces columns by their residuals.
    fn replace(&mut self, poor: &[(usize, Vec<f64>)]) {
        let mut rest: Vec<Vec<f64>> = poor.iter().map(|p| self.column(p.0).values()).collect();
        // The coefficients are on the columns as they are, and `subtract` takes the residuals of the
        // ones before.
        let mut b: Vec<Vec<f64>> = poor.iter().map(|p| p.1.clone()).collect();
        for (i, b) in b.iter_mut().enumerate() {
            for (_, earlier) in poor[..i].iter().rev() {
                let (before, at) = b.split_at_mut(earlier.len());
                before
                    .iter_mut()
                    .zip(earlier)
                    .for_each(|(b, c)| *b += at[0] * c);
            }
        }
        let replaced: Vec<usize> = poor.iter().map(|p| p.0).collect();
        self.subtract(&b, &replaced, &mut rest);
        let p = self.columns.len();
        let mut used = Vec::new();
        for ((&j, b), rest) in replaced.iter().zip(&b).zip(rest) {
            let square = |(i, v): (usize, &f64)| self.w.map_or(1.0, |w| w[i]) * v * v;
            let own = rest.iter().enumerate().map(square).sum::<f64>();
            // The residuals of the ones before are already in place here.
            let reach = self.product(j, j).sqrt() + self.sizes(b).sum::<f64>();
            let moved = self.moved(j) + self.steps() * reach + self.drift(b);
            self.products[j * p + j] = own;
            self.residuals[j] = Some((rest, moved));
            if self.is_below_limit(j, own.sqrt() + moved) != Some(true) {
                used.push(j);
            }
        }
        let columns: Vec<AuxColumn> = (0..p).map(|j| self.column(j)).collect();
        let values: Vec<AuxColumn> = used.iter().map(|&j| self.column(j)).collect();
        let values: Vec<&[f64]> = values.into_iter().map(AuxColumn::whole).collect();
        let products = self.cross_products(&columns, &values);
        for (j, products) in used.into_iter().zip(products.chunks(p)) {
            for (l, &product) in products.iter().enumerate() {
                self.products[l * p + j] = product;
                self.products[j * p + l] = product;
            }
        }
    }

    /// The norms of the first columns kept times their coefficients `b`.
    fn sizes(&self, b: &[f64]) -> impl Iterator<Item = f64> {
        let norms = self.kept.iter().map(|&i| self.product(i, i).sqrt());
        b.iter().zip(norms).map(|(b, norm)| b.abs() * norm)
    }

    /// Subtracts from each of `values` the first columns kept times their coefficients, one after
    /// another. The first of `values` are to stand for the columns `replaced`, and already do so for
    /// the ones behind them.
    fn subtract(&self, b: &[Vec<f64>], replaced: &[usize], values: &mut [Vec<f64>]) {
        let terms = |b: &Vec<f64>| -> Vec<(usize, f64)> {
            // Terms this small do not matter, and with dummies most are. The size of the residuals
            // that stand for a column is not known here.
            let sizes = self.kept.iter().zip(self.sizes(b));
            let known = sizes.filter(|(j, _)| !replaced.contains(j));
            let least = 1e-18 * known.map(|(_, size)| size).sum::<f64>() / b.len() as f64;
            let terms = self.kept.iter().copied().zip(b.iter().copied());
            terms
                .zip(self.sizes(b))
                .filter(|((j, _), size)| *size > least || replaced.contains(j))
                .map(|(term, _)| term)
                .collect()
        };
        let terms: Vec<Vec<(usize, f64)>> = b.iter().map(terms).collect();
        let chunks = self.columns[0].n_rows().div_ceil(CHUNK_SIZE);
        let mut parts: Vec<Vec<&mut [f64]>> = (0..chunks).map(|_| Vec::new()).collect();
        for values in values {
            let chunks = values.chunks_mut(CHUNK_SIZE);
            parts
                .iter_mut()
                .zip(chunks)
                .for_each(|(part, chunk)| part.push(chunk));
        }
        let parts = parts.into_iter().enumerate().collect();
        for_each_task(
            self.threads,
            parts,
            |(chunk, mut parts): (usize, Vec<&mut [f64]>)| {
                let mut buffer = Vec::new();
                for tile in (0..parts.first().map_or(0, |part| part.len())).step_by(TILE) {
                    let lo = chunk * CHUNK_SIZE + tile;
                    for (i, terms) in terms.iter().enumerate() {
                        let (done, part) = parts.split_at_mut(i);
                        let hi = part[0].len().min(tile + TILE);
                        let out = &mut part[0][tile..hi];
                        for &(j, b) in terms {
                            let x = match replaced.iter().position(|&l| l == j) {
                                Some(l) => &done[l][tile..hi],
                                None => self.column(j).part(lo, lo + out.len(), &mut buffer),
                            };
                            add_scaled(out, -b, x);
                        }
                    }
                }
            },
        );
    }

    /// The cross products of `columns` with each of `values`, one after another.
    fn cross_products(&self, columns: &[AuxColumn<'_>], values: &[&[f64]]) -> Vec<f64> {
        let n = self.columns[0].n_rows();
        let mut total = vec![0.0; columns.len() * values.len()];
        let mut sums = vec![total.clone(); n.div_ceil(CHUNK_SIZE)];
        let parts = sums.iter_mut().enumerate().collect();
        for_each_task(
            self.threads,
            parts,
            |(chunk, sums): (usize, &mut Vec<f64>)| {
                let (mut buffer, mut weighted) = (Vec::new(), Vec::new());
                let end = n.min((chunk + 1) * CHUNK_SIZE);
                for lo in (chunk * CHUNK_SIZE..end).step_by(TILE) {
                    let hi = end.min(lo + TILE);
                    weighted.clear();
                    for values in values {
                        let values = values[lo..hi].iter();
                        match self.w {
                            Some(w) => weighted.extend(values.zip(&w[lo..hi]).map(|(v, w)| v * w)),
                            None => weighted.extend(values),
                        }
                    }
                    for (i, x) in columns.iter().enumerate() {
                        let x = x.part(lo, hi, &mut buffer);
                        let sums = sums.iter_mut().skip(i).step_by(columns.len());
                        for (sum, values) in sums.zip(weighted.chunks(hi - lo)) {
                            *sum += dot(x, values);
                        }
                    }
                }
            },
        );
        for sums in sums {
            total
                .iter_mut()
                .zip(sums)
                .for_each(|(total, sum)| *total += sum);
        }
        total
    }

    /// Solves `L z = g` for the leading rows of the factor.
    fn solve_lower(&self, g: &mut [f64]) {
        for i in 0..g.len() {
            let row = &self.factor[i];
            g[i] = (g[i] - dot(&g[..i], &row[..i])) / row[i];
        }
    }

    /// Solves `L' b = z` for the leading rows of the factor.
    fn solve_upper(&self, z: &mut [f64]) {
        for i in (0..z.len()).rev() {
            let row = &self.factor[i];
            z[i] /= row[i];
            let (before, b) = z.split_at_mut(i);
            before.iter_mut().zip(row).for_each(|(z, l)| *z -= l * b[0]);
        }
    }

    /// The fitted values and the rank of the regression of outcome `which` on the first `size`
    /// columns. `None` if the solution does not settle, if the residuals in place of a column are not
    /// exact enough for it, or if only rounding is left of the outcome: a test then divides rounding
    /// by rounding, and keeps what the old loop makes of it.
    fn fit(&self, which: usize, size: usize) -> Option<(Vec<f64>, usize)> {
        let rank = self.kept.partition_point(|&j| j < size);
        let kept = &self.kept[..rank];
        let columns: Vec<AuxColumn> = kept.iter().map(|&j| self.column(j)).collect();
        let outcome = self.size + which;
        let mut step: Vec<f64> = kept.iter().map(|&j| self.product(j, outcome)).collect();
        let mut b = vec![0.0; rank];
        let mut last = f64::INFINITY;
        let y = self.columns[outcome].whole();
        // Each round adds the fit of the residuals, which makes the error smaller by the same factor.
        for _ in 0..6 {
            self.solve_lower(&mut step);
            let moved = dot(&step, &step).sqrt();
            self.solve_upper(&mut step);
            b.iter_mut().zip(&step).for_each(|(b, step)| *b += step);
            let reach = self.product(outcome, outcome).sqrt() + self.sizes(&b).sum::<f64>();
            if !reach.is_finite() {
                return None;
            }
            let mut rest = [y.to_vec()];
            self.subtract(std::slice::from_ref(&b), &[], &mut rest);
            let [mut rest] = rest;
            // The next step would be about this small.
            if last.is_finite() && moved.min(moved * (moved / last)) <= f64::EPSILON * reach {
                let most = Self::EXACT * self.product(outcome, outcome).sqrt();
                if self.drift(&b) > most || dot(&rest, &rest) <= 1e-24 * dot(y, y) {
                    return None;
                }
                rest.iter_mut()
                    .zip(y)
                    .for_each(|(rest, y)| *rest = y - *rest);
                return Some((rest, rank));
            }
            step = self.cross_products(&columns, &[&rest]);
            last = moved;
        }
        None
    }
}

/// Rows of a design that are read at once.
const TILE: usize = 512;

/// Whether [`aux_ols_fit_w`] takes no noticeable time, or less memory than the cross products.
fn aux_is_small(columns: usize, rows: usize) -> bool {
    columns > rows || rows as f64 * (columns as f64).powi(2) < 2e6
}

/// [`aux_ols_fit_w`] for each of `fits`, an outcome and the number of leading `columns` to regress it
/// on.
fn aux_ols_fits(
    session: &StataSession,
    columns: &[AuxColumn<'_>],
    fits: &[(&[f64], usize)],
    w: &[f64],
) -> Result<Vec<(Vec<f64>, usize)>, SessionError> {
    if !aux_is_small(columns.len(), w.len()) {
        let outcomes: Vec<&[f64]> = fits.iter().map(|fit| fit.0).collect();
        if let Some(design) = AuxDesign::new(session, columns, None, &outcomes, w)? {
            let fits = fits.iter().enumerate();
            let done = fits.map(|(which, &(_, size))| design.fit(which, size));
            if let Some(done) = done.collect() {
                return Ok(done);
            }
        }
    }
    let columns: Vec<Vec<f64>> = columns.iter().map(|x| x.values()).collect();
    let fits = fits.iter();
    Ok(fits
        .map(|&(y, size)| aux_ols_fit_w(&columns[..size], y, w))
        .collect())
}

/// [`aux_ols_fit_w`] of `y` on `columns`.
fn aux_ols_fit(
    session: &StataSession,
    columns: &[AuxColumn<'_>],
    y: &[f64],
    w: &[f64],
) -> Result<(Vec<f64>, usize), SessionError> {
    let mut fits = aux_ols_fits(session, columns, &[(y, columns.len())], w)?;
    Ok(fits.remove(0))
}

/// [`aux_ols_fit_w`] of `y` on a constant, the columns `x` and all products of two of them, without
/// weights.
fn aux_ols_fit_products(
    session: &StataSession,
    x: &[Vec<f64>],
    y: &[f64],
) -> Result<(Vec<f64>, usize), SessionError> {
    fn regressors<'a>(ones: &'a [f64], x: &'a [Vec<f64>]) -> Vec<AuxColumn<'a>> {
        let stored = x.iter().map(|x| AuxColumn::Stored(x));
        let products =
            (0..x.len()).flat_map(|a| (a..x.len()).map(move |b| AuxColumn::Product(&x[a], &x[b])));
        let all = std::iter::once(AuxColumn::Stored(ones)).chain(stored);
        all.chain(products).collect()
    }
    /// Most products of dummies are zero everywhere.
    fn nonzero<T: Copy>(all: &[T], squares: &[f64]) -> Vec<T> {
        let pairs = all.iter().zip(squares);
        pairs
            .filter(|(_, sum)| **sum != 0.0)
            .map(|(&x, _)| x)
            .collect()
    }
    let n = y.len();
    let ones = vec![1.0; n];
    let columns = regressors(&ones, x);
    let mut squares = vec![0.0; columns.len()];
    let sums = columns.iter().zip(&mut squares).collect();
    for_each_task(
        session.processors(),
        sums,
        |(x, sum): (&AuxColumn, &mut f64)| {
            let mut buffer = Vec::new();
            for lo in (0..n).step_by(TILE) {
                let x = x.part(lo, n.min(lo + TILE), &mut buffer);
                *sum += dot(x, x);
            }
        },
    );
    let columns = nonzero(&columns, &squares);
    if !aux_is_small(columns.len(), n) {
        // Next to a constant and `x`, the products of `x` less their means leave the same. They are
        // far less collinear with them.
        let less_mean = |x: &Vec<f64>| -> Vec<f64> {
            let mean = x.iter().sum::<f64>() / n as f64;
            x.iter().map(|x| x - mean).collect()
        };
        let centered: Vec<Vec<f64>> = x.iter().map(less_mean).collect();
        let centered = nonzero(&regressors(&ones, &centered), &squares);
        let squares = nonzero(&squares, &squares);
        let design = AuxDesign::new(session, &centered, Some(squares), &[y], &ones)?;
        if let Some(design) = design
            && design.kept.get(x.len()) == Some(&x.len())
            && let Some(fit) = design.fit(0, centered.len())
        {
            return Ok(fit);
        }
    }
    aux_ols_fit(session, &columns, y, &ones)
}

/// Work of `estat_vif` (rows times cubed regressors) up to which one regression for each regressor
/// takes no noticeable time.
const VIF_SMALL_WORK: f64 = 1e7;

/// The variance inflation factors of all `cols` from one inverse of their cross products:
/// `VIF_j = inverse_jj * TSS_j`. `centered` is about the means, as next to a constant.
///
/// They differ from those of `estat_vif`'s regression for each regressor by rounding. `None` where
/// that could be seen, and that regression has to decide: the factor is so large that `1 - R2` has
/// few digits left, it is as good as tied with another one while the table is `sorted`, or a printed
/// digit depends on its last bits. So it is for all of them when such a regression could leave out
/// a regressor as collinear.
fn vifs_at_once(
    cols: &[Vec<f64>],
    w: &[f64],
    centered: bool,
    sorted: bool,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Vec<Option<f64>>, SessionError> {
    /// `aux_ols_fit_w` leaves out a column at a share of 1e-11 unexplained, and any with a sum of
    /// squares of 1e-24.
    const LEAST_SHARE: f64 = 1e-10;
    const LEAST_SQUARES: f64 = 1e-23;
    const LARGEST: f64 = 1e6;
    /// Far above the rounding of either way.
    const SAME: f64 = 1e-9;

    let k = cols.len();
    let columns: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let (inverse, means, _) =
        crate::estimation::gram::invert_gram_or_tsqr(&columns, Some(w), centered, threads, cancel)?;
    let wsum: f64 = w.iter().sum();
    let sum_of_squares = |v: &[f64], mean: f64| -> f64 {
        let terms = v.iter().zip(w);
        terms.map(|(&v, &wi)| wi * (v - mean).powi(2)).sum()
    };
    // What all other columns leave of one, and what they leave of the constant.
    let mut enough = (0..k).all(|j| {
        let (left, all) = (1.0 / inverse[(j, j)], sum_of_squares(&cols[j], 0.0));
        left.is_finite() && left > LEAST_SHARE * all && all > LEAST_SQUARES
    });
    if centered {
        let of_means = (0..k).flat_map(|a| (0..k).map(move |b| (a, b)));
        let of_means: f64 = of_means
            .map(|(a, b)| means[a] * inverse[(a, b)] * means[b])
            .sum();
        enough &= 1.0 / (1.0 + wsum * of_means) > LEAST_SHARE;
    }
    if !enough {
        return Ok(vec![None; k]);
    }
    let vifs: Vec<f64> = (0..k)
        .map(|j| {
            let mean = if centered {
                cols[j].iter().zip(w).map(|(&v, &wi)| wi * v).sum::<f64>() / wsum
            } else {
                0.0
            };
            inverse[(j, j)] * sum_of_squares(&cols[j], mean)
        })
        .collect();
    let printed = |vif: f64| format!("{vif:.2} {:.6}", 1.0 / vif);
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| vifs[a].total_cmp(&vifs[b]));
    let mut out: Vec<Option<f64>> = vifs
        .iter()
        .map(|&vif| {
            let safe = vif <= LARGEST && printed(vif * (1.0 - SAME)) == printed(vif * (1.0 + SAME));
            safe.then_some(vif)
        })
        .collect();
    for pair in order.windows(2).filter(|_| sorted) {
        if vifs[pair[1]] - vifs[pair[0]] <= SAME * vifs[pair[1]] {
            out[pair[0]] = None;
            out[pair[1]] = None;
        }
    }
    Ok(out)
}

/// The design for `estat vif` and for `vif` (`old_form`), after the refusals of Stata 19.5
/// (black-box). `estat vif` follows `regress` and `anova` only. The old form with `uncentered`
/// follows every model of one equation, whose constant then does not count.
fn vif_design(
    session: &mut StataSession,
    uncentered: bool,
    old_form: bool,
) -> Result<OlsDiagData, SessionError> {
    let refuse = |rc, text: &str| Err(SessionError::runtime(rc, text));
    let e = session.e_returns();
    let least_squares = matches!(e.get_macro("cmd"), Some("regress" | "anova"));
    let svy = e.get_macro("prefix") == Some("svy");
    if !old_form && (!least_squares || svy) {
        return refuse(321, "invalid subcommand vif");
    }
    if !uncentered && !least_squares {
        return refuse(301, "last regress estimates not found");
    }
    if svy || matches!(e.get_macro("vce"), Some("bootstrap" | "jackknife")) {
        return refuse(322, "not allowed after a resampling or survey variance");
    }
    let Some(b) = e.get_matrix("b") else {
        return refuse(198, "no regressors");
    };
    let mut equations = b.col_stripes.iter().map(|name| name.0.as_str());
    let first = equations.next().unwrap_or("");
    if first == "/" || equations.any(|name| name != first) {
        return refuse(111, "not allowed after a model with several equations");
    }
    let model = session.active_estimation();
    if model.is_none_or(|m| m.design.columns.len() != b.cols || m.stripes.len() != b.cols) {
        return Err(SessionError::not_implemented("vif after this command"));
    }
    let mut diag = extract_ols_diag(session, "vif")?;
    if !uncentered && !diag.has_cons {
        return refuse(301, "not appropriate after regress, noconstant");
    }
    diag.has_cons &= least_squares;
    if diag.names.is_empty() && !(uncentered && diag.has_cons) {
        return refuse(198, "no regressors");
    }
    diag.check(true)?;
    Ok(diag)
}

fn estat_vif(session: &mut StataSession, args: &str, old_form: bool) -> Result<(), SessionError> {
    let (main, opts) = split_args(args);
    if !main.is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let mut uncentered = false;
    for opt in split_option_tokens(opts) {
        if uncentered || opt.arg.is_some() || !abbrev(&opt.name, "uncentered", 3) {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
        uncentered = true;
    }
    let diag = vif_design(session, uncentered, old_form)?;
    let n = diag.n;
    let ones = vec![1.0; n];
    let w = &diag.weights;
    let wsum: f64 = w.iter().sum();

    let mut all_names = diag.names.clone();
    let mut all_cols = diag.cols.clone();
    if uncentered && diag.has_cons {
        all_names.push("_cons".to_string());
        all_cols.push(ones.clone());
    }

    // Black-box Stata 19.5: from the largest to the smallest, but in the order of the model when it
    // has factor variables. Time-series operators are none.
    let is_factor = |name: &String| name.contains(['.', '#']) && !is_ts_column_name(name);
    let sorted = !diag.names.iter().any(is_factor);
    let k = all_cols.len();
    let at_once = if n as f64 * (k as f64).powi(3) > VIF_SMALL_WORK {
        let (threads, cancel) = (session.processors(), session.cancel_token().clone());
        vifs_at_once(&all_cols, w, !uncentered, sorted, threads, &cancel)?
    } else {
        vec![None; k]
    };

    let mut items: Vec<(String, f64)> = Vec::with_capacity(all_cols.len());
    for j in 0..all_cols.len() {
        // Black-box Stata 19.5: missing for a regressor that no longer varies.
        let still = if uncentered { 0.0 } else { all_cols[j][0] };
        if all_cols[j].iter().all(|&v| v == still) {
            items.push((all_names[j].clone(), f64::INFINITY));
            continue;
        }
        if let Some(vif) = at_once[j] {
            items.push((all_names[j].clone(), vif));
            continue;
        }
        let mut x_other: Vec<Vec<f64>> = all_cols
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != j)
            .map(|(_, c)| c.clone())
            .collect();
        if !uncentered && diag.has_cons {
            x_other.push(ones.clone());
        }
        let yj = &all_cols[j];
        let (yhat, _) = aux_ols_fit_w(&x_other, yj, w);
        let r2 = if uncentered {
            let tss: f64 = yj.iter().zip(w).map(|(&v, &wi)| wi * v * v).sum();
            let rss: f64 = yj
                .iter()
                .zip(&yhat)
                .zip(w)
                .map(|((&a, &b), &wi)| wi * (a - b).powi(2))
                .sum();
            if tss > 0.0 { 1.0 - rss / tss } else { 0.0 }
        } else {
            let ym = yj.iter().zip(w).map(|(&v, &wi)| wi * v).sum::<f64>() / wsum;
            let tss: f64 = yj
                .iter()
                .zip(w)
                .map(|(&v, &wi)| wi * (v - ym).powi(2))
                .sum();
            let rss: f64 = yj
                .iter()
                .zip(&yhat)
                .zip(w)
                .map(|((&a, &b), &wi)| wi * (a - b).powi(2))
                .sum();
            if tss > 0.0 { 1.0 - rss / tss } else { 0.0 }
        };
        let vif = if (1.0 - r2) > 1e-15 {
            1.0 / (1.0 - r2)
        } else {
            f64::INFINITY
        };
        items.push((all_names[j].clone(), vif));
    }
    // Without factor variables, Stata leaves out the regressors whose VIF is missing.
    if sorted {
        items.retain(|item| item.1.is_finite());
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
    }

    let r = session.r_returns_mut();
    r.clear();
    for (idx, (name, vif)) in items.iter().enumerate() {
        let k = idx + 1;
        r.set_scalar(format!("vif_{k}"), StataScalar::from_f64(*vif));
        r.set_macro(format!("name_{k}"), name.clone());
    }
    session.write_output_line("    Variable |       VIF       1/VIF");
    for (name, vif) in &items {
        session.write_output_line(&format!("{name:>12} | {vif:9.2}   {:8.6}", 1.0 / vif));
    }
    Ok(())
}

fn estat_hettest(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (varlist_raw, opts) = split_args(args);
    let mut rhs_flag = false;
    let mut iid_flag = false;
    let mut fstat_flag = false;
    for opt in split_option_tokens(opts) {
        let l = opt.name.to_ascii_lowercase();
        if l == "rhs" {
            rhs_flag = true;
        } else if l == "iid" {
            iid_flag = true;
        } else if abbrev(&l, "fstat", 4) {
            fstat_flag = true;
        } else if abbrev(&l, "normal", 4) {
        } else if abbrev(&l, "mtest", 5) {
            return Err(SessionError::not_implemented("estat hettest, mtest"));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let diag = extract_ols_diag(session, "estat hettest")?;
    if !diag.has_cons {
        return Err(SessionError::runtime(
            301,
            "estat hettest is not valid after regress, noconstant",
        ));
    }
    // Black-box Stata 19.5: `vce(hc2)` and `vce(hc3)` are allowed, with clusters too.
    let is_hc = diag.vce.starts_with("hc");
    if !diag.vcetype.is_empty() && !is_hc || diag.wtype == "pweight" {
        return Err(SessionError::runtime(
            498,
            "estat hettest is not valid after robust/cluster/pweight estimation",
        ));
    }
    diag.check(rhs_flag || !varlist_raw.is_empty())?;
    let n = diag.n;
    let w = &diag.weights;
    let s2 = diag.s2;
    if s2 <= 0.0 {
        return Err(SessionError::runtime(2000, "zero residual variance"));
    }
    let g_full: Vec<f64> = diag.resid.iter().map(|e| e * e / s2).collect();

    let mut z_cols: Vec<Cow<'_, [f64]>> = Vec::new();
    let mut keep_mask = vec![true; n];
    let mut user_raw_cols: Vec<Vec<Option<f64>>> = Vec::new();
    if !varlist_raw.is_empty() {
        session.materialize_deferred_esample();
        let model = session
            .active_estimation()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
        let n_obs = session.dataset().n_obs();
        let esample_slice: &[bool] = match session.e_sample() {
            Some(live) if live.len() == n_obs => live,
            _ => &model.esample,
        };
        let sample_rows: Vec<usize> = esample_slice
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(i))
            .collect();
        let vars = crate::commands::resolve_varlist(session.dataset(), varlist_raw, false)?;
        for vname in vars {
            let v = session
                .dataset()
                .variable(&vname)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
            if !v.storage_type().is_numeric() {
                return Err(SessionError::type_mismatch(format!(
                    "variable {vname} is string; numeric variable required"
                )));
            }
            let mut col = Vec::with_capacity(n);
            for (idx, &r) in sample_rows.iter().enumerate() {
                match v.data().get_num(r) {
                    Some(crate::dataset::StataNum::Finite(x)) if x.is_finite() => {
                        col.push(Some(x));
                    }
                    _ => {
                        keep_mask[idx] = false;
                        col.push(None);
                    }
                }
            }
            user_raw_cols.push(col);
        }
    }
    let all_kept = keep_mask.iter().all(|&k| k);
    if rhs_flag {
        for col in &diag.cols {
            if all_kept {
                z_cols.push(Cow::Borrowed(col));
            } else {
                z_cols.push(
                    col.iter()
                        .enumerate()
                        .filter_map(|(i, &v)| keep_mask[i].then_some(v))
                        .collect(),
                );
            }
        }
    }
    if !user_raw_cols.is_empty() {
        for col in user_raw_cols {
            let filtered: Vec<f64> = col
                .into_iter()
                .enumerate()
                .filter(|&(i, _)| keep_mask[i])
                .map(|(_, v)| v.unwrap_or(0.0))
                .collect();
            z_cols.push(Cow::Owned(filtered));
        }
    } else if !rhs_flag {
        z_cols.push(Cow::Borrowed(&diag.yhat));
    }
    let (g_dep, w_sub): (Vec<f64>, Vec<f64>) = if keep_mask.iter().all(|&k| k) {
        (g_full, w.clone())
    } else {
        let g_s: Vec<f64> = g_full
            .into_iter()
            .enumerate()
            .filter_map(|(i, v)| keep_mask[i].then_some(v))
            .collect();
        let w_s: Vec<f64> = w
            .iter()
            .enumerate()
            .filter_map(|(i, &wi)| keep_mask[i].then_some(wi))
            .collect();
        (g_s, w_s)
    };
    let n_sub = g_dep.len();
    if n_sub < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let wsum_sub: f64 = w_sub.iter().sum();
    let nf_sub: f64 = if diag.wtype == "fweight" {
        wsum_sub
    } else if diag.wtype == "iweight" {
        trunc_iweight_sum(wsum_sub)
    } else {
        n_sub as f64
    };
    z_cols.push(Cow::Owned(vec![1.0; n_sub]));

    let columns: Vec<AuxColumn> = z_cols.iter().map(|x| AuxColumn::Stored(x)).collect();
    let (ghat, rank) = aux_ols_fit(session, &columns, &g_dep, &w_sub)?;
    let df = (rank.saturating_sub(1)) as f64;
    let g_mean = g_dep
        .iter()
        .zip(&w_sub)
        .map(|(&g, &wi)| wi * g)
        .sum::<f64>()
        / wsum_sub;
    let mss: f64 = ghat
        .iter()
        .zip(&w_sub)
        .map(|(&gh, &wi)| wi * (gh - g_mean).powi(2))
        .sum();
    let tss: f64 = g_dep
        .iter()
        .zip(&w_sub)
        .map(|(&g, &wi)| wi * (g - g_mean).powi(2))
        .sum();
    let rss = (tss - mss).max(0.0);

    let r = session.r_returns_mut();
    r.clear();
    // Black-box Stata 19.5: `iid` takes precedence over `fstat` when both are specified.
    if fstat_flag && !iid_flag {
        let df_r = nf_sub - (rank as f64);
        // Black-box Stata 19.5: under `[iw]`, `F` uses the untruncated weight sum
        // `wsum_sub - rank` in the residual-variance denominator while `r(df_r)` and `p`
        // use the truncated integer `df_r`.
        let df_r_denom = if diag.wtype == "iweight" {
            wsum_sub - (rank as f64)
        } else {
            df_r
        };
        let f_val = if df > 0.0 && df_r > 0.0 && df_r_denom > 0.0 && rss > 0.0 {
            (mss / df) / (rss / df_r_denom)
        } else {
            f64::NAN
        };
        let p = f_tail(df, df_r, f_val);
        r.set_scalar("F", StataScalar::from_f64(f_val));
        r.set_scalar("df_m", StataScalar::Float(df));
        r.set_scalar("df_r", StataScalar::Float(df_r));
        r.set_scalar("p", StataScalar::from_f64(p));
        session.write_output_line(&format!(
            "Breusch-Pagan / Cook-Weisberg test for heteroskedasticity: F({df:.0}, {df_r:.0}) = {f_val:.2}, Prob > F = {p:.4}"
        ));
    } else {
        let chi2 = if iid_flag {
            if tss > 0.0 { nf_sub * (mss / tss) } else { 0.0 }
        } else {
            0.5 * mss
        };
        let p = chi2_tail(df, chi2);
        r.set_scalar("chi2", StataScalar::from_f64(chi2));
        r.set_scalar("df", StataScalar::Float(df));
        r.set_scalar("p", StataScalar::from_f64(p));
        session.write_output_line(&format!(
            "Breusch-Pagan / Cook-Weisberg test for heteroskedasticity: chi2({df:.0}) = {chi2:.2}, Prob > chi2 = {p:.4}"
        ));
    }
    Ok(())
}

fn estat_imtest(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (_, opts) = split_args(args);
    let mut white_opt = false;
    for opt in split_option_tokens(opts) {
        let l = opt.name.to_ascii_lowercase();
        if l == "white" {
            white_opt = true;
        } else if !abbrev(&l, "preserve", 4) {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let diag = extract_ols_diag(session, "estat imtest")?;
    // Black-box Stata 19.5: `estat imtest` rejects any estimation weights (`r(101)`) and
    // clustered VCE (`r(498)`), but is valid after unweighted `regress ..., vce(robust)`.
    if !diag.wtype.is_empty() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    if session.e_returns().get_macro("clustvar").is_some() {
        return Err(SessionError::runtime(
            498,
            "estat imtest is not valid after clustered estimation",
        ));
    }
    diag.check(true)?;
    let n = diag.n;
    let nf = diag.n_eff;
    let w = &diag.weights;
    let e = &diag.resid;
    let e2: Vec<f64> = e.iter().map(|v| v * v).collect();
    let s2 = diag.s2;

    // 1. White's heteroskedasticity test: regress e^2 on all x_j, x_j * x_k, and constant.
    let (e2_hat, rank_h) = aux_ols_fit_products(session, &diag.cols, &e2)?;
    let df_h = (rank_h.saturating_sub(1)) as f64;
    let explained_about = |center: f64| {
        let ss = |values: &[f64]| -> f64 {
            let squares = values
                .iter()
                .zip(w)
                .map(|(&v, &wi)| wi * (v - center).powi(2));
            squares.sum()
        };
        let total = ss(&e2);
        if total > 0.0 {
            nf * (ss(&e2_hat) / total)
        } else {
            0.0
        }
    };
    let chi2_h = explained_about(s2);
    // White's test takes the mean of today's squared residuals, the same in unchanged data.
    let mean = e2.iter().zip(w).map(|(&v, &wi)| wi * v).sum::<f64>() / nf;
    let chi2_white = explained_about(mean);

    // 2. Skewness component: regress `e^3 - 3*s2*e` on `[X, 1]`, `chi2_s = N * R^2_uncentered`.
    let s_dep: Vec<f64> = e.iter().map(|&v| v * v * v - 3.0 * s2 * v).collect();
    let ones = vec![1.0; n];
    let mut s_cols: Vec<AuxColumn> = diag.cols.iter().map(|x| AuxColumn::Stored(x)).collect();
    s_cols.push(AuxColumn::Stored(&ones));
    let (s_hat, rank_s) = aux_ols_fit(session, &s_cols, &s_dep, w)?;
    let df_s = (rank_s.saturating_sub(1)) as f64;
    let s_ss: f64 = s_dep.iter().zip(w).map(|(&v, &wi)| wi * v * v).sum();
    let s_hat_ss: f64 = s_hat.iter().zip(w).map(|(&v, &wi)| wi * v * v).sum();
    let chi2_s = if s_ss > 0.0 {
        nf * (s_hat_ss / s_ss)
    } else {
        0.0
    };

    // 3. Kurtosis component: `d_k = e^4 - 6*s2*e^2 + 3*s2^2`, `chi2_k = N * mean(d_k)^2 / mean(d_k^2)`.
    let k_dep: Vec<f64> = e
        .iter()
        .map(|&v| v.powi(4) - 6.0 * s2 * v * v + 3.0 * s2 * s2)
        .collect();
    let k_mean = k_dep.iter().zip(w).map(|(&v, &wi)| wi * v).sum::<f64>() / nf;
    let k_sq_mean = k_dep.iter().zip(w).map(|(&v, &wi)| wi * v * v).sum::<f64>() / nf;
    let chi2_k = if k_sq_mean > 0.0 {
        nf * (k_mean * k_mean) / k_sq_mean
    } else {
        0.0
    };
    let df_k = 1.0;

    let chi2_t = chi2_h + chi2_s + chi2_k;
    let df_t = df_h + df_s + df_k;

    let r = session.r_returns_mut();
    r.clear();
    if white_opt {
        r.set_scalar("chi2", StataScalar::from_f64(chi2_white));
        r.set_scalar("df", StataScalar::Float(df_h));
        r.set_scalar("p", StataScalar::from_f64(chi2_tail(df_h, chi2_white)));
    }
    r.set_scalar("chi2_h", StataScalar::from_f64(chi2_h));
    r.set_scalar("df_h", StataScalar::Float(df_h));
    r.set_scalar("chi2_s", StataScalar::from_f64(chi2_s));
    r.set_scalar("df_s", StataScalar::Float(df_s));
    r.set_scalar("chi2_k", StataScalar::from_f64(chi2_k));
    r.set_scalar("df_k", StataScalar::Float(df_k));
    r.set_scalar("chi2_t", StataScalar::from_f64(chi2_t));
    r.set_scalar("df_t", StataScalar::Float(df_t));
    session.write_output_line("Cameron & Trivedi's decomposition of IM-test");
    session.write_output_line(&format!(
        "  Heteroskedasticity: chi2({df_h:.0}) = {chi2_h:.2}, p = {:.4}",
        chi2_tail(df_h, chi2_h)
    ));
    session.write_output_line(&format!(
        "  Skewness:           chi2({df_s:.0}) = {chi2_s:.2}, p = {:.4}",
        chi2_tail(df_s, chi2_s)
    ));
    session.write_output_line(&format!(
        "  Kurtosis:           chi2({df_k:.0}) = {chi2_k:.2}, p = {:.4}",
        chi2_tail(df_k, chi2_k)
    ));
    session.write_output_line(&format!(
        "  Total:              chi2({df_t:.0}) = {chi2_t:.2}, p = {:.4}",
        chi2_tail(df_t, chi2_t)
    ));
    Ok(())
}

/// Legacy `stphtest [, detail log rank km]` alias for `estat phtest` after `stcox`.
/// Black-box Stata 19.5: full command name only (`stph`/`stpht` are `r(199)`), returns `r(301)`
/// when the active estimation command is not `stcox`/`cox` (whereas `estat phtest` returns `r(321)`).
pub fn exec_stphtest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let e_cmd = session.e_returns().get_macro("cmd").unwrap_or("");
    if !matches!(e_cmd, "cox" | "stcox" | "stcox_fr") {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    estat_phtest(session, rest)
}

/// Grambsch & Therneau (1994) proportional-hazards test (`estat phtest`) after `stcox`.
fn estat_phtest(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e_cmd = session.e_returns().get_macro("cmd").unwrap_or("");
    if !matches!(e_cmd, "cox" | "stcox" | "stcox_fr") {
        return Err(SessionError::runtime(
            321,
            "estat phtest is only valid after stcox",
        ));
    }
    if session.dataset().characteristic("_dta", "_dta") != Some("st") {
        let message = "data not st; use stset to declare";
        return Err(SessionError::runtime(119, message));
    }
    if session
        .e_returns()
        .get_macro("texp")
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err(SessionError::runtime(
            198,
            "estat phtest not allowed after stcox with tvc()",
        ));
    }
    let (_, opts) = split_args(args);
    let mut detail = false;
    let mut log_time = false;
    let mut rank_time = false;
    let mut km_time = false;
    for opt in split_option_tokens(opts) {
        let l = opt.name.to_ascii_lowercase();
        if abbrev(&l, "detail", 1) {
            detail = true;
        } else if l == "log" {
            log_time = true;
        } else if l == "rank" {
            rank_time = true;
        } else if l == "km" {
            km_time = true;
        } else if matches!(l.as_str(), "plot" | "bwidth" | "msymbol" | "yline") {
            return Err(SessionError::not_implemented(format!("estat phtest, {l}")));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if [log_time, rank_time, km_time]
        .into_iter()
        .filter(|&on| on)
        .count()
        > 1
    {
        return Err(SessionError::runtime(
            198,
            "only one of log, rank and km is allowed",
        ));
    }
    let e_wtype = session
        .e_returns()
        .get_macro("wtype")
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !e_wtype.is_empty() {
        return Err(SessionError::not_implemented(
            "estat phtest after weighted stcox",
        ));
    }
    let e_ties = session
        .e_returns()
        .get_macro("ties")
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let e_method = session
        .e_returns()
        .get_macro("method")
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let use_efron = e_ties == "efron" || e_method == "efron";
    let strata_vars: Vec<String> = session
        .e_returns()
        .get_macro("strata")
        .unwrap_or("")
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let offset_var: Option<String> = session
        .e_returns()
        .get_macro("offset")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let sample = sample_mask(session, 111)?;
    let model = session
        .active_estimation()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let ds = session.dataset();
    let t_var = ds
        .variable("_t")
        .ok_or_else(|| SessionError::runtime(111, "stset time variable _t not found"))?;
    let d_var = ds
        .variable("_d")
        .ok_or_else(|| SessionError::runtime(111, "stset failure variable _d not found"))?;
    let t0_var = ds.variable("_t0");
    let offset_col = match &offset_var {
        Some(ov) => Some(
            ds.variable(ov)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {ov} not found")))?,
        ),
        None => None,
    };
    let mut strata_cols = Vec::with_capacity(strata_vars.len());
    for sv in &strata_vars {
        strata_cols.push(
            ds.variable(sv)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {sv} not found")))?,
        );
    }

    let active_cols: Vec<usize> = model
        .design
        .columns
        .iter()
        .enumerate()
        .filter_map(|(j, c)| (!c.is_omitted).then_some(j))
        .collect();
    let k = active_cols.len();
    if k == 0 {
        return Err(SessionError::runtime(321, "no covariates in stcox model"));
    }

    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    enum StratumAtom {
        Num(u64),
        Str(String),
    }
    struct ObsRow {
        t0: f64,
        t: f64,
        d: bool,
        stratum: Vec<StratumAtom>,
        eb: f64,
    }
    let mut rows: Vec<ObsRow> = Vec::new();
    // The `k` covariates of every row.
    let mut x: Vec<f64> = Vec::new();
    let frailty = log_frailties(session, model, &sample)?;
    let mut design_rows = model.design.rows(ds);
    for (r_idx, &in_s) in sample.iter().enumerate() {
        if !in_s {
            continue;
        }
        let Some(crate::dataset::StataNum::Finite(t)) = t_var.data().get_num(r_idx) else {
            continue;
        };
        let d = matches!(
            d_var.data().get_num(r_idx),
            Some(crate::dataset::StataNum::Finite(v)) if v != 0.0
        );
        let t0 = t0_var
            .and_then(|v| v.data().get_num(r_idx))
            .and_then(|v| match v {
                crate::dataset::StataNum::Finite(x) => Some(x),
                _ => None,
            })
            .unwrap_or(0.0);
        let off = offset_col
            .and_then(|v| v.data().get_num(r_idx))
            .and_then(|v| match v {
                crate::dataset::StataNum::Finite(x) => Some(x),
                _ => None,
            })
            .unwrap_or(0.0);
        let off = off + frailty.as_ref().map_or(0.0, |nu| nu[r_idx]);
        let mut stratum = Vec::with_capacity(strata_cols.len());
        for sc in &strata_cols {
            let atom = match sc.data().get(r_idx) {
                Some(crate::dataset::StataValue::Numeric(crate::dataset::StataNum::Finite(v))) => {
                    let norm = if v == 0.0 { 0.0 } else { v };
                    StratumAtom::Num(norm.to_bits())
                }
                Some(crate::dataset::StataValue::Str(s)) => StratumAtom::Str(s),
                Some(crate::dataset::StataValue::StrBytes(b)) => {
                    StratumAtom::Str(crate::byte_text::bytes_to_text(&b).into_owned())
                }
                Some(crate::dataset::StataValue::StrL(l)) => {
                    StratumAtom::Str(crate::byte_text::bytes_to_text(l.as_bytes()).into_owned())
                }
                _ => StratumAtom::Num(u64::MAX),
            };
            stratum.push(atom);
        }
        let raw = design_rows.get(r_idx)?.ok_or_else(changed_data)?;
        let mut xb = off;
        for &cj in &active_cols {
            let xv = raw.get(cj).copied().unwrap_or(0.0);
            let bj = model.b.get(cj).copied().unwrap_or(0.0);
            x.push(xv);
            xb += xv * bj;
        }
        rows.push(ObsRow {
            t0,
            t,
            d,
            stratum,
            eb: xb.exp(),
        });
    }
    drop(design_rows);

    // Extract active covariance matrix V (k x k).
    let p_full = model.b.len();
    let mut v_mat = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..k {
            v_mat[a * k + b] = model.v[active_cols[a] * p_full + active_cols[b]];
        }
    }

    // Group observations by stratum and compute Schoenfeld residuals using the fitted
    // risk-set structure (Breslow or Efron tie handling within each stratum).
    let mut by_stratum: std::collections::BTreeMap<Vec<StratumAtom>, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        by_stratum.entry(row.stratum.clone()).or_default().push(idx);
    }

    let mut fail_times: Vec<f64> = Vec::new();
    // The `k` residuals of every failure.
    let mut schoenfeld: Vec<f64> = Vec::new();
    let swept = SweptRecords::new(
        rows.iter().map(|r| r.eb).collect(),
        &x,
        rows.iter().filter(|r| r.d).count(),
    );
    for stratum_indices in by_stratum.values() {
        let mut uniq_ft: Vec<f64> = stratum_indices
            .iter()
            .filter_map(|&idx| rows[idx].d.then_some(rows[idx].t))
            .collect();
        uniq_ft.sort_by(f64::total_cmp);
        uniq_ft.dedup();
        // Per failure time, the sums over the others at risk and the failing rows.
        let mut risk_sets = Vec::new();
        if let Some(swept) = &swept {
            let records = stratum_indices.iter();
            swept.sweep(
                &uniq_ft,
                records.map(|&i| (i, rows[i].t0, rows[i].t, rows[i].d)),
                |_, dead, others| risk_sets.push((others.totals(), dead.to_vec())),
            );
            risk_sets.reverse();
        }
        for (at, ft) in uniq_ft.into_iter().enumerate() {
            let ((mut s0_all, mut s1_all), look_at) = match risk_sets.get_mut(at) {
                Some((others, dead)) => (std::mem::take(others), &*dead),
                None => ((0.0, vec![0.0; k]), stratum_indices),
            };
            let mut s0_d = 0.0;
            let mut s1_d = vec![0.0; k];
            let mut death_indices: Vec<usize> = Vec::new();
            for &idx in look_at {
                let cand = &rows[idx];
                if cand.t >= ft && cand.t0 < ft {
                    let cand_x = &x[idx * k..(idx + 1) * k];
                    s0_all += cand.eb;
                    for (acc, &xv) in s1_all.iter_mut().zip(cand_x) {
                        *acc += cand.eb * xv;
                    }
                    if cand.d && (cand.t - ft).abs() == 0.0 {
                        death_indices.push(idx);
                        s0_d += cand.eb;
                        for (acc, &xv) in s1_d.iter_mut().zip(cand_x) {
                            *acc += cand.eb * xv;
                        }
                    }
                }
            }
            let dc = death_indices.len();
            if dc == 0 || s0_all <= 0.0 {
                continue;
            }
            let mut xbar = vec![0.0; k];
            if use_efron && dc > 1 {
                let dcf = dc as f64;
                for rep in 0..dc {
                    let frac = (rep as f64) / dcf;
                    let s0 = s0_all - frac * s0_d;
                    if s0 > 0.0 {
                        for j in 0..k {
                            xbar[j] += (s1_all[j] - frac * s1_d[j]) / s0;
                        }
                    }
                }
                for val in &mut xbar {
                    *val /= dcf;
                }
            } else {
                for j in 0..k {
                    xbar[j] = s1_all[j] / s0_all;
                }
            }
            for idx in death_indices {
                fail_times.push(rows[idx].t);
                schoenfeld.extend((0..k).map(|j| x[idx * k + j] - xbar[j]));
            }
        }
    }
    let m = fail_times.len();
    if m < 2 {
        return Err(SessionError::runtime(2001, "insufficient failure events"));
    }
    let mf = m as f64;
    let g_time: Vec<f64> = if km_time {
        // Kaplan-Meier transformation `g(t) = 1 - S_KM(t)` evaluated at each failure time.
        let mut uniq_t: Vec<f64> = fail_times.clone();
        uniq_t.sort_by(f64::total_cmp);
        uniq_t.dedup();
        let sorted = |times: &mut dyn Iterator<Item = f64>| {
            let mut times: Vec<f64> = times.collect();
            times.sort_by(f64::total_cmp);
            times
        };
        // Who enters at or after a time is at risk later on, but not yet. Rows that leave before
        // they enter never are.
        let at_risk = || rows.iter().filter(|r| r.t0 < r.t);
        let entries = sorted(&mut at_risk().map(|r| r.t0));
        let exits = sorted(&mut at_risk().map(|r| r.t));
        let failures = sorted(&mut rows.iter().filter(|r| r.d).map(|r| r.t));
        let before = |times: &[f64], tu: f64| times.partition_point(|&t| t < tu);
        let mut surv = 1.0_f64;
        let mut g_at: Vec<f64> = Vec::with_capacity(uniq_t.len());
        for &tu in &uniq_t {
            let n_risk = (before(&entries, tu) - before(&exits, tu)) as f64;
            let d_u = (failures.partition_point(|&t| t <= tu) - before(&failures, tu)) as f64;
            // Grambsch & Therneau (1994) / Stata `estat phtest, km`: left-continuous
            // Kaplan-Meier transform `g(t) = 1 - S_KM(t-)`.
            g_at.push(1.0 - surv);
            if n_risk > 0.0 {
                surv *= 1.0 - d_u / n_risk;
            }
        }
        fail_times
            .iter()
            .map(|&ft| g_at[before(&uniq_t, ft)])
            .collect()
    } else if log_time {
        fail_times.iter().map(|t| t.max(1e-300).ln()).collect()
    } else if rank_time {
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| fail_times[a].total_cmp(&fail_times[b]));
        let mut rk = vec![0.0; m];
        let mut pos = 0;
        while pos < m {
            let mut end = pos + 1;
            while end < m && (fail_times[order[end]] - fail_times[order[pos]]).abs() == 0.0 {
                end += 1;
            }
            let avg_r = 0.5 * ((pos + 1 + end) as f64);
            for &idx in &order[pos..end] {
                rk[idx] = avg_r;
            }
            pos = end;
        }
        rk
    } else {
        fail_times.clone()
    };
    let g_bar = g_time.iter().sum::<f64>() / mf;
    let g_ss: f64 = g_time.iter().map(|&g| (g - g_bar).powi(2)).sum();

    // Global Grambsch-Therneau test: `chi2 = (sum_i (g_i - g_bar) s_i)' * V * (sum_i (g_i - g_bar) s_i) / g_ss`
    // (Wait: `s_i` are unscaled Schoenfeld residuals; `Cov(sum (g_i - g_bar) s_i) = g_ss * I_hat = g_ss * V^-1`!)
    // So `z = sum (g_i - g_bar) s_i`, `chi2_global = z' * V * z / g_ss`!
    let mut z_vec = vec![0.0; k];
    for (g, resid) in g_time.iter().zip(schoenfeld.chunks_exact(k)) {
        let dg = g - g_bar;
        for (z, s) in z_vec.iter_mut().zip(resid) {
            *z += dg * s;
        }
    }
    let mut chi2_global = 0.0;
    if g_ss > 0.0 {
        for a in 0..k {
            for b in 0..k {
                chi2_global += z_vec[a] * v_mat[a * k + b] * z_vec[b];
            }
        }
        chi2_global = (mf * chi2_global) / g_ss;
    }
    let df = k as f64;
    let p_global = chi2_tail(df, chi2_global.max(0.0));

    let phtest_mat = if detail {
        // Black-box: omitted terms have a row without results.
        let rnames: Vec<String> = model.stripes.iter().map(|(_, s)| s.clone()).collect();
        let mut pht = [f64::NAN, f64::NAN, 1.0, f64::NAN].repeat(rnames.len());
        for j in 0..k {
            // Scaled Schoenfeld residual for covariate j: `(m * V * s_i)_j`.
            let v_j: Vec<f64> = v_mat[j * k..(j + 1) * k].iter().map(|v| mf * v).collect();
            let scaled_j: Vec<f64> = schoenfeld
                .chunks_exact(k)
                .map(|resid| v_j.iter().zip(resid).map(|(v, s)| v * s).sum::<f64>())
                .collect();
            let sm = scaled_j.iter().sum::<f64>() / mf;
            let num: f64 = (0..m)
                .map(|i| (g_time[i] - g_bar) * (scaled_j[i] - sm))
                .sum();
            let s_ss: f64 = scaled_j.iter().map(|&v| (v - sm).powi(2)).sum();
            let rho = if g_ss > 0.0 && s_ss > 0.0 {
                num / (g_ss * s_ss).sqrt()
            } else {
                f64::NAN
            };
            let v_jj = v_mat[j * k + j];
            let c2_j = if g_ss > 0.0 && v_jj > 0.0 {
                let d_j: f64 = (0..m).map(|i| (g_time[i] - g_bar) * scaled_j[i]).sum();
                (d_j * d_j) / (mf * v_jj * g_ss)
            } else {
                f64::NAN
            };
            let row = [rho, c2_j, 1.0, chi2_tail(1.0, c2_j.max(0.0))];
            pht[4 * active_cols[j]..][..4].copy_from_slice(&row);
        }
        Some(plain_matrix(
            &rnames,
            &names(&["rho", "chi2", "df", "p"]),
            &pht,
        ))
    } else {
        None
    };

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("chi2", StataScalar::from_f64(chi2_global));
    r.set_scalar("df", StataScalar::Float(df));
    r.set_scalar("p", StataScalar::from_f64(p_global));
    if let Some(mat) = phtest_mat {
        r.set_matrix("phtest", mat);
    }
    session.write_output_line(&format!(
        "Test of proportional-hazards assumption: global chi2({df:.0}) = {chi2_global:.2}, Prob > chi2 = {p_global:.4}"
    ));
    Ok(())
}

/// Standalone `ovtest` alias for `estat ovtest`.
pub fn exec_ovtest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    estat_ovtest(session, rest)
}

/// Ramsey RESET test (`estat ovtest [, rhs]`): regresses `y` on original `X` plus powers
/// `yhat^2`, `yhat^3`, `yhat^4` (centered/scaled for stability) and runs the joint F-test.
fn estat_ovtest(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (_, opts_raw) = split_args(args);
    let mut use_rhs = false;
    for opt in crate::commands::parse_options(opts_raw)? {
        if opt.name.eq_ignore_ascii_case("rhs") && opt.arg.is_none() {
            use_rhs = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on estat ovtest",
                opt.name
            )));
        }
    }
    let diag = extract_ols_diag(session, "estat ovtest")?;
    if !diag.has_cons {
        return Err(SessionError::runtime(
            301,
            "estat ovtest is not valid after regress, noconstant",
        ));
    }
    diag.check(true)?;
    if use_rhs && (diag.has_factors || diag.names.iter().any(|nm| nm.contains('#'))) {
        return Err(SessionError::not_implemented(
            "estat ovtest, rhs with factor or interaction variables",
        ));
    }
    let n = diag.n;
    let w = &diag.weights;
    let y_vec: Vec<f64> = diag
        .yhat
        .iter()
        .zip(&diag.resid)
        .map(|(yh, e)| yh + e)
        .collect();

    // Build augmented design matrix: original X (+ constant) plus normalized powers.
    let ones = vec![1.0; n];
    let mut aug_cols: Vec<AuxColumn> = diag.cols.iter().map(|x| AuxColumn::Stored(x)).collect();
    if diag.has_cons {
        aug_cols.push(AuxColumn::Stored(&ones));
    }
    let n_base_cols = aug_cols.len();
    let mut powers: Vec<Vec<f64>> = Vec::new();
    if use_rhs {
        for col in &diag.cols {
            let min_v = col.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = col.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let span = (max_v - min_v).max(1e-12);
            for pow in 2..=4 {
                powers.push(
                    col.iter()
                        .map(|&v| ((v - min_v) / span).powi(pow))
                        .collect(),
                );
            }
        }
    } else {
        let min_y = diag.yhat.iter().copied().fold(f64::INFINITY, f64::min);
        let max_y = diag.yhat.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = (max_y - min_y).max(1e-12);
        for pow in 2..=4 {
            powers.push(
                diag.yhat
                    .iter()
                    .map(|&v| ((v - min_y) / span).powi(pow))
                    .collect(),
            );
        }
    }
    aug_cols.extend(powers.iter().map(|x| AuxColumn::Stored(x)));

    let (df1, df2, f_stat) = if diag.wtype == "pweight" {
        // Black-box Stata 19.5: after `regress [pw=w]`, the auxiliary RESET regression inherits
        // `[pw=w]` (hence HC1 robust sandwich VCE), so `estat ovtest` computes the robust Wald
        // F-test on the non-collinear added power columns.
        // It is the same for all bases whose first columns span the same as those of the design.
        let design = if aux_is_small(aug_cols.len(), n) {
            None
        } else {
            AuxDesign::new(session, &aug_cols, None, &[], w)?.filter(AuxDesign::is_exact)
        };
        let basis;
        let (kept_cols, mut x): (Vec<usize>, Vec<AuxColumn>) = if let Some(design) = &design {
            let x = design.kept.iter().map(|&j| design.column(j));
            (design.kept.clone(), x.collect())
        } else {
            let columns: Vec<Vec<f64>> = aug_cols.iter().map(|x| x.values()).collect();
            let kept;
            (basis, kept) = aux_ols_basis(&columns, w);
            (kept, basis.iter().map(|x| AuxColumn::Stored(x)).collect())
        };
        let r_k = kept_cols.len();
        let added_pos: Vec<usize> = kept_cols
            .iter()
            .enumerate()
            .filter_map(|(pos, &c_idx)| (c_idx >= n_base_cols).then_some(pos))
            .collect();
        let df1 = added_pos.len() as f64;
        let df2 = (n as f64) - (r_k as f64);
        if df1 <= 0.0 || df2 <= 0.0 {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        let gram = |x: &[AuxColumn], w: &[f64]| {
            let (threads, cancel) = (session.processors(), session.cancel_token());
            stream_uncentered_gram(x, None, Some(w), threads, cancel).map(|found| found.gram)
        };
        x.push(AuxColumn::Stored(&y_vec));
        let products = gram(&x, w)?;
        x.pop();
        let rows = products.chunks(r_k + 1).take(r_k);
        let xtx: Vec<f64> = rows.clone().flat_map(|row| &row[..r_k]).copied().collect();
        let xty: Vec<f64> = rows.map(|row| row[r_k]).collect();
        let inv_xtx = invert_sym(&xtx, r_k)
            .ok_or_else(|| SessionError::runtime(498, "collinear auxiliary RESET regression"))?;
        let beta = matmul(&inv_xtx, &xty, r_k, r_k, 1);
        let mut resid = y_vec.clone();
        for (x, b) in x.iter().zip(&beta) {
            let x = x.whole().iter();
            resid.iter_mut().zip(x).for_each(|(e, x)| *e -= x * b);
        }
        let squares: Vec<f64> = resid.iter().zip(w).map(|(e, w)| (w * e).powi(2)).collect();
        let meat = gram(&x, &squares)?;
        let q_m = added_pos.len();
        let added = added_pos
            .iter()
            .flat_map(|&pos| &inv_xtx[pos * r_k..][..r_k]);
        let added: Vec<f64> = added.copied().collect();
        let v_sub = matmul(&added, &meat, q_m, r_k, r_k);
        let mut v_sub = matmul(&v_sub, &transpose(&added, q_m, r_k), q_m, r_k, q_m);
        v_sub.iter_mut().for_each(|v| *v *= (n as f64) / df2);
        let f_val = if let Some(v_sub_inv) = crate::estimation::ml_common::invert_sym(&v_sub, q_m) {
            let mut quad = 0.0;
            for ra in 0..q_m {
                for rb in 0..q_m {
                    quad += beta[added_pos[ra]] * v_sub_inv[ra * q_m + rb] * beta[added_pos[rb]];
                }
            }
            quad / df1
        } else {
            f64::NAN
        };
        (df1, df2, f_val)
    } else {
        let both = [(&y_vec[..], n_base_cols), (&y_vec[..], aug_cols.len())];
        let fits = aux_ols_fits(session, &aug_cols, &both, w)?;
        let [(fit0, k0), (yhat_aug, rank_aug)] = &fits[..] else {
            unreachable!("two fits");
        };
        let (k0, rank_aug) = (*k0, *rank_aug);
        let resid0: Vec<f64> = y_vec.iter().zip(fit0).map(|(y, f)| y - f).collect();
        let rss0 = wss(&resid0, w);
        let df1 = rank_aug.saturating_sub(k0) as f64;
        let df2 = diag.n_eff - (rank_aug as f64);
        if df1 <= 0.0 || df2 <= 0.0 {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        let rss1: f64 = y_vec
            .iter()
            .zip(yhat_aug)
            .zip(w)
            .map(|((&y, &yh), &wi)| wi * (y - yh).powi(2))
            .sum();
        let df2_denom = if diag.wtype == "iweight" {
            diag.wsum - (rank_aug as f64)
        } else {
            df2
        };
        let f_stat = if rss1 > 0.0 && df2_denom > 0.0 {
            ((rss0 - rss1).max(0.0) / df1) / (rss1 / df2_denom)
        } else {
            f64::NAN
        };
        (df1, df2, f_stat)
    };
    let p_val = crate::estimation::ml_common::f_tail(df1, df2, f_stat.max(0.0));

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("F", StataScalar::from_f64(f_stat));
    r.set_scalar("df", StataScalar::Float(df1));
    r.set_scalar("df_r", StataScalar::Float(df2));
    r.set_scalar("p", StataScalar::from_f64(p_val));
    session.write_output_line(&format!(
        "Ramsey RESET test: F({df1:.0}, {df2:.0}) = {f_stat:.2}, Prob > F = {p_val:.4}"
    ));
    Ok(())
}

/// Whether the products of each zero of `columns` with cells of `a` are zeros, so that a sum needs
/// only the others.
fn zeros_add_nothing(columns: &[Vec<f64>], a: &[f64]) -> bool {
    let largest = |cells: &[f64]| cells.iter().fold(0.0_f64, |max, cell| max.max(cell.abs()));
    let largest_x = columns.iter().map(|x| largest(x)).fold(0.0, f64::max);
    (largest_x * largest(a)).is_finite() && a.iter().all(|cell| cell.is_finite())
}

/// `x' A x` for every row `x` of `columns`, with `a` stored by rows. The terms of a row are added
/// in the order of the elements of `a`. `skip_zeros` leaves out those of the zeros of a row.
fn row_quadratic_forms(columns: &[Vec<f64>], a: &[f64], skip_zeros: bool) -> Vec<f64> {
    const ROWS: usize = 256;
    // A term from a list takes as long as this many from a block of rows.
    const LIST: f64 = 8.0;
    let n = columns.first().map_or(0, Vec::len);
    let mut out = vec![0.0; n];
    let forms = Covariance::new(a, columns.len());
    let mut lists = vec![Vec::new(); ROWS];
    for (block, out) in out.chunks_mut(ROWS).enumerate() {
        let start = block * ROWS;
        let rows = start..start + out.len();
        if skip_zeros {
            let count = |x: &Vec<f64>| x[rows.clone()].iter().filter(|&&x| x != 0.0).count();
            let found: usize = columns.iter().map(count).sum();
            // The rows have at least as many terms as if each had the same number of cells.
            if (found as f64).powi(2) * LIST < (out.len() as f64 * columns.len() as f64).powi(2) {
                lists.iter_mut().for_each(Vec::clear);
                for (c, x) in columns.iter().enumerate() {
                    let cells = lists.iter_mut().zip(&x[rows.clone()]);
                    for (list, &x) in cells.filter(|&(_, &x)| x != 0.0) {
                        list.push((c, x));
                    }
                }
                for (sum, list) in out.iter_mut().zip(&lists) {
                    *sum = forms.quad_form(list, &[]);
                }
                continue;
            }
        }
        for (left, weights) in columns.iter().zip(a.chunks(columns.len())) {
            for (right, &weight) in columns.iter().zip(weights) {
                let factors = left[rows.clone()].iter().zip(&right[rows.clone()]);
                for (sum, (&l, &r)) in out.iter_mut().zip(factors) {
                    *sum += l * weight * r;
                }
            }
        }
    }
    out
}

/// The cells that are not zero, with their rows, if they are few.
fn few_cells(column: &[f64]) -> Option<Vec<(usize, f64)>> {
    let cells = column.iter().copied().enumerate();
    let cells: Vec<_> = cells
        .filter(|&(_, x)| x != 0.0)
        .take(column.len() / 8 + 1)
        .collect();
    (cells.len() <= column.len() / 8).then_some(cells)
}

/// `dfbeta [varlist] [, stub(name)]`: generate leave-one-out DFBETA influence variables
/// (`_dfbeta_1`, ... or `<stub>1`, ...) after `regress` (black-box verified against StataNow/SE 19.5:
/// `dfbeta_{ik} = (e_i / (1 - h_ii)) * ((X'X)^{-1} X')_{k,i} / (s_{(i)} * sqrt((X'X)^{-1}_{kk}))`).
pub fn exec_dfbeta(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(rest);
    let mut stub: Option<String> = None;
    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "stub" {
            if stub.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option stub() specified more than once",
                ));
            }
            let a = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "option stub() requires a name"))?;
            if !crate::commands::is_valid_stata_name_syntax(a) {
                return Err(SessionError::runtime(
                    198,
                    format!("stub({a}) invalid name"),
                ));
            }
            stub = Some(a.to_string());
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    if e_cmd != "regress" {
        return Err(SessionError::runtime(
            301,
            "dfbeta is only valid after regress",
        ));
    }
    // Black-box Stata 19.5: check VCE (`r(198)`) before weights (`r(398)`) because `[pw=]` sets
    // `vce=robust` and Stata returns `r(198)` after `regress [pw=...]`.
    if session
        .e_returns()
        .get_macro("vcetype")
        .is_some_and(|v| !v.trim().is_empty() && !v.eq_ignore_ascii_case("ols"))
        || session
            .e_returns()
            .get_macro("vce")
            .is_some_and(|v| !v.trim().is_empty() && !v.eq_ignore_ascii_case("ols"))
    {
        return Err(SessionError::runtime(
            198,
            "dfbeta not allowed with robust or clustered VCE",
        ));
    }
    if session
        .e_returns()
        .get_macro("wtype")
        .is_some_and(|w| !w.trim().is_empty())
    {
        return Err(SessionError::runtime(
            398,
            "dfbeta not allowed with weights",
        ));
    }

    // Materialize any time-series columns referenced by the active `regress` model.
    let ts_terms: Vec<String> = if let Some(model) = session.active_estimation() {
        let mut terms = Vec::new();
        if crate::dataset::ts_ops::is_ts_column_name(&model.depvar) {
            terms.push(model.depvar.clone());
        }
        for col in &model.design.columns {
            for comp in &col.components {
                let vn_opt = match comp {
                    crate::estimation::factor::FittedComponent::Continuous { var, .. }
                    | crate::estimation::factor::FittedComponent::FactorLevel { var, .. } => {
                        Some(var.as_str())
                    }
                    crate::estimation::factor::FittedComponent::Constant => None,
                };
                if let Some(vn) = vn_opt
                    && crate::dataset::ts_ops::is_ts_column_name(vn)
                    && !terms.iter().any(|t| t == vn)
                {
                    terms.push(vn.to_string());
                }
            }
        }
        terms
    } else {
        Vec::new()
    };

    struct DfbetaInputs {
        sample_rows: Vec<usize>,
        names: Vec<String>,
        cols: Vec<Vec<f64>>,
        resid: Vec<f64>,
        has_cons: bool,
        design_indices: Vec<usize>,
        cons_design_idx: Option<usize>,
    }

    let build_dfbeta_inputs = |session: &StataSession| -> Result<DfbetaInputs, SessionError> {
        let model = session
            .active_estimation()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
        let ds = session.dataset();
        let y_var = ds.variable(&model.depvar).ok_or_else(|| {
            SessionError::runtime(111, format!("variable {} not found", model.depvar))
        })?;
        let mut active_rows = Vec::new();
        let mut y_vals = Vec::new();
        let mut raw_cols: Vec<Vec<f64>> = vec![Vec::new(); model.design.columns.len()];
        let esample_slice: &[bool] = match session.e_sample() {
            Some(live) if live.len() == ds.n_obs() => live,
            _ => &model.esample,
        };
        let mut design_rows = model.design.rows(ds);
        for (r, &in_sample) in esample_slice.iter().enumerate() {
            if !in_sample {
                continue;
            }
            let Some(crate::dataset::StataNum::Finite(yv)) = y_var.data().get_num(r) else {
                continue;
            };
            let Some(row_vals) = design_rows.get(r)? else {
                continue;
            };
            if row_vals.iter().any(|v| !v.is_finite()) {
                continue;
            }
            active_rows.push(r);
            y_vals.push(yv);
            for (cells, val) in raw_cols.iter_mut().zip(row_vals) {
                cells.push(*val);
            }
        }
        let n = active_rows.len();
        let mut yhat = vec![0.0; n];
        let mut names = Vec::new();
        let mut cols = Vec::new();
        let mut design_indices = Vec::new();
        let mut cons_design_idx = None;
        let mut has_cons = false;
        for (j, col_spec) in model.design.columns.iter().enumerate() {
            let b_j = model.b.get(j).copied().unwrap_or(0.0);
            if b_j.is_finite() && !col_spec.is_omitted {
                for i in 0..n {
                    yhat[i] += raw_cols[j][i] * b_j;
                }
            }
            if col_spec.is_omitted {
                continue;
            }
            let stripe = model
                .stripes
                .get(j)
                .map(|(_, s)| s.clone())
                .unwrap_or_default();
            if stripe == "_cons" {
                has_cons = true;
                cons_design_idx = Some(j);
                continue;
            }
            names.push(stripe);
            cols.push(raw_cols[j].clone());
            design_indices.push(j);
        }
        let resid: Vec<f64> = y_vals.iter().zip(&yhat).map(|(yi, yh)| yi - yh).collect();
        Ok(DfbetaInputs {
            sample_rows: active_rows,
            names,
            cols,
            resid,
            has_cons,
            design_indices,
            cons_design_idx,
        })
    };

    let DfbetaInputs {
        sample_rows,
        names: diag_names,
        cols: diag_cols,
        resid: diag_resid,
        has_cons,
        design_indices: mut active_design_indices,
        cons_design_idx,
    } = if ts_terms.is_empty() {
        build_dfbeta_inputs(session)?
    } else {
        crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
            crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
            build_dfbeta_inputs(session)
        })?
    };

    if !has_cons {
        return Err(SessionError::runtime(
            301,
            "dfbeta not allowed after noconstant",
        ));
    }
    let n = sample_rows.len();
    let mut x_cols = diag_cols;
    x_cols.push(vec![1.0; n]);
    if let Some(cj) = cons_design_idx {
        active_design_indices.push(cj);
    }
    let p = x_cols.len();
    if n <= p + 1 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    // Resolve requested regressors (default: all non-constant regressors in model order).
    // Black-box Stata 19.5: `dfbeta` always generates variables in model order, deduplicating
    // repeated terms (`dfbeta x3 x1` -> `_dfbeta_1` for `x1`, `_dfbeta_2` for `x3`; `dfbeta x1 x1`
    // -> one variable), and accepts factor specs such as `dfbeta i.g`.
    let req_tokens: Vec<String> = main.split_whitespace().map(str::to_string).collect();
    let target_indices: Vec<(usize, String)> = if req_tokens.is_empty() {
        diag_names
            .iter()
            .enumerate()
            .map(|(i, nm)| (i, nm.clone()))
            .collect()
    } else {
        let mut out = Vec::new();
        for tok in req_tokens {
            let resolved = crate::estimation::factor::resolve_term_abbrevs(session.dataset(), &tok);
            if let Some(idx) = diag_names
                .iter()
                .position(|nm| nm == &resolved || nm == &tok)
            {
                out.push((idx, diag_names[idx].clone()));
                continue;
            }
            // Factor-variable expansion (e.g., `i.g`, `ib2.g`).
            let factor_var = resolved.split_once('.').and_then(|(pfx, v)| {
                let pl = pfx.to_ascii_lowercase();
                (pl == "i" || pl.starts_with("ib") || pl.starts_with("b")).then_some(v)
            });
            if let Some(fvar) = factor_var {
                let mut matched = false;
                let suffix = format!(".{fvar}");
                for (idx, nm) in diag_names.iter().enumerate() {
                    if nm.ends_with(&suffix) && !nm.contains('#') {
                        out.push((idx, nm.clone()));
                        matched = true;
                    }
                }
                if matched {
                    continue;
                }
            }
            return Err(SessionError::runtime(
                111,
                format!("variable {tok} not found in model"),
            ));
        }
        out.sort_by_key(|(idx, _)| *idx);
        out.dedup_by_key(|(idx, _)| *idx);
        out
    };

    // Use `(X_orig'X_orig)^{-1} = e(V) / e(rmse)^2`, `e(rss)`, and `e(df_r)` from the active
    // `regress` fit so `dfbeta` matches Stata's `predict resid` / `predict hat` behavior even when
    // dataset values are modified after estimation; fall back to active-row `(X'X)^{-1}` if needed.
    let e_rmse = match session.e_returns().get_scalar("rmse") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v > 0.0 => Some(*v),
        _ => None,
    };
    let e_rss = match session.e_returns().get_scalar("rss") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v >= 0.0 => Some(*v),
        _ => None,
    };
    let e_df_r = match session.e_returns().get_scalar("df_r") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v > 1.0 => Some(*v),
        _ => None,
    };
    let xtx_inv_from_e: Option<Vec<f64>> = (|| {
        let rmse = e_rmse?;
        let v_mat = session.e_returns().get_matrix("V")?;
        if active_design_indices.len() != p {
            return None;
        }
        let s2 = rmse * rmse;
        let mut inv = vec![0.0_f64; p * p];
        for (a, &ia) in active_design_indices.iter().enumerate() {
            for (b, &ib) in active_design_indices.iter().enumerate() {
                let crate::session::MatrixCell::Finite(val) =
                    *v_mat.values.get(ia * v_mat.cols + ib)?
                else {
                    return None;
                };
                if !val.is_finite() {
                    return None;
                }
                inv[a * p + b] = val / s2;
            }
        }
        Some(inv)
    })();
    let xtx_inv = match xtx_inv_from_e {
        Some(inv) => inv,
        None => {
            let mut xtx = vec![0.0_f64; p * p];
            for a in 0..p {
                for b in a..p {
                    let s: f64 = (0..n).map(|i| x_cols[a][i] * x_cols[b][i]).sum();
                    xtx[a * p + b] = s;
                    xtx[b * p + a] = s;
                }
            }
            crate::estimation::ml_common::invert_sym(&xtx, p)
                .ok_or_else(|| SessionError::runtime(498, "dfbeta: singular design matrix"))?
        }
    };
    let rss: f64 = e_rss.unwrap_or_else(|| diag_resid.iter().map(|&e| e * e).sum());
    let df_r_minus_1 = e_df_r.unwrap_or((n - p) as f64) - 1.0;
    let total_obs = session.dataset().n_obs();

    // Find next unused `<prefix>#` index (`_dfbeta_1` by default, or `<stub>1`).
    let prefix = stub.as_deref().unwrap_or("_dfbeta_");
    let mut next_idx = 1usize;
    while session
        .dataset()
        .variable(&format!("{prefix}{next_idx}"))
        .is_some()
    {
        next_idx += 1;
    }

    let skip_zeros = zeros_add_nothing(&x_cols, &xtx_inv);
    let leverages = row_quadratic_forms(&x_cols, &xtx_inv, skip_zeros);
    let few = |x: &Vec<f64>| few_cells(x).filter(|_| skip_zeros);
    let few_x: Vec<_> = x_cols.iter().map(few).collect();
    let mut scores = vec![0.0; n];
    for (k_col, var_label) in target_indices {
        let diag_kk = xtx_inv[k_col * p + k_col];
        let denom_scale = diag_kk.max(0.0).sqrt();
        let mut full_vals = vec![crate::dataset::PackedFloat::MISSING_DOT; total_obs];
        scores.fill(0.0);
        for ((column, few), &weight) in x_cols.iter().zip(&few_x).zip(&xtx_inv[k_col * p..]) {
            if let Some(cells) = few {
                cells.iter().for_each(|&(i, x)| scores[i] += weight * x);
                continue;
            }
            for (score, &x) in scores.iter_mut().zip(column) {
                *score += weight * x;
            }
        }
        for (i, &orig_row) in sample_rows.iter().enumerate() {
            let v_ki = scores[i];
            let one_minus_h = 1.0 - leverages[i];
            if one_minus_h <= 1e-12 || denom_scale <= 0.0 {
                continue;
            }
            let e_i = diag_resid[i];
            let s_i_sq = (rss - e_i * e_i / one_minus_h) / df_r_minus_1;
            if s_i_sq <= 0.0 || !s_i_sq.is_finite() {
                continue;
            }
            let dfb = (e_i / one_minus_h) * v_ki / (s_i_sq.sqrt() * denom_scale);
            if dfb.is_finite() {
                full_vals[orig_row] = crate::dataset::StataNum::Finite(dfb).to_packed_float();
            }
        }
        let new_name = format!("{prefix}{next_idx}");
        next_idx += 1;
        let mut var = crate::dataset::StataVariable::new(
            new_name.clone(),
            crate::dataset::ColumnData::Float(crate::dataset::PackedCol::from(full_vals)),
        );
        var.label = Some(format!("DFBETA, {var_label}"));
        session.dataset_mut().add_variable(var)?;
        session.write_output_line(&format!("    {new_name}: DFBETA, {var_label}"));
    }
    Ok(())
}

/// Validate an `xlabel(...)` / `ylabel(...)` argument on `avplot`/`avplots`/`sts graph`/`stcurve`.
pub(crate) fn validate_axis_label_arg(opt_name: &str, raw: &str) -> Result<(), SessionError> {
    let (main, sub) = crate::commands::split_options(raw.trim());
    let main = main.trim();
    if !main.is_empty()
        && !main.eq_ignore_ascii_case("none")
        && !main.eq_ignore_ascii_case("minmax")
    {
        for tok in crate::commands::split_quoted_tokens(main)? {
            let t = tok.trim();
            if t.is_empty()
                || t.starts_with('"')
                || t.starts_with("`\"")
                || t.eq_ignore_ascii_case("none")
                || t.eq_ignore_ascii_case("minmax")
            {
                continue;
            }
            if let Some(rest) = t.strip_prefix('#') {
                if rest.parse::<usize>().is_ok() {
                    continue;
                }
                return Err(SessionError::runtime(
                    198,
                    format!("{opt_name}({raw}) invalid"),
                ));
            }
            if crate::runtime::control_flow::expand_numlist(t).is_err() {
                return Err(SessionError::runtime(
                    198,
                    format!("{opt_name}({raw}) invalid"),
                ));
            }
        }
    }
    for o in crate::commands::parse_options(sub)? {
        let l = o.name.to_ascii_lowercase();
        let valid = matches!(
            l.as_str(),
            "grid"
                | "nogrid"
                | "angle"
                | "labsize"
                | "labcolor"
                | "labgap"
                | "labstyle"
                | "format"
                | "valuelabel"
                | "novaluelabel"
                | "ticks"
                | "noticks"
                | "tlcolor"
                | "tlwidth"
                | "tlength"
                | "tposition"
                | "glcolor"
                | "glwidth"
                | "glpattern"
                | "alternate"
                | "noalternate"
                | "add"
                | "custom"
                | "axis"
        );
        if !valid {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed in {opt_name}()", o.name),
            ));
        }
    }
    Ok(())
}

/// Validate an `xscale(...)` / `yscale(...)` argument on `avplot`/`avplots`/`sts graph`/`stcurve`.
pub(crate) fn validate_axis_scale_arg(opt_name: &str, raw: &str) -> Result<(), SessionError> {
    for o in crate::commands::parse_options(raw.trim())? {
        let l = o.name.to_ascii_lowercase();
        let valid = matches!(
            l.as_str(),
            "range"
                | "r"
                | "log"
                | "nolog"
                | "reverse"
                | "noreverse"
                | "off"
                | "on"
                | "alt"
                | "extend"
                | "noextend"
                | "fextend"
                | "nofextend"
                | "fill"
                | "nofill"
                | "axis"
                | "titlegap"
                | "outergap"
                | "lcolor"
                | "lwidth"
                | "lstyle"
                | "lpattern"
                | "line"
                | "noline"
        );
        if !valid {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed in {opt_name}()", o.name),
            ));
        }
    }
    Ok(())
}

/// `avplot indepvar [, graph_options]` and `avplots`: added-variable (partial-regression leverage)
/// plot after `regress` (Frisch-Waugh-Lovell partial residuals `e(y | X_-j)` vs `e(x_j | X_-j)`).
pub fn exec_avplot(
    session: &mut StataSession,
    rest: &str,
    all_plots: bool,
) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(rest);
    let diag = extract_ols_diag(session, if all_plots { "avplots" } else { "avplot" })?;
    diag.check(true)?;
    let n = diag.n;
    let y_vec: Vec<f64> = diag
        .yhat
        .iter()
        .zip(&diag.resid)
        .map(|(yh, r)| yh + r)
        .collect();
    let mut name_opt: Option<(String, bool)> = None;
    let mut saving_opt: Option<(String, bool)> = None;
    let mut title_opt: Option<String> = None;
    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let raw_arg = opt.arg.as_deref();
        let arg = raw_arg.unwrap_or("").trim();
        if l == "name" {
            if name_opt.is_some() {
                return Err(SessionError::syntax(
                    "option name() specified more than once",
                ));
            }
            if raw_arg.is_none() {
                return Err(SessionError::runtime(
                    198,
                    "option name() requires an argument",
                ));
            }
            name_opt = Some(crate::commands::graphics::parse_name_spec(arg)?);
        } else if l == "saving" {
            if !all_plots && saving_opt.is_some() {
                return Err(SessionError::syntax(
                    "option saving() specified more than once",
                ));
            }
            if raw_arg.is_none() {
                return Err(SessionError::runtime(
                    198,
                    "option saving() requires an argument",
                ));
            }
            saving_opt = Some(crate::commands::graphics::parse_saving_spec(
                arg, true, true,
            )?);
        } else if l == "nodraw" {
            if raw_arg.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option nodraw does not take an argument",
                ));
            }
        } else if l.len() >= 2 && "title".starts_with(&l) {
            if raw_arg.is_none() {
                return Err(SessionError::runtime(
                    198,
                    "option title() requires an argument",
                ));
            }
            if !arg.is_empty() {
                title_opt = Some(arg.trim_matches('"').to_string());
            }
        } else if l == "xlabel" || l == "ylabel" {
            let a = raw_arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {}() requires an argument", opt.name))
            })?;
            validate_axis_label_arg(&opt.name, a)?;
        } else if l == "xscale" || l == "yscale" {
            let a = raw_arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {}() requires an argument", opt.name))
            })?;
            validate_axis_scale_arg(&opt.name, a)?;
        } else if matches!(
            l.as_str(),
            "subtitle"
                | "note"
                | "caption"
                | "xtitle"
                | "ytitle"
                | "scheme"
                | "graphregion"
                | "plotregion"
                | "rlopts"
                | "msymbol"
                | "mcolor"
                | "msize"
                | "mlabel"
                | "mlabposition"
                | "mlabsize"
                | "mlabcolor"
                | "xsize"
                | "ysize"
                | "scale"
                | "aspectratio"
                | "legend"
        ) {
            if raw_arg.is_none() {
                return Err(SessionError::runtime(
                    198,
                    format!("option {}() requires an argument", opt.name),
                ));
            }
            // Accepted twoway cosmetic options on `avplot`/`avplots`.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let targets: Vec<(usize, String)> = if all_plots {
        if diag.names.is_empty() {
            return Err(SessionError::runtime(
                111,
                "avplots: no regressors in model",
            ));
        }
        diag.names
            .iter()
            .enumerate()
            .map(|(i, nm)| (i, nm.clone()))
            .collect()
    } else {
        let tok = main.trim();
        if tok.is_empty() {
            return Err(SessionError::syntax("avplot requires a variable name"));
        }
        let target_name = crate::estimation::factor::resolve_term_abbrevs(session.dataset(), tok);
        let target_idx = diag
            .names
            .iter()
            .position(|nm| nm == &target_name || nm == tok)
            .ok_or_else(|| {
                SessionError::runtime(398, format!("variable {target_name} not found in model"))
            })?;
        vec![(target_idx, target_name)]
    };

    let mut spec =
        crate::plot::PlotSpec::new(session.next_plot_id(), crate::plot::PlotKind::Twoway);
    spec.title = Some(title_opt.unwrap_or_else(|| {
        if all_plots {
            "Added-variable plots".to_string()
        } else {
            format!("e(y | X) vs e({} | X)", targets[0].1)
        }
    }));
    spec.command = Some(format!(
        "{} {}",
        if all_plots { "avplots" } else { "avplot" },
        rest.trim()
    ));
    if !all_plots {
        spec.x_title = Some(format!("e({} | X)", targets[0].1));
        spec.y_title = Some("e(y | X)".to_string());
    }
    let w = &diag.weights;
    let ones = vec![1.0; n];
    for (target_idx, target_name) in &targets {
        let mut other_cols: Vec<AuxColumn> = diag
            .cols
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != *target_idx)
            .map(|(_, c)| AuxColumn::Stored(c))
            .collect();
        if diag.has_cons {
            other_cols.push(AuxColumn::Stored(&ones));
        }
        let (ey, ex): (Vec<f64>, Vec<f64>) = if other_cols.is_empty() {
            (y_vec.clone(), diag.cols[*target_idx].clone())
        } else {
            let size = other_cols.len();
            let both = [(&y_vec[..], size), (&diag.cols[*target_idx], size)];
            let fits = aux_ols_fits(session, &other_cols, &both, w)?;
            let [(yhat_o, _), (xhat_o, _)] = &fits[..] else {
                unreachable!("two outcomes");
            };
            (
                y_vec.iter().zip(yhat_o).map(|(a, b)| a - b).collect(),
                diag.cols[*target_idx]
                    .iter()
                    .zip(xhat_o)
                    .map(|(a, b)| a - b)
                    .collect(),
            )
        };
        let denom: f64 = ex.iter().zip(w).map(|(&x, &wi)| wi * x * x).sum();
        let slope = if denom > 0.0 {
            ex.iter()
                .zip(&ey)
                .zip(w)
                .map(|((&x, &y), &wi)| wi * x * y)
                .sum::<f64>()
                / denom
        } else {
            0.0
        };
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        for &x in &ex {
            xmin = xmin.min(x);
            xmax = xmax.max(x);
        }
        let panel_opt = if all_plots {
            spec.panels.push(crate::plot::PlotPanel {
                id: target_name.clone(),
                label: target_name.clone(),
                by_values: vec![target_name.clone()],
            });
            Some(target_name.clone())
        } else {
            None
        };
        let pts: Vec<(f64, f64)> = ex.into_iter().zip(ey).collect();
        spec.layers.push(crate::plot::PlotLayer::Scatter {
            label: None,
            points: pts,
            panel: panel_opt.clone(),
            style: crate::plot::LayerStyle::default(),
            palette_slot: None,
        });
        if xmin.is_finite() && xmax.is_finite() {
            spec.layers.push(crate::plot::PlotLayer::Line {
                label: Some(format!("coef = {slope:.4}")),
                points: vec![(xmin, slope * xmin), (xmax, slope * xmax)],
                panel: panel_opt,
                style: crate::plot::LayerStyle::default(),
                palette_slot: None,
            });
        }
    }
    crate::commands::graphics::record_custom_plot(session, spec, name_opt, saving_opt)
}

/// Execute `estat bgodfrey [, lags(numlist) nomiss0 small]`: Breusch–Godfrey LM test for
/// higher-order serial correlation after `regress` on `tsset` data (black-box Stata 19.5).
#[allow(clippy::too_many_lines)]
fn estat_bgodfrey(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(args);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("unexpected argument `{}` on estat bgodfrey", main.trim()),
        ));
    }
    let mut lags: Vec<usize> = vec![1];
    let mut nomiss0 = false;
    let mut small = false;
    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if !l.is_empty() && "lags".starts_with(&l) && opt.arg.is_some() {
            let nums =
                crate::runtime::ado_loader::expand_numlist(opt.arg.as_deref().unwrap_or(""))?;
            lags = nums
                .into_iter()
                .map(|v| {
                    let r = v.round();
                    if v < 1.0 || (v - r).abs() > 1e-9 {
                        Err(SessionError::runtime(
                            198,
                            "lags() must contain positive integers",
                        ))
                    } else {
                        Ok(r as usize)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            if lags.is_empty() {
                return Err(SessionError::runtime(198, "lags() cannot be empty"));
            }
        } else if l == "nomiss0" && opt.arg.is_none() {
            nomiss0 = true;
        } else if l == "small" && opt.arg.is_none() {
            small = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let diag = extract_ols_diag(session, "estat bgodfrey")?;
    if !diag.wtype.is_empty() && diag.wtype != "aweight" && diag.wtype != "fweight" {
        return Err(SessionError::runtime(
            101,
            "estat bgodfrey is not allowed with this weight type",
        ));
    }
    if diag.vce == "cluster" || diag.vce == "robust" {
        return Err(SessionError::runtime(
            321,
            "estat bgodfrey is not valid after robust or clustered regress",
        ));
    }
    diag.check(true)?;
    // Reject multi-panel data (`xtset id t`) with `r(459)`, matching Stata `estat bgodfrey`.
    let (period, obs_times) = sample_keys(session.dataset(), &diag.sample_rows)?;
    let (periods, obs) = Periods::new(obs_times.iter().copied().zip(0..).collect());
    let places: Vec<usize> = obs_times.iter().filter_map(|&t| periods.place(t)).collect();
    // The residuals `1, 2, ...` periods before, with zeros where they are unknown, and the first lag
    // that an observation does not have.
    let mut lagged: Vec<Vec<f64>> = Vec::new();
    let mut first_unknown = vec![usize::MAX; diag.n];

    let mut chi2_vals = Vec::with_capacity(lags.len());
    let mut f_vals = Vec::with_capacity(lags.len());
    let mut df_vals = Vec::with_capacity(lags.len());
    let mut df_r_vals = Vec::with_capacity(lags.len());
    let mut p_vals = Vec::with_capacity(lags.len());

    for &p in &lags {
        let k_x = diag.cols.len() + usize::from(diag.has_cons);
        let mut keep_idx: Vec<usize> = Vec::new();
        if diag.n > k_x + p {
            for lag in lagged.len() + 1..=p {
                let residual = |(&place, first_unknown): (&usize, &mut usize)| {
                    let earlier = periods.earlier(place, lag, period);
                    if earlier.is_none() {
                        *first_unknown = lag.min(*first_unknown);
                    }
                    earlier.map_or(0.0, |place| diag.resid[obs[place]])
                };
                let rows = places.iter().zip(&mut first_unknown);
                lagged.push(rows.map(residual).collect());
            }
            keep_idx = (0..diag.n)
                .filter(|&i| !nomiss0 || first_unknown[i] > p)
                .collect();
        }
        let n_aux = keep_idx.len();
        if n_aux <= k_x + p {
            return Err(SessionError::runtime(
                2001,
                "insufficient observations for estat bgodfrey",
            ));
        }
        let y_aux: Vec<f64> = keep_idx.iter().map(|&i| diag.resid[i]).collect();
        let w_aux = vec![1.0_f64; n_aux];
        let mut x_aux: Vec<Cow<'_, [f64]>> = Vec::with_capacity(k_x + p);
        x_aux.extend(diag.cols.iter().map(|col| values_at(col, &keep_idx)));
        if diag.has_cons {
            x_aux.push(Cow::Borrowed(&w_aux));
        }
        x_aux.extend(lagged[..p].iter().map(|col| values_at(col, &keep_idx)));

        let columns: Vec<AuxColumn> = x_aux.iter().map(|x| AuxColumn::Stored(x)).collect();
        let (yhat_aux, rank_aux) = aux_ols_fit(session, &columns, &y_aux, &w_aux)?;
        let rss: f64 = y_aux
            .iter()
            .zip(&yhat_aux)
            .map(|(y, yh)| (y - yh).powi(2))
            .sum();
        let tss: f64 = if diag.has_cons {
            let ybar = y_aux.iter().sum::<f64>() / n_aux as f64;
            y_aux.iter().map(|&y| (y - ybar).powi(2)).sum()
        } else {
            y_aux.iter().map(|&y| y * y).sum()
        };
        let r2 = if tss > 0.0 {
            (1.0 - rss / tss).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let chi2 = (n_aux as f64) * r2;
        let df_f = p as f64;
        let df_r = (n_aux.saturating_sub(rank_aux)) as f64;
        let (f_stat, p_val) = if small {
            // Black-box Stata 19.5 (`estat bgodfrey, small`): `F = chi2 / p` with `F(p, N - k - p)`.
            let f_val = if df_f > 0.0 { chi2 / df_f } else { 0.0 };
            (f_val, f_tail(df_f, df_r, f_val))
        } else {
            (0.0, chi2_tail(df_f, chi2))
        };
        chi2_vals.push(chi2);
        f_vals.push(f_stat);
        df_vals.push(df_f);
        df_r_vals.push(df_r);
        p_vals.push(p_val);
    }

    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line("Breusch-Godfrey LM test for autocorrelation");
        session.write_output_line(
            "---------------------------------------------------------------------------",
        );
        if small {
            session.write_output_line(
                "    lags(p)  |            F               df                 Prob > F",
            );
        } else {
            session.write_output_line(
                "    lags(p)  |          chi2               df                 Prob > chi2",
            );
        }
        session.write_output_line(
            "-------------+-------------------------------------------------------------",
        );
        for i in 0..lags.len() {
            let stat = if small { f_vals[i] } else { chi2_vals[i] };
            session.write_output_line(&format!(
                "       {:>4}  |     {:>10.3}            {:>4}                 {:>7.4}",
                lags[i], stat, lags[i], p_vals[i]
            ));
        }
        session.write_output_line(
            "---------------------------------------------------------------------------",
        );
        session.write_output_line("                        H0: no serial correlation");
    }

    let mk_row = |vals: &[f64]| -> StataMatrix {
        let cols: Vec<(String, String)> = lags
            .iter()
            .map(|l| ("lags".to_string(), l.to_string()))
            .collect();
        StataMatrix::new(
            1,
            vals.len(),
            vec![(String::new(), "r1".to_string())],
            cols,
            vals.iter().copied().map(MatrixCell::Finite).collect(),
        )
    };
    let begins = |place: &&usize| periods.earlier(**place, 1, period).is_none();
    let n_gaps = places.iter().filter(begins).count().saturating_sub(1);
    let k_x_total = diag.cols.len() + usize::from(diag.has_cons);
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::Float(diag.n as f64));
    r.set_scalar("k", StataScalar::Float(k_x_total as f64));
    r.set_scalar("N_gaps", StataScalar::Float(n_gaps as f64));
    r.set_macro(
        "lags",
        lags.iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    );
    r.set_matrix("df", mk_row(&df_vals));
    r.set_matrix("p", mk_row(&p_vals));
    if small {
        r.set_matrix("F", mk_row(&f_vals));
        r.set_matrix("df_r", mk_row(&df_r_vals));
    } else {
        r.set_matrix("chi2", mk_row(&chi2_vals));
    }
    Ok(())
}

/// [`extract_ols_diag`] for `estat durbinalt`, which Stata also runs on data that are no longer in
/// the order of `tsset`: the time-series terms come from a sorted copy, the data stay as they are.
fn durbinalt_diag(
    session: &mut StataSession,
    keys: [&str; 2],
) -> Result<OlsDiagData, SessionError> {
    let label = "estat durbinalt";
    let terms = model_ts_terms(session);
    let data = session.dataset();
    let keys = keys.map(str::to_string).into_iter();
    let keys: Vec<String> = keys.filter(|key| !key.is_empty()).collect();
    if terms.is_empty() || data.sort_keys().starts_with(&keys) {
        return extract_ols_diag(session, label);
    }
    let columns = keys.iter().filter_map(|key| data.variable_index(key));
    let order = data.sort_order_for_keys(&columns.collect::<Vec<_>>(), 0, data.n_obs());
    let order = order.unwrap_or_else(|| (0..data.n_obs()).collect());
    with_ts_columns(session, true, |session| {
        let original = session.dataset().clone();
        let mut sorted = original.select_rows(&order)?;
        sorted.set_sort_keys(keys);
        session.set_dataset(sorted);
        let sorted = materialize_ts_columns(session, &terms).and_then(|()| {
            let columns = terms.iter().map(|name| numbers(session, name));
            columns.collect::<Result<Vec<_>, _>>()
        });
        session.set_dataset(original);
        for (name, sorted) in terms.iter().zip(sorted?) {
            let mut column = vec![f64::NAN; order.len()];
            order
                .iter()
                .zip(sorted)
                .for_each(|(&row, v)| column[row] = v);
            let column = column.into_iter().map(PackedDouble::from_f64_lossy);
            let column = ColumnData::Double(column.collect());
            let column = StataVariable::new(name.clone(), column);
            session.dataset_mut().add_variable(column)?;
        }
        extract_ols_diag(session, label)
    })
}

/// `estat durbinalt [, lags(numlist) nomiss0 robust small force]`: Durbin's alternative test for
/// serial correlation after `regress` and, with `force`, `newey`.
///
/// The formulas are in \[R\] regress postestimation time series. Black-box Stata 19.5: the
/// residuals are regressed without weights on the regressors and their own lags, where a missing
/// lag counts as zero unless `nomiss0`; `r(df)` counts the lags that the test keeps; `robust`
/// always gives F statistics; `r(k)` is what the model took from its degrees of freedom.
fn estat_durbinalt(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let declared = "[, Lags(numlist integer >0 sort) noMiss0 Robust Small force]";
    let call = read_call(session, declared, args)?;
    let flag = |name: &str| call.contains_key(name);
    let refuse = |rc: i32, text: &str| Err(SessionError::runtime(rc, text));
    if flag("robust") && flag("small") {
        return refuse(198, "options robust and small may not be combined");
    }
    let e = session.e_returns();
    let cmd = e.get_macro("cmd").unwrap_or("").to_string();
    if !matches!(cmd.as_str(), "regress" | "newey") || e.get_macro("prefix") == Some("svy") {
        return refuse(321, "estat durbinalt is only valid after regress");
    }
    if e.get_macro("clustvar").is_some_and(|name| !name.is_empty()) {
        return refuse(
            198,
            "estat durbinalt is not valid after a fit with clusters",
        );
    }
    if !flag("force") && (cmd == "newey" || e.get_macro("vce") == Some("robust")) {
        return refuse(
            198,
            "robust standard errors; specify force to perform the test anyway",
        );
    }
    // Missing after a bootstrap.
    let k = match (e_scalar(session, "N"), e_scalar(session, "df_r")) {
        (Some(n), Some(df_r)) => n - df_r,
        _ => f64::NAN,
    };
    let [time, panel] = tsset_names(session);
    if time.is_empty() {
        return Err(time_not_set());
    }
    let diag = durbinalt_diag(session, [&panel, &time])?;
    diag.check(true)?;
    let mut sample = vec![false; session.dataset().n_obs()];
    diag.sample_rows.iter().for_each(|&row| sample[row] = true);
    let panels = panel_numbers(session, &panel)?;
    if kept_panels(&panels, &sample).1 {
        return Err(not_one_panel());
    }
    // The places in the sample of the model by time, without those that have none. Rows without a
    // panel value form series of their own behind the one panel.
    let times = numbers(session, &time)?;
    let place = |i: usize| (panels[diag.sample_rows[i]], times[diag.sample_rows[i]]);
    let compare = |a: (f64, f64), b: (f64, f64)| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1));
    let mut order: Vec<usize> = (0..diag.n).filter(|&i| !place(i).1.is_nan()).collect();
    order.sort_by(|a, b| compare(place(*a), place(*b)));
    let n = order.len();
    let delta = crate::dataset::ts_ops::ts_delta(session.dataset());
    let before = |i: usize, lag: usize| {
        let sought = (place(i).0, place(i).1 - lag as f64 * delta);
        let behind = order.partition_point(|&at| compare(place(at), sought).is_le());
        let found = order[..behind].last();
        let found = found.filter(|&&at| compare(place(at), sought).is_eq());
        found.map(|&at| diag.resid[at])
    };
    let n_gaps = order
        .iter()
        .skip(1)
        .filter(|&&i| before(i, 1).is_none())
        .count();
    let lags = call.get("lags").map_or("1", String::as_str);
    let lags: Vec<usize> = lags
        .split_whitespace()
        .filter_map(|lag| lag.parse().ok())
        .collect();
    if lags.iter().any(|&lag| lag + 3 > n) {
        return refuse(198, "lags() too large");
    }

    let factors = session.active_estimation().is_some_and(|model| {
        let mut parts = model.design.columns.iter().map(|column| &column.components);
        parts.any(|parts| {
            let level = |part| matches!(part, &FittedComponent::FactorLevel { .. });
            parts.len() > 1 || parts.iter().any(level)
        })
    });
    let mut table: Vec<[f64; 5]> = Vec::with_capacity(lags.len());
    for &most in &lags {
        let mut u = Vec::with_capacity(n);
        // The earlier residuals come first, which decides what is omitted of collinear columns.
        let mut x: Vec<Vec<f64>> = vec![Vec::with_capacity(n); most + diag.cols.len()];
        for &i in &order {
            let earlier: Vec<_> = (1..=most).map(|lag| before(i, lag)).collect();
            if flag("miss0") && earlier.contains(&None) {
                continue;
            }
            u.push(diag.resid[i]);
            let row = earlier.into_iter().map(|lag| lag.unwrap_or(0.0));
            let row = row.chain(diag.cols.iter().map(|column| column[i]));
            x.iter_mut().zip(row).for_each(|(column, v)| column.push(v));
        }
        match u.len() {
            0 => return refuse(2000, "no observations"),
            1 => return refuse(2001, "insufficient observations"),
            _ => {}
        }
        let squares = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>();
        // `regress` omits in the order of the list if there are factor terms, and in any case a
        // column that is next to nothing, such as the residuals of a perfect fit.
        let mut kept = if factors {
            let known = |&j: &usize| ur_kept(vec![x[j].clone()], diag.has_cons)[0];
            let slots: Vec<usize> = (0..x.len()).filter(known).collect();
            let columns: Vec<&[f64]> = slots.iter().map(|&j| x[j].as_slice()).collect();
            let (cons, never) = (diag.has_cons, crate::session::CancelToken::new());
            let screen = screen_collinear_sequential(
                &columns,
                u.len(),
                None,
                None,
                cons,
                true,
                COLLINEAR_TOL,
                1,
                &never,
            )?;
            let mut kept = vec![false; x.len()];
            for slot in screen.kept_slots {
                kept[slots[slot]] = true;
            }
            kept
        } else {
            ur_kept(x.clone(), diag.has_cons)
        };
        if diag.has_cons {
            x.push(vec![1.0; u.len()]);
            kept.push(true);
            // Deviations from the mean leave the tested coefficients as they are; residuals that do
            // not vary become exact zeros.
            let first = u[0];
            let mean = first + u.iter().map(|v| v - first).sum::<f64>() / u.len() as f64;
            u.iter_mut().for_each(|v| *v -= mean);
        }
        let fit = prais_ols(&x, &u, Some(&kept));
        let df_r = (u.len() - kept.iter().filter(|kept| **kept).count()) as f64;
        let rss = squares(&fit.residuals);
        let s2 = rss / df_r;
        // `regress` takes a fit as good as this one for perfect, which leaves only `robust` a test.
        let perfect = rss <= UR_PERFECT * squares(&u);
        // Without `robust`, Stata inverts the block of `(X'X)^-1`, not that of the variance.
        let (variance, scale) = match flag("robust") {
            true => (prais_variance(&PraisVce::Robust, &x, &fit, s2, None), 1.0),
            false => (fit.inverse.clone(), s2),
        };
        let tested: Vec<usize> = (0..most).collect();
        let (wald, df) = wald_invsym(&fit.b, &variance, x.len(), &tested);
        let (wald, df) = (wald / scale, df as f64);
        let known = df_r > 0.0 && wald.is_finite() && (flag("robust") || !perfect);
        let f = if known { wald / df } else { f64::NAN };
        let stat = match flag("robust") || flag("small") {
            true => [f, f_tail(df, df_r, f)],
            false => [f * df, chi2_tail(df, f * df)],
        };
        table.push([most as f64, stat[0], df, df_r, stat[1]]);
    }

    let small = flag("robust") || flag("small");
    let name = if small { "F" } else { "chi2" };
    let shown = |v: f64, digits: usize| match v.is_nan() {
        true => ".".to_string(),
        false => format!("{v:.digits$}"),
    };
    let lines = table.iter().map(|&[lag, stat, df, df_r, p]| {
        let (stat, p) = (shown(stat, 3), shown(p, 4));
        let df = if small {
            format!("({df}, {df_r})")
        } else {
            df.to_string()
        };
        format!("{lag:>12} {stat:>16} {df:>16} {p:>16}")
    });
    let title = "\nDurbin's alternative test for autocorrelation\n";
    let heads = format!(
        "{:>12} {name:>16} {:>16} {:>16}",
        "lags(p)",
        "df",
        format!("Prob > {name}")
    );
    let lines: Vec<String> = [title.to_string(), heads, "-".repeat(63)]
        .into_iter()
        .chain(lines)
        .collect();
    session.write_output_line(&lines.join("\n"));
    session.write_output_line("H0: no serial correlation");

    let row = |at: usize| {
        let stripe = lags.iter().map(|lag| ("lags".to_string(), lag.to_string()));
        let cells = table.iter().map(|row| cell(row[at])).collect();
        let title = vec![(String::new(), "r1".to_string())];
        StataMatrix::new(1, lags.len(), title, stripe.collect(), cells)
    };
    let listed: Vec<String> = lags.iter().map(usize::to_string).collect();
    let r = session.r_returns_mut();
    r.clear();
    for (name, value) in [("N", n as f64), ("k", k), ("N_gaps", n_gaps as f64)] {
        r.set_scalar(name, StataScalar::from_f64(value));
    }
    r.set_macro("lags", listed.join(" "));
    r.set_matrix(name, row(1));
    r.set_matrix("df", row(2));
    r.set_matrix("p", row(4));
    if small {
        r.set_matrix("df_r", row(3));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat bootstrap
// ---------------------------------------------------------------------------------------------

fn estat_bootstrap(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_args(args);
    if !main_raw.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("estat bootstrap: unexpected `{main_raw}`"),
        ));
    }
    let mut show_all = false;
    let mut show_n = false;
    let mut show_p = false;
    let mut show_bc = false;
    let mut show_bca = false;
    let mut noheader = false;
    let mut eform = false;
    for opt in split_option_tokens(opts_raw) {
        let l = opt.name.to_ascii_lowercase();
        if l == "all" {
            show_all = true;
        } else if abbrev(&l, "normal", 1) {
            show_n = true;
        } else if abbrev(&l, "percentile", 1) {
            show_p = true;
        } else if l == "bc" {
            show_bc = true;
        } else if l == "bca" {
            show_bca = true;
        } else if abbrev(&l, "noheader", 5) {
            noheader = true;
        } else if abbrev(&l, "eform", 2) {
            eform = true;
        } else if matches!(
            l.as_str(),
            "title"
                | "caption"
                | "nolegend"
                | "verbose"
                | "notable"
                | "vsquish"
                | "cformat"
                | "pformat"
                | "sformat"
                | "nolstretch"
        ) || abbrev(&l, "level", 1)
        {
            // Accepted display options.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let e = session.e_returns().clone();
    let is_bs = e.get_macro("prefix").is_some_and(|p| p == "bootstrap")
        || e.get_macro("vce").is_some_and(|v| v == "bootstrap")
        || e.get_matrix("ci_normal").is_some()
        || e.get_matrix("ci_percentile").is_some()
        || e.get_matrix("ci_bc").is_some();
    if !is_bs {
        return Err(SessionError::runtime(
            301,
            "estat bootstrap is only valid after bootstrap estimation",
        ));
    }
    if !(show_all || show_n || show_p || show_bc || show_bca) {
        show_bc = true;
    }
    if show_all {
        show_n = true;
        show_p = true;
        show_bc = true;
        if e.get_matrix("ci_bca").is_some() {
            show_bca = true;
        }
    }
    if show_bca && e.get_matrix("ci_bca").is_none() {
        return Err(SessionError::runtime(
            321,
            "bias-corrected and accelerated confidence intervals not found",
        ));
    }

    if session.output_enabled() {
        let b_mat = e.get_matrix("b");
        let bias_mat = e.get_matrix("bias");
        let se_mat = e.get_matrix("se");
        let ci_n = e.get_matrix("ci_normal");
        let ci_p = e.get_matrix("ci_percentile");
        let ci_bc = e.get_matrix("ci_bc");
        let ci_bca = e.get_matrix("ci_bca");
        let level = e_scalar(session, "level")
            .unwrap_or_else(|| crate::runtime::ado_spine::confidence_level(session));
        let n_obs = e_scalar(session, "N").unwrap_or(f64::NAN);
        let n_reps = e_scalar(session, "N_reps").unwrap_or(f64::NAN);
        let title = e.get_macro("title").unwrap_or("Bootstrap results");
        let depvar = e.get_macro("depvar").unwrap_or("");

        if !noheader {
            session.write_output_line("");
            session.write_output_line(&format!("{title:<48}Number of obs     = {:>9.0}", n_obs));
            if n_reps.is_finite() {
                session
                    .write_output_line(&format!("{:<48}Replications      = {:>9.0}", "", n_reps));
            }
            session.write_output_line("");
        }
        session.write_output_line(
            "------------------------------------------------------------------------------",
        );
        session.write_output_line(&format!("{:>12} |    Observed               Bootstrap", ""));
        session.write_output_line(&format!(
            "{:>12} | coefficient       Bias    std. err.  [{:>2.0}% conf. interval]",
            depvar, level
        ));
        session.write_output_line(
            "-------------+----------------------------------------------------------------",
        );
        let mat_val = |m: Option<&StataMatrix>, r: usize, c: usize| -> f64 {
            m.and_then(|mm| mm.values.get(r * mm.cols + c))
                .and_then(|cell| match cell {
                    MatrixCell::Finite(v) => Some(*v),
                    MatrixCell::Missing(_) => None,
                })
                .unwrap_or(f64::NAN)
        };
        let tx = |v: f64| if eform { v.exp() } else { v };
        if let Some(bm) = b_mat {
            for j in 0..bm.cols {
                let name = &bm.col_stripes[j].1;
                let bv = tx(mat_val(Some(bm), 0, j));
                let biasv = mat_val(bias_mat, 0, j);
                let sev = mat_val(se_mat, 0, j);
                let mut rows_ci: Vec<(&str, f64, f64)> = Vec::new();
                if show_n && ci_n.is_some() {
                    rows_ci.push(("(N)", tx(mat_val(ci_n, 0, j)), tx(mat_val(ci_n, 1, j))));
                }
                if show_p && ci_p.is_some() {
                    rows_ci.push(("(P)", tx(mat_val(ci_p, 0, j)), tx(mat_val(ci_p, 1, j))));
                }
                if show_bc && ci_bc.is_some() {
                    rows_ci.push(("(BC)", tx(mat_val(ci_bc, 0, j)), tx(mat_val(ci_bc, 1, j))));
                }
                if show_bca && ci_bca.is_some() {
                    rows_ci.push((
                        "(BCa)",
                        tx(mat_val(ci_bca, 0, j)),
                        tx(mat_val(ci_bca, 1, j)),
                    ));
                }
                if rows_ci.is_empty() {
                    session.write_output_line(&format!(
                        "{:>12} | {:>11.7} {:>10.7} {:>11.8}",
                        name, bv, biasv, sev
                    ));
                } else {
                    for (idx, (tag, lo, hi)) in rows_ci.iter().enumerate() {
                        if idx == 0 {
                            session.write_output_line(&format!(
                                "{:>12} | {:>11.7} {:>10.7} {:>11.8}  {:>10.7} {:>10.7}  {:>5}",
                                name, bv, biasv, sev, lo, hi, tag
                            ));
                        } else {
                            session.write_output_line(&format!(
                                "{:>12} | {:>34}  {:>10.7} {:>10.7}  {:>5}",
                                "", "", lo, hi, tag
                            ));
                        }
                    }
                }
            }
        }
        session.write_output_line(
            "------------------------------------------------------------------------------",
        );
    }

    // Black-box Stata 19.5: `estat bootstrap` clears `r()` and sets `r(is_svysum) = 0`, preserving `e()`.
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("is_svysum", StataScalar::Float(0.0));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Binary-model prediction helper for estat classification & estat gof
// ---------------------------------------------------------------------------------------------

struct BinaryPredSample {
    depvar: String,
    rows: Vec<usize>,
    y: Vec<f64>,
    p: Vec<f64>,
    w: Vec<f64>,
    x_keys: Vec<Vec<u64>>,
    rank: usize,
    is_iweight: bool,
}

fn eval_binary_model_predictions(
    session: &mut StataSession,
    cmd_label: &str,
    main_raw: &str,
    use_all: bool,
    allow_iweight: bool,
) -> Result<BinaryPredSample, SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    let e_prefix = session
        .e_returns()
        .get_macro("prefix")
        .unwrap_or("")
        .to_ascii_lowercase();
    if e_prefix == "svy" {
        if cmd_label == "estat classification" {
            return Err(SessionError::runtime(
                321,
                "estat classification is not valid after svy",
            ));
        }
        return Err(SessionError::not_implemented(format!(
            "{cmd_label} after svy"
        )));
    }
    if !matches!(e_cmd.as_str(), "logit" | "logistic" | "probit" | "dprobit") {
        return Err(SessionError::runtime(
            321,
            format!("{cmd_label} is only valid after logit, logistic, or probit"),
        ));
    }
    session.materialize_deferred_esample();
    let model = session
        .active_estimation()
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let (body_no_wt, wt_spec) = crate::estimation::sample::extract_weight_clause_with_default(
        main_raw,
        crate::estimation::WeightKind::Frequency,
    )?;
    let (rem_vars, if_expr, in_range) = crate::commands::extract_if_in(body_no_wt.trim())?;
    if !rem_vars.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("{cmd_label}: unexpected `{rem_vars}`"),
        ));
    }
    if use_all && (if_expr.is_some() || in_range.is_some()) {
        return Err(SessionError::syntax(
            "all may not be combined with if or in",
        ));
    }
    let if_in_mask =
        crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let is_probit = matches!(
        model.prediction_link,
        crate::estimation::result::PredictionLink::Probit
    );
    let norm = statrs::distribution::Normal::new(0.0, 1.0).expect("standard normal");
    let link_fn = |eta: f64| -> f64 {
        if is_probit {
            statrs::distribution::ContinuousCDF::cdf(&norm, eta)
        } else if eta >= 0.0 {
            1.0 / (1.0 + (-eta).exp())
        } else {
            let e = eta.exp();
            e / (1.0 + e)
        }
    };

    // Weight AST: explicit command weight overrides model weight. Reject pweights (and iweights
    // on `estat classification`) with r(101), matching Stata.
    let mut is_iweight = false;
    let weight_ast = if let Some(ref ws) = wt_spec {
        match ws.kind {
            crate::estimation::WeightKind::Frequency => {
                Some(crate::runtime::expr::parse_expr(&ws.expr)?)
            }
            crate::estimation::WeightKind::Importance if allow_iweight => {
                is_iweight = true;
                Some(crate::runtime::expr::parse_expr(&ws.expr)?)
            }
            _ => {
                return Err(SessionError::runtime(
                    101,
                    format!("{} not allowed with {cmd_label}", ws.kind.stata_name()),
                ));
            }
        }
    } else {
        let model_wtype = session
            .e_returns()
            .get_macro("wtype")
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match model_wtype.as_str() {
            "" => None,
            "fweight" => {
                let wexp = session
                    .e_returns()
                    .get_macro("wexp")
                    .unwrap_or("")
                    .trim()
                    .strip_prefix('=')
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if wexp.is_empty() {
                    None
                } else {
                    Some(crate::runtime::expr::parse_expr(&wexp)?)
                }
            }
            "iweight" if allow_iweight => {
                is_iweight = true;
                let wexp = session
                    .e_returns()
                    .get_macro("wexp")
                    .unwrap_or("")
                    .trim()
                    .strip_prefix('=')
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if wexp.is_empty() {
                    None
                } else {
                    Some(crate::runtime::expr::parse_expr(&wexp)?)
                }
            }
            other => {
                return Err(SessionError::runtime(
                    101,
                    format!("{other} not allowed with {cmd_label}"),
                ));
            }
        }
    };

    // Offset / exposure.
    let offset_spec: Option<(String, bool)> = session
        .e_returns()
        .get_macro("offset")
        .or_else(|| session.e_returns().get_macro("offset1"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| {
            if let Some(inner) = raw.strip_prefix("ln(").and_then(|s| s.strip_suffix(')')) {
                (inner.trim().to_string(), true)
            } else {
                (raw.to_string(), false)
            }
        });

    let depvar = model.depvar.clone();
    let design = &model.design;
    let p_len = design.columns.len();
    if p_len != model.b.len() {
        return Err(SessionError::runtime(
            459,
            "estimation design does not match e(b)",
        ));
    }
    let n_obs = session.dataset().n_obs();
    let live_esample = if use_all || if_expr.is_some() || in_range.is_some() {
        vec![true; n_obs]
    } else {
        sample_mask(session, 2000)?
    };
    let mut rows = Vec::new();
    let mut y_vals = Vec::new();
    let mut p_vals = Vec::new();
    let mut w_vals = Vec::new();
    let mut x_keys = Vec::new();
    let mut design_rows = design.rows(session.dataset());
    for (r, &in_esample) in live_esample.iter().enumerate().take(n_obs) {
        if !if_in_mask.get(r).copied().unwrap_or(false) {
            continue;
        }
        if !in_esample {
            continue;
        }
        let Some(yv) = numeric_at(session, &depvar, r) else {
            continue;
        };
        let w = match &weight_ast {
            Some(ast) => match crate::runtime::expr::eval_expr(ast, session, Some(r))? {
                crate::dataset::StataValue::Numeric(crate::dataset::StataNum::Finite(v))
                    if v > 0.0 =>
                {
                    v
                }
                _ => continue,
            },
            None => 1.0,
        };
        let off = match &offset_spec {
            Some((ov, is_log)) => match numeric_at(session, ov, r) {
                Some(v) if !*is_log || v > 0.0 => {
                    if *is_log {
                        v.ln()
                    } else {
                        v
                    }
                }
                _ => continue,
            },
            None => 0.0,
        };
        // Black-box Stata 19.5: rows that `predict` leaves missing do not count, such as those a perfect
        // predictor took out of the estimation.
        let Some(values) = design_rows.get(r)? else {
            continue;
        };
        let mut eta = off;
        // Black-box Stata 19.5: the offset does not make other covariate patterns.
        let mut row_key = Vec::with_capacity(p_len);
        for (value, b) in values.iter().zip(&model.b) {
            eta += value * b;
            row_key.push(stata_f64_sort_key(*value));
        }
        rows.push(r);
        y_vals.push(if yv != 0.0 { 1.0 } else { 0.0 });
        p_vals.push(link_fn(eta));
        w_vals.push(w);
        x_keys.push(row_key);
    }
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    // Not `e(rank)`, which few clusters or `constraints()` make smaller
    let rank = design.columns.iter().filter(|c| !c.is_omitted).count();
    Ok(BinaryPredSample {
        depvar,
        rows,
        y: y_vals,
        p: p_vals,
        w: w_vals,
        x_keys,
        rank,
        is_iweight,
    })
}

// ---------------------------------------------------------------------------------------------
// estat classification
// ---------------------------------------------------------------------------------------------

fn estat_classification(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_args(args);
    let mut cutoff = 0.5_f64;
    let mut use_all = false;
    for opt in split_option_tokens(opts_raw) {
        let l = opt.name.to_ascii_lowercase();
        if abbrev(&l, "cutoff", 3) {
            let raw = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "cutoff() requires a number"))?;
            let val: f64 = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("cutoff({raw}) invalid")))?;
            if !(val.is_finite() && (0.0..=1.0).contains(&val)) {
                return Err(SessionError::runtime(
                    198,
                    "cutoff() must be between 0 and 1",
                ));
            }
            cutoff = val;
        } else if l == "all" {
            use_all = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let sample =
        eval_binary_model_predictions(session, "estat classification", main_raw, use_all, false)?;
    let mut tp = 0.0_f64;
    let mut fp = 0.0_f64;
    let mut fn_ = 0.0_f64;
    let mut tn = 0.0_f64;
    for i in 0..sample.rows.len() {
        let w = sample.w[i];
        let pred_pos = sample.p[i] >= cutoff;
        let true_d = sample.y[i] != 0.0;
        match (pred_pos, true_d) {
            (true, true) => tp += w,
            (true, false) => fp += w,
            (false, true) => fn_ += w,
            (false, false) => tn += w,
        }
    }
    let n_pos = tp + fp;
    let n_neg = fn_ + tn;
    let n_d = tp + fn_;
    let n_nd = fp + tn;
    let n_tot = n_d + n_nd;
    let pct = |num: f64, den: f64| -> f64 {
        if den > 0.0 {
            100.0 * num / den
        } else {
            f64::NAN
        }
    };
    let p_p1 = pct(tp, n_d);
    let p_n0 = pct(tn, n_nd);
    let p_1p = pct(tp, n_pos);
    let p_0n = pct(tn, n_neg);
    let p_p0 = pct(fp, n_nd);
    let p_n1 = pct(fn_, n_d);
    let p_0p = pct(fp, n_pos);
    let p_1n = pct(fn_, n_neg);
    let p_corr = pct(tp + tn, n_tot);

    let ctable = plain_matrix(
        &names(&["+", "-", "Total"]),
        &names(&["D", "~D", "Total"]),
        &[tp, fp, n_pos, fn_, tn, n_neg, n_d, n_nd, n_tot],
    );

    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line(&format!("Classification table for {}", sample.depvar));
        session.write_output_line(&format!("Classified + if predicted Pr(D) >= {cutoff}"));
        session.write_output_line(&format!(
            "Sensitivity   Pr( +| D) = {p_p1:>6.2}%   Specificity   Pr( -|~D) = {p_n0:>6.2}%"
        ));
        session.write_output_line(&format!("Correctly classified    = {p_corr:>6.2}%"));
    }

    let r = session.r_returns_mut();
    r.clear();
    for (k, v) in [
        ("P_corr", p_corr),
        ("P_p1", p_p1),
        ("P_n0", p_n0),
        ("P_p0", p_p0),
        ("P_n1", p_n1),
        ("P_1p", p_1p),
        ("P_0n", p_0n),
        ("P_0p", p_0p),
        ("P_1n", p_1n),
    ] {
        r.set_scalar(k, StataScalar::from_f64(v));
    }
    r.set_matrix("ctable", ctable);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat gof
// ---------------------------------------------------------------------------------------------

fn estat_gof(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_args(args);
    let e_prefix = session
        .e_returns()
        .get_macro("prefix")
        .unwrap_or("")
        .to_ascii_lowercase();
    if e_prefix == "svy" {
        return Err(SessionError::not_implemented("estat gof after svy"));
    }
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    if e_cmd == "sem" {
        return estat_gof_sem(session, main_raw, opts_raw);
    }

    let mut group_opt: Option<usize> = None;
    let mut use_all = false;
    let mut outsample = false;
    let mut show_table = false;
    let mut pearson_opt = false;
    for opt in split_option_tokens(opts_raw) {
        let l = opt.name.to_ascii_lowercase();
        if abbrev(&l, "group", 1) {
            let raw = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "group() requires an integer"))?;
            let g: usize = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("group({raw}) invalid")))?;
            if g < 2 {
                return Err(SessionError::runtime(198, "group() must be at least 2"));
            }
            group_opt = Some(g);
        } else if l == "all" {
            use_all = true;
        } else if abbrev(&l, "outsample", 3) {
            outsample = true;
        } else if abbrev(&l, "table", 3) {
            show_table = true;
        } else if abbrev(&l, "pearson", 1) {
            pearson_opt = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    if e_cmd == "poisson" {
        if !main_raw.is_empty() {
            return Err(SessionError::runtime(
                101,
                "if/in and weights are not allowed with estat gof after poisson",
            ));
        }
        if group_opt.is_some() || outsample || show_table || use_all {
            return Err(SessionError::runtime(
                198,
                "option not allowed with estat gof after poisson",
            ));
        }
        return with_ts_columns(session, true, |session| {
            estat_gof_poisson(session, pearson_opt)
        });
    }

    let sample = eval_binary_model_predictions(session, "estat gof", main_raw, use_all, true)?;
    let w_total: f64 = sample.w.iter().sum();
    let n_reported: f64 = if sample.is_iweight {
        sample.rows.len() as f64
    } else {
        w_total
    };

    let (m_groups, df, chi2) = if let Some(g_req) = group_opt {
        // Hosmer-Lemeshow quantile grouping: identical to Stata `xtile q = p [w], nq(g_req)`,
        // computing weighted empirical CDF cutpoints at `100*k/g_req` and assigning `p > cut`.
        let mut sorted: Vec<(f64, f64)> = sample
            .p
            .iter()
            .copied()
            .zip(sample.w.iter().copied())
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let cuts: Vec<f64> = (1..g_req)
            .map(|k| {
                let target = w_total * (k as f64) / (g_req as f64);
                let mut cum = 0.0_f64;
                for (idx, &(x, w)) in sorted.iter().enumerate() {
                    cum += w;
                    if cum > target {
                        return x;
                    }
                    if cum == target {
                        let next = sorted.get(idx + 1).map_or(x, |q| q.0);
                        return 0.5 * (x + next);
                    }
                }
                sorted[sorted.len() - 1].0
            })
            .collect();
        let mut grp_n = vec![0.0_f64; g_req];
        let mut grp_o1 = vec![0.0_f64; g_req];
        let mut grp_e1 = vec![0.0_f64; g_req];
        for i in 0..sample.rows.len() {
            let p_val = sample.p[i];
            let gid = cuts.iter().filter(|&&c| p_val > c).count().min(g_req - 1);
            let w = sample.w[i];
            grp_n[gid] += w;
            grp_o1[gid] += w * sample.y[i];
            grp_e1[gid] += w * p_val;
        }
        let mut m_eff = 0usize;
        let mut hl = 0.0_f64;
        for gid in 0..g_req {
            if grp_n[gid] <= 0.0 {
                continue;
            }
            m_eff += 1;
            let o1 = grp_o1[gid];
            let e1 = grp_e1[gid];
            let o0 = grp_n[gid] - o1;
            let e0 = grp_n[gid] - e1;
            if e1 > 0.0 {
                hl += (o1 - e1) * (o1 - e1) / e1;
            }
            if e0 > 0.0 {
                hl += (o0 - e0) * (o0 - e0) / e0;
            }
        }
        let df_val = if outsample {
            m_eff as f64
        } else {
            (m_eff as isize - 2).max(0) as f64
        };
        let _ = show_table;
        (m_eff, df_val, hl)
    } else {
        // Pearson covariate-pattern chi-squared test: the weights of a pattern, its successes, and
        // the successes expected, which `offset()` makes different from row to row.
        let mut patterns: std::collections::HashMap<&[u64], (f64, f64, f64)> =
            std::collections::HashMap::new();
        for i in 0..sample.rows.len() {
            let entry = patterns.entry(&sample.x_keys[i]).or_default();
            entry.0 += sample.w[i];
            entry.1 += sample.w[i] * sample.y[i];
            entry.2 += sample.w[i] * sample.p[i];
        }
        let m_pat = patterns.len();
        if m_pat < sample.rank && !outsample {
            return Err(SessionError::runtime(322, "too few covariate patterns"));
        }
        let mut pearson = 0.0_f64;
        for (mj, yj, expected) in in_key_order(patterns) {
            let denom = expected * (1.0 - expected / mj);
            if denom > 0.0 && denom.is_finite() {
                let diff = yj - expected;
                pearson += (diff * diff) / denom;
            }
        }
        let df_val = if outsample {
            m_pat as f64
        } else {
            (m_pat - sample.rank) as f64
        };
        (m_pat, df_val, pearson)
    };
    let p_val = if df > 0.0 && chi2.is_finite() {
        chi2_tail(df, chi2)
    } else {
        f64::NAN
    };

    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line(&format!("Goodness-of-fit test after {e_cmd} model"));
        session.write_output_line(&format!("Variable: {}", sample.depvar));
        session.write_output_line(&format!(
            "      Number of observations = {:>8.0}",
            n_reported
        ));
        if group_opt.is_some() {
            session.write_output_line(&format!("            Number of groups = {:>8}", m_groups));
            session.write_output_line(&format!(
                "     Hosmer-Lemeshow chi2({df:.0}) = {:>8.2}",
                chi2
            ));
        } else {
            session.write_output_line(&format!("Number of covariate patterns = {:>8}", m_groups));
            session.write_output_line(&format!(
                "             Pearson chi2({df:.0}) = {:>8.2}",
                chi2
            ));
        }
        session.write_output_line(&format!(
            "                 Prob > chi2 = {}",
            show(p_val, "%8.4f")
        ));
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(n_reported));
    r.set_scalar("m", StataScalar::from_f64(m_groups as f64));
    r.set_scalar("df", StataScalar::from_f64(df));
    r.set_scalar("chi2", StataScalar::from_f64(chi2));
    r.set_scalar("p", StataScalar::from_f64(p_val));
    Ok(())
}

/// StataNow/SE 19.5 `nchi2()` / `npnchi2()` noncentrality parameter domain cap (`ncp <= 1e4`).
const STATA_NCHI2_MAX_NCP: f64 = 10_000.0;

/// Noncentral chi-square CDF `P(X <= x)` for `X ~ ncchi2(df, ncp)` computed via mode-centered
/// Poisson-weighted central chi-square series, enforcing Stata's `ncp <= 10_000` domain cap.
fn ncchi2_cdf(x: f64, df: f64, ncp: f64) -> f64 {
    if !x.is_finite() || !df.is_finite() || df <= 0.0 || !(0.0..=STATA_NCHI2_MAX_NCP).contains(&ncp)
    {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    let y = 0.5 * x;
    if ncp == 0.0 {
        return statrs::function::gamma::gamma_lr(0.5 * df, y).clamp(0.0, 1.0);
    }
    let lam = 0.5 * ncp;
    let k0 = lam.floor() as u64;
    let k0_f = k0 as f64;
    let log_p0 = -lam + k0_f * lam.ln() - statrs::function::gamma::ln_gamma(k0_f + 1.0);
    let p0 = log_p0.exp();
    let a0 = 0.5 * df + k0_f;
    let g0 = statrs::function::gamma::gamma_lr(a0, y).clamp(0.0, 1.0);
    let log_y = y.ln();
    let mut total = p0 * g0;

    // Upward sweep from Poisson mode k0.
    let (mut pk, mut gk, mut ak) = (p0, g0, a0);
    for step in 0..50_000u64 {
        let k = k0 + step;
        let dt = (-y + ak * log_y - statrs::function::gamma::ln_gamma(ak + 1.0)).exp();
        gk = (gk - dt).max(0.0);
        pk *= lam / ((k + 1) as f64);
        ak += 1.0;
        let term = pk * gk;
        total += term;
        if pk < 1e-17 && term <= 1e-16 * total.max(1e-300) {
            break;
        }
    }

    // Downward sweep from Poisson mode k0.
    let (mut pk, mut gk, mut ak) = (p0, g0, a0);
    for step in 0..k0.min(50_000) {
        let k = k0 - step;
        ak -= 1.0;
        let dt = (-y + ak * log_y - statrs::function::gamma::ln_gamma(ak + 1.0)).exp();
        gk = (gk + dt).min(1.0);
        pk *= (k as f64) / lam;
        let term = pk * gk;
        total += term;
        if pk < 1e-17 && term <= 1e-16 * total.max(1e-300) {
            break;
        }
    }
    total.clamp(0.0, 1.0)
}

/// Solve `ncchi2_cdf(x, df, ncp) = target_cdf` for `ncp` in `[0, STATA_NCHI2_MAX_NCP]`.
/// For the 90% RMSEA CI lower bound (`target_cdf = 0.95`), returns `Some(0.0)` when
/// `F(x; df, 0) <= 0.95` OR when the root exceeds Stata's `10_000` `npnchi2()` cap (where Stata's
/// `max(., 0)` evaluates to `0`). For the upper bound (`target_cdf = 0.05`), returns `None`
/// (missing `.`) when `F(x; df, 0) < 0.05` or when the root exceeds `10_000`.
fn solve_rmsea_ncp(x: f64, df: f64, target_cdf: f64) -> Option<f64> {
    let f0 = ncchi2_cdf(x, df, 0.0);
    if !f0.is_finite() {
        return None;
    }
    if target_cdf > 0.5 {
        if f0 <= target_cdf {
            return Some(0.0);
        }
    } else {
        if f0 < target_cdf {
            return None;
        }
        if f0 == target_cdf {
            return Some(0.0);
        }
    }
    let f_cap = ncchi2_cdf(x, df, STATA_NCHI2_MAX_NCP);
    if !f_cap.is_finite() || f_cap > target_cdf {
        return if target_cdf > 0.5 { Some(0.0) } else { None };
    }
    let mut lo = 0.0_f64;
    let mut hi =
        (x - df + 10.0 * (2.0 * df + 4.0 * x).max(1.0).sqrt()).clamp(1.0, STATA_NCHI2_MAX_NCP);
    while hi < STATA_NCHI2_MAX_NCP && ncchi2_cdf(x, df, hi) > target_cdf {
        hi = (hi * 2.0).min(STATA_NCHI2_MAX_NCP);
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if ncchi2_cdf(x, df, mid) > target_cdf {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-13 * hi.max(1.0) {
            break;
        }
    }
    Some(0.5 * (lo + hi))
}

/// Invert square matrix `a` (`n x n`) via partial-pivoting LU and return `(inv, log|det(a)|)`.
fn sem_lu_inv_logabsdet(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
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
        if piv_abs < 1e-14 || !piv_abs.is_finite() {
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

/// Compute `log|det(sub)|` for symmetric positive-definite / general `m x m` matrix via scaled LU
/// (overflow/underflow-safe across extreme variable scales).
fn sem_scaled_logabsdet(a: &[f64], m: usize) -> Option<f64> {
    if m == 0 {
        return Some(0.0);
    }
    let mut scale = vec![1.0; m];
    let mut log_scale = 0.0;
    for i in 0..m {
        let d = a[i * m + i].abs();
        if d > 0.0 && d.is_finite() {
            let s = d.sqrt();
            scale[i] = s;
            log_scale += 2.0 * s.ln();
        }
    }
    let mut norm = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            norm[i * m + j] = a[i * m + j] / (scale[i] * scale[j]);
        }
    }
    let (_, ld) = sem_lu_inv_logabsdet(&norm, m)?;
    Some(ld + log_scale)
}

fn sem_split_error_prefix(s: &str) -> (bool, &str) {
    if let Some(rest) = s.strip_prefix("e.").or_else(|| s.strip_prefix("E.")) {
        (true, rest)
    } else {
        (false, s)
    }
}

/// Compute `(cfi, tli)` matching StataNow/SE 19.5 `estat gof` after `sem` (including missing
/// `df_ms`/`df_bs`, saturated `df_ms <= 0`, and poor-fit clamping).
fn sem_cfi_tli(
    chi2_m: Option<f64>,
    df_m: Option<f64>,
    chi2_b: Option<f64>,
    df_b: Option<f64>,
) -> (Option<f64>, Option<f64>) {
    let (Some(cb), Some(db_df)) = (chi2_b, df_b) else {
        return (None, None);
    };
    let (Some(cm), Some(dm_df)) = (chi2_m, df_m) else {
        // Stata's `max(., 0) == 0` yields `cfi = 1` when baseline GoF is finite and model GoF is
        // suppressed (e.g. rank-deficient `var(F1@0)`), while `tli` stays missing `.`.
        return (Some(1.0), None);
    };
    if dm_df <= 0.0 {
        return (Some(1.0), Some(1.0));
    }
    let dm = (cm - dm_df).max(0.0);
    let db = (cb - db_df).max(dm).max(0.0);
    let cfi = if db <= 0.0 {
        None
    } else {
        Some((1.0 - dm / db).clamp(0.0, 1.0))
    };
    let tli = if db_df <= 0.0 {
        None
    } else {
        let rb = cb / db_df;
        let rm = cm / dm_df;
        if (rb - 1.0).abs() <= 1e-15 {
            None
        } else {
            Some((rb - rm) / (rb - 1.0))
        }
    };
    (cfi, tli)
}

/// Coefficient of determination `r(cd) = 1 - det(Psi_nz) / det(Sigma_yy_nz)` over endogenous
/// variables with positive error variance (exact across recursive, non-recursive, latent,
/// higher-order, and `var(e.*@0)` models; scale-invariant via scaled log-determinants).
fn sem_determination(psi: &[f64], sig_yy: &[f64], p: usize) -> f64 {
    let nz: Vec<usize> = (0..p)
        .filter(|&i| psi[i * p + i] > 1e-12 * sig_yy[i * p + i] && sig_yy[i * p + i] > 0.0)
        .collect();
    let log_det = |full: &[f64]| {
        let cells = nz.iter().flat_map(|a| nz.iter().map(move |b| a * p + b));
        let cells: Vec<f64> = cells.map(|at| full[at]).collect();
        sem_scaled_logabsdet(&cells, nz.len())
    };
    match (log_det(psi), log_det(sig_yy)) {
        (Some(ld_psi), Some(ld_sy)) if (ld_psi - ld_sy).abs() <= 1e-13 => 0.0,
        (Some(ld_psi), Some(ld_sy)) => 1.0 - (ld_psi - ld_sy).exp(),
        _ => f64::NAN,
    }
}

/// Pure-Rust `estat gof` after `sem`, black-box verified against StataNow/SE 19.5 across
/// observed & latent models, `stats(chi2|rmsea|ic|indices|residuals|all)`, `nodescribe`,
/// `vce(oim|robust|cluster|sbentler)`, `[fw]`/`[pw]`/`[iw]`, `method(ml|mlmv)`, `nomeans`,
/// `xconditional`/`noxconditional`, non-recursive cycles, `var(e.*@0)`, and rank-deficient models.
#[allow(clippy::too_many_lines)]
fn estat_gof_sem(
    session: &mut StataSession,
    main_raw: &str,
    opts_raw: &str,
) -> Result<(), SessionError> {
    if !main_raw.is_empty() {
        return Err(SessionError::runtime(
            101,
            "if/in and varlist not allowed with estat gof after sem",
        ));
    }
    let mut seen_stats_opt = false;
    let mut seen_all = false;
    let mut show_chi2 = false;
    let mut show_rmsea = false;
    let mut show_ic = false;
    let mut show_indices = false;
    let mut show_residuals = false;
    let mut any_stat_opt = false;
    let mut nodescribe = false;
    for opt in split_option_tokens(opts_raw) {
        if abbrev(&opt.name, "stats", 2) {
            if seen_stats_opt {
                return Err(SessionError::runtime(
                    198,
                    "option stats() may not be specified more than once",
                ));
            }
            let Some(arg) = opt.arg.as_deref() else {
                return Err(SessionError::runtime(
                    198,
                    "option stats() requires parentheses",
                ));
            };
            seen_stats_opt = true;
            let mut token_count = 0usize;
            for tok in arg.split_whitespace() {
                any_stat_opt = true;
                token_count += 1;
                let dup = if tok == "chi2" {
                    std::mem::replace(&mut show_chi2, true)
                } else if abbrev(tok, "rmsea", 3) {
                    std::mem::replace(&mut show_rmsea, true)
                } else if tok == "ic" {
                    std::mem::replace(&mut show_ic, true)
                } else if abbrev(tok, "indices", 3) {
                    std::mem::replace(&mut show_indices, true)
                } else if abbrev(tok, "residuals", 3) {
                    std::mem::replace(&mut show_residuals, true)
                } else if tok == "all" {
                    std::mem::replace(&mut seen_all, true)
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("option stats({tok}) not allowed"),
                    ));
                };
                if dup {
                    return Err(SessionError::runtime(
                        198,
                        format!("option stats({tok}) may not be specified more than once"),
                    ));
                }
            }
            if seen_all {
                if token_count > 1 {
                    return Err(SessionError::runtime(
                        198,
                        "option stats(all) may not be combined with other statistics",
                    ));
                }
                show_chi2 = true;
                show_rmsea = true;
                show_ic = true;
                show_indices = true;
                show_residuals = true;
            }
        } else if abbrev(&opt.name, "nodescribe", 5) && opt.arg.is_none() {
            if nodescribe {
                return Err(SessionError::runtime(
                    198,
                    "option nodescribe may not be specified more than once",
                ));
            }
            nodescribe = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if !any_stat_opt {
        show_chi2 = true;
    }

    let (
        n_obs,
        n_groups,
        n_missing,
        vce_str,
        is_sb,
        method_str,
        ll,
        rank,
        df_ms,
        chi2_ms,
        p_ms,
        df_bs,
        chi2_bs,
        p_bs,
        chi2sb_ms,
        psb_ms,
        chi2sb_bs,
        psb_bs,
        is_xconditional,
        oyvars,
        lyvars,
        oxvars,
        lxvars,
        b_mat,
        s_mat_obj,
    ) = {
        let e = session.e_returns();
        let split_m = |k: &str| -> Vec<String> {
            e.get_macro(k)
                .map(|s| s.split_whitespace().map(str::to_string).collect())
                .unwrap_or_default()
        };
        let get_s = |k: &str| match e.get_scalar(k) {
            Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
            _ => None,
        };
        let b_m = e
            .get_matrix("b")
            .cloned()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
        let s_m = e
            .get_matrix("S")
            .cloned()
            .ok_or_else(|| SessionError::runtime(321, "e(S) not found"))?;
        (
            get_s("N").unwrap_or(f64::NAN),
            get_s("N_groups").unwrap_or(1.0),
            get_s("N_missing").unwrap_or(0.0),
            e.get_macro("vce").unwrap_or("oim").to_ascii_lowercase(),
            get_s("sbentler") == Some(1.0)
                || e.get_macro("vce")
                    .is_some_and(|s| s.eq_ignore_ascii_case("sbentler")),
            e.get_macro("method").unwrap_or("ml").to_ascii_lowercase(),
            get_s("ll"),
            get_s("rank"),
            get_s("df_ms"),
            get_s("chi2_ms"),
            get_s("p_ms"),
            get_s("df_bs"),
            get_s("chi2_bs"),
            get_s("p_bs"),
            get_s("chi2sb_ms"),
            get_s("psb_ms"),
            get_s("chi2sb_bs"),
            get_s("psb_bs"),
            e.get_macro("xconditional").is_some(),
            split_m("oyvars"),
            split_m("lyvars"),
            split_m("oxvars"),
            split_m("lxvars"),
            b_m,
            s_m,
        )
    };
    if method_str != "ml" && method_str != "mlmv" {
        return Err(SessionError::not_implemented(format!(
            "estat gof after sem, method({method_str})"
        )));
    }
    if n_groups > 1.0 {
        return Err(SessionError::not_implemented(
            "estat gof after multi-group sem",
        ));
    }
    let (p_o, p_l, q_o, q_l) = (oyvars.len(), lyvars.len(), oxvars.len(), lxvars.len());
    let (p, q, d_o) = (p_o + p_l, q_o + q_l, p_o + q_o);
    if p_o == 0 || s_mat_obj.rows != d_o || s_mat_obj.cols != d_o {
        return Err(SessionError::runtime(
            321,
            "estat gof not valid for last sem estimates",
        ));
    }

    // Reconstruct `(Psi, Sig_yy, Sig_o)` directly from `e(b)` and `e(S)`.
    let endog: Vec<String> = oyvars.iter().chain(lyvars.iter()).cloned().collect();
    let exog: Vec<String> = oxvars.iter().chain(lxvars.iter()).cloned().collect();
    let s_obs: Vec<f64> = s_mat_obj
        .values
        .iter()
        .map(|c| match c {
            MatrixCell::Finite(v) => *v,
            _ => f64::NAN,
        })
        .collect();
    let b_vals: Vec<f64> = b_mat
        .values
        .iter()
        .map(|c| match c {
            MatrixCell::Finite(v) if v.is_finite() => *v,
            _ => 0.0,
        })
        .collect();
    let base_roles = sem_parse_param_roles(&b_mat.col_stripes, &endog, &exog, q_o, is_xconditional);
    let spec = SemMomentSpec {
        p_o,
        q_o,
        p,
        q,
        d_o,
        is_xconditional,
        modelmeans: false,
        s_obs: &s_obs,
        m_obs: None,
        base_roles: &base_roles,
    };
    let ev = sem_eval_moments_and_jacobians(&spec, &b_vals, None, None, &[], false)
        .ok_or_else(|| SessionError::runtime(506, "singular structural matrix"))?;
    let (psi, sig_yy, sig_o) = (ev.psi, ev.sig_yy, ev.sig_o);

    let cd = sem_determination(&psi, &sig_yy, p);

    // Standardized root mean squared residual `r(srmr)` (omitted under `method(mlmv)` with missing values).
    let has_missing = n_missing > 0.0;
    let srmr = if !has_missing {
        let n_cov = d_o * (d_o + 1) / 2;
        let mut sum_sq = 0.0;
        let mut ok = n_cov > 0;
        for r_i in 0..d_o {
            let s_rr = s_obs[r_i * d_o + r_i];
            for c_j in 0..=r_i {
                let s_cc = s_obs[c_j * d_o + c_j];
                let prod = s_rr * s_cc;
                if prod > 0.0 && prod.is_finite() {
                    let diff = (s_obs[r_i * d_o + c_j] - sig_o[r_i * d_o + c_j]) / prod.sqrt();
                    sum_sq += diff * diff;
                } else {
                    ok = false;
                }
            }
        }
        if ok && sum_sq.is_finite() {
            Some((sum_sq / (n_cov as f64)).sqrt())
        } else {
            None
        }
    } else {
        None
    };

    // Likelihood-based statistics (`vce(oim)` and `vce(sbentler)`); omitted for `vce(robust|cluster)` / `[pw]`.
    let is_likelihood_based = vce_str == "oim" || is_sb;
    let (rmsea, lb90_rmsea, ub90_rmsea, pclose) = if is_likelihood_based {
        match (df_ms, chi2_ms) {
            (Some(df), Some(_)) if df <= 0.0 => (Some(0.0), Some(0.0), Some(0.0), Some(1.0)),
            (Some(df), Some(c2)) if n_obs > 1.0 => {
                let denom = df * (n_obs - 1.0);
                let rm = ((c2 - df).max(0.0) / denom).sqrt();
                let lb = solve_rmsea_ncp(c2, df, 0.95).map(|l| (l / denom).sqrt());
                let ub = solve_rmsea_ncp(c2, df, 0.05).map(|l| (l / denom).sqrt());
                let cdf_pclose = ncchi2_cdf(c2, df, 0.05 * 0.05 * denom);
                let pcl = cdf_pclose.is_finite().then_some(1.0 - cdf_pclose);
                (Some(rm), lb, ub, pcl)
            }
            // Rank-deficient / missing model GoF (`var(F1@0)`, `mlmv nomeans`): Stata posts
            // `lb90_rmsea = 0` and missing `.` for `rmsea`, `ub90_rmsea`, and `pclose`.
            _ => (None, Some(0.0), None, None),
        }
    } else {
        (None, None, None, None)
    };
    let (aic, bic) = if is_likelihood_based {
        match (ll, rank) {
            (Some(l_val), Some(rk)) if n_obs > 0.0 => (
                Some(-2.0 * l_val + 2.0 * rk),
                Some(-2.0 * l_val + n_obs.ln() * rk),
            ),
            _ => (None, None),
        }
    } else {
        (None, None)
    };
    let (cfi, tli) = if is_likelihood_based {
        sem_cfi_tli(chi2_ms, df_ms, chi2_bs, df_bs)
    } else {
        (None, None)
    };
    let (rmsea_sb, cfi_sb, tli_sb) = if is_sb {
        let rm_sb = match (df_ms, chi2sb_ms) {
            (Some(df), Some(_)) if df <= 0.0 => Some(1.0),
            (Some(df), Some(c2)) if n_obs > 1.0 => {
                Some(((c2 - df).max(0.0) / (df * (n_obs - 1.0))).sqrt())
            }
            _ => None,
        };
        let (c_sb, t_sb) = sem_cfi_tli(chi2sb_ms, df_ms, chi2sb_bs, df_bs);
        (rm_sb, c_sb, t_sb)
    } else {
        (None, None, None)
    };

    let opt_scalar = |val: Option<f64>| match val {
        Some(v) if v.is_finite() => StataScalar::Float(v),
        _ => StataScalar::Missing(StataMissing::Dot),
    };

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N_groups", StataScalar::from_f64(n_groups));
    r.set_scalar("cd", StataScalar::from_f64(cd));
    if let Some(sr) = srmr {
        r.set_scalar("srmr", StataScalar::from_f64(sr));
    }
    if is_likelihood_based {
        for (name, val) in [
            ("chi2_ms", chi2_ms),
            ("df_ms", df_ms),
            ("p_ms", p_ms),
            ("chi2_bs", chi2_bs),
            ("df_bs", df_bs),
            ("p_bs", p_bs),
            ("rmsea", rmsea),
            ("lb90_rmsea", lb90_rmsea),
            ("ub90_rmsea", ub90_rmsea),
            ("pclose", pclose),
            ("aic", aic),
            ("bic", bic),
            ("cfi", cfi),
            ("tli", tli),
        ] {
            r.set_scalar(name, opt_scalar(val));
        }
        if is_sb {
            for (name, val) in [
                ("chi2sb_ms", chi2sb_ms),
                ("psb_ms", psb_ms),
                ("chi2sb_bs", chi2sb_bs),
                ("psb_bs", psb_bs),
                ("rmsea_sb", rmsea_sb),
                ("cfi_sb", cfi_sb),
                ("tli_sb", tli_sb),
            ] {
                r.set_scalar(name, opt_scalar(val));
            }
        }
    }
    r.set_matrix(
        "nobs",
        plain_matrix(&names(&["N"]), &names(&["c1"]), &[n_obs]),
    );

    if session.output_enabled() {
        let fmt_opt = |v: Option<f64>, prec: usize| match v {
            Some(x) if x.is_finite() => format!("{x:>10.prec$}"),
            _ => format!("{:>10}", "."),
        };
        let rule = "-".repeat(if nodescribe { 35 } else { 75 });
        let row = |lbl: &str, val: String, desc: &str| {
            if nodescribe {
                format!("{lbl:>20} | {val}")
            } else {
                format!("{lbl:>20} | {val}   {desc}")
            }
        };
        session.write_output_line("");
        session.write_output_line(&rule);
        session.write_output_line(&row(
            "Fit statistic",
            format!("{:>10}", "Value"),
            "Description",
        ));
        session.write_output_line(&rule);
        if show_chi2 && is_likelihood_based {
            session.write_output_line(&row("chi2_ms", fmt_opt(chi2_ms, 3), "model vs. saturated"));
            session.write_output_line(&row("p > chi2", fmt_opt(p_ms, 3), ""));
            session.write_output_line(&row(
                "chi2_bs",
                fmt_opt(chi2_bs, 3),
                "baseline vs. saturated",
            ));
            session.write_output_line(&row("p > chi2", fmt_opt(p_bs, 3), ""));
            if is_sb {
                session.write_output_line(&row(
                    "chi2sb_ms",
                    fmt_opt(chi2sb_ms, 3),
                    "Satorra-Bentler model vs. saturated",
                ));
                session.write_output_line(&row("p > chi2", fmt_opt(psb_ms, 3), ""));
                session.write_output_line(&row(
                    "chi2sb_bs",
                    fmt_opt(chi2sb_bs, 3),
                    "Satorra-Bentler baseline vs. saturated",
                ));
                session.write_output_line(&row("p > chi2", fmt_opt(psb_bs, 3), ""));
            }
        }
        if show_rmsea && is_likelihood_based {
            session.write_output_line(&row(
                "RMSEA",
                fmt_opt(rmsea, 3),
                "Root mean squared error of approximation",
            ));
            session.write_output_line(&row("90% CI, lower bound", fmt_opt(lb90_rmsea, 3), ""));
            session.write_output_line(&row("upper bound", fmt_opt(ub90_rmsea, 3), ""));
            session.write_output_line(&row(
                "pclose",
                fmt_opt(pclose, 3),
                "Probability RMSEA <= 0.05",
            ));
            if is_sb {
                session.write_output_line(&row(
                    "RMSEA_SB",
                    fmt_opt(rmsea_sb, 3),
                    "Satorra-Bentler RMSEA",
                ));
            }
        }
        if show_ic && is_likelihood_based {
            session.write_output_line(&row(
                "AIC",
                fmt_opt(aic, 3),
                "Akaike's information criterion",
            ));
            session.write_output_line(&row(
                "BIC",
                fmt_opt(bic, 3),
                "Bayesian information criterion",
            ));
        }
        if show_indices && is_likelihood_based {
            session.write_output_line(&row("CFI", fmt_opt(cfi, 3), "Comparative fit index"));
            session.write_output_line(&row("TLI", fmt_opt(tli, 3), "Tucker-Lewis index"));
            if is_sb {
                session.write_output_line(&row(
                    "CFI_SB",
                    fmt_opt(cfi_sb, 3),
                    "Satorra-Bentler CFI",
                ));
                session.write_output_line(&row(
                    "TLI_SB",
                    fmt_opt(tli_sb, 3),
                    "Satorra-Bentler TLI",
                ));
            }
        }
        if show_residuals || !is_likelihood_based {
            if let Some(sr) = srmr {
                session.write_output_line(&row(
                    "SRMR",
                    fmt_opt(Some(sr), 3),
                    "Standardized root mean squared residual",
                ));
            }
            session.write_output_line(&row(
                "CD",
                fmt_opt(cd.is_finite().then_some(cd), 3),
                "Coefficient of determination",
            ));
        }
        session.write_output_line(&rule);
    }
    session.set_last_rc(0);
    Ok(())
}

/// `estat eqgof` after `sem`, black-box verified against StataNow/SE 19.5: how well each equation
/// fits. A prediction is `y` less its error, so `Cov(y, prediction) = Var(y) - Cov(y, error)` with
/// `Cov(y, error) = (I - B)^-1 Psi`.
#[allow(clippy::too_many_lines)]
fn estat_eqgof(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e = session.e_returns();
    if e.get_macro("cmd") != Some("sem") {
        return Err(SessionError::runtime(321, "invalid subcommand eqgof"));
    }
    let (main, options) = split_args(args);
    if !main.is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let mut format: Option<String> = None;
    for option in split_option_tokens(options) {
        let arg = option.arg.as_deref().map(str::trim);
        match arg {
            Some(arg) if format.is_none() && abbrev(&option.name, "format", 3) => {
                if !arg.is_empty() && !arg.starts_with('%') {
                    return Err(SessionError::runtime(111, format!("{arg} not found")));
                }
                format = Some(arg.to_string());
            }
            _ => return Err(SessionError::option_not_allowed(&option.name)),
        }
    }
    let list = |name| {
        names(
            &e.get_macro(name)
                .unwrap_or("")
                .split_whitespace()
                .collect::<Vec<_>>(),
        )
    };
    let (observed, oxvars) = (list("oyvars"), list("oxvars"));
    let endog = [observed.clone(), list("lyvars")].concat();
    let exog = [oxvars.clone(), list("lxvars")].concat();
    let (p, d_o) = (endog.len(), observed.len() + oxvars.len());
    if e_scalar(session, "N_groups").is_some_and(|groups| groups > 1.0)
        || !matches!(e.get_macro("method"), None | Some("ml" | "mlmv"))
    {
        let text = "estat eqgof after sem with group() or method(adf)";
        return Err(SessionError::not_implemented(text));
    }
    let xconditional = e.get_macro("xconditional").is_some();
    let matrix = |name| e.get_matrix(name).ok_or_else(no_estimates);
    let (b, s) = (matrix("b")?, matrix("S")?);
    let values = |m: &StataMatrix| -> Vec<f64> {
        let number = |c: &MatrixCell| match c {
            MatrixCell::Finite(v) => *v,
            MatrixCell::Missing(_) => f64::NAN,
        };
        m.values.iter().map(number).collect()
    };
    if s.values.len() != d_o * d_o {
        return Err(no_estimates());
    }
    let roles = sem_parse_param_roles(&b.col_stripes, &endog, &exog, oxvars.len(), xconditional);
    let spec = SemMomentSpec {
        p_o: observed.len(),
        q_o: oxvars.len(),
        p,
        q: exog.len(),
        d_o,
        is_xconditional: xconditional,
        modelmeans: false,
        s_obs: &values(s),
        m_obs: None,
        base_roles: &roles,
    };
    if p == 0 {
        session.r_returns_mut().clear();
        return Ok(());
    }
    let fit = sem_eval_moments_and_jacobians(&spec, &values(b), None, None, &[], false)
        .ok_or_else(|| SessionError::runtime(506, "singular structural matrix"))?;
    let with_error = matmul(&fit.a_inv, &fit.psi, p, p, p);
    // Black-box Stata 19.5: without an exogenous variable these two columns are 0.
    let explained = !exog.is_empty();
    let mut cells = Vec::with_capacity(5 * p);
    for at in (0..p).map(|i| i * p + i) {
        let (total, residual) = (fit.sig_yy[at], fit.psi[at]);
        let predicted = total - 2.0 * with_error[at] + residual;
        let predicted = if predicted > 1e-14 * total {
            predicted
        } else {
            0.0
        };
        let mc = (total - with_error[at]) / (total * predicted).sqrt();
        let share = [1.0 - residual / total, mc].map(|v| if explained { v } else { 0.0 });
        cells.extend([total, predicted, residual, share[0], share[1]]);
    }
    let cd = sem_determination(&fit.psi, &fit.sig_yy, p);
    let n = e_scalar(session, "N").unwrap_or(f64::NAN);

    let known = |f: &String| crate::runtime::expr_ext::parse_display_format(f).is_some();
    let format = format.filter(known).unwrap_or_else(|| "%9.0g".to_string());
    let shown = |v: &f64| {
        let text = crate::runtime::expr_ext::format_display(StataNum::from_f64(*v), &format);
        format!(" {:>10}", text.unwrap_or_default().trim())
    };
    session.write_output_line("Equation-level goodness of fit");
    session
        .write_output_line("  Dep. var. |     fitted  predicted   residual  R-squared         mc");
    for (name, row) in endog.iter().zip(cells.chunks_exact(5)) {
        let row: String = row.iter().map(shown).collect();
        session.write_output_line(&format!("{name:>11} |{row}"));
    }
    session.write_output_line(&format!("    Overall |{:>43}", shown(&cd)));

    let pair = |eq: &str, name: &str| (eq.to_string(), name.to_string());
    let kinds = ["observed", "latent"].map(|kind| move |name: &String| pair(kind, name));
    let (first, last) = endog.split_at(observed.len());
    let rows = first.iter().map(kinds[0]).chain(last.iter().map(kinds[1]));
    let columns = vec![
        pair("Variance", "fitted"),
        pair("Variance", "predicted"),
        pair("Variance", "residual"),
        pair("R-squared", "_cons"),
        pair("mc", "_cons"),
    ];
    let cells = cells.into_iter().map(cell).collect();
    let eqfit = StataMatrix::new(p, 5, rows.collect(), columns, cells);
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N_groups", StataScalar::from_f64(1.0));
    r.set_scalar("CD", StataScalar::from_f64(cd));
    r.set_matrix("nobs", plain_matrix(&names(&["N"]), &names(&["c1"]), &[n]));
    r.set_matrix("eqfit", eqfit);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat residuals (after sem)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SemParamRole {
    Beta { eq: usize, src_y: usize },
    Gamma { eq: usize, src_x: usize },
    Intercept { eq: usize },
    ErrVar { eq: usize },
    ErrCov { i: usize, j: usize },
    ExogVar { x: usize },
    ExogCov { i: usize, j: usize },
    ExogMean { x: usize },
}

impl SemParamRole {
    fn canonical(self) -> Self {
        match self {
            Self::ErrCov { i, j } => Self::ErrCov {
                i: i.min(j),
                j: i.max(j),
            },
            Self::ExogCov { i, j } => Self::ExogCov {
                i: i.min(j),
                j: i.max(j),
            },
            other => other,
        }
    }
}

struct SemMomentSpec<'a> {
    p_o: usize,
    q_o: usize,
    p: usize,
    q: usize,
    d_o: usize,
    is_xconditional: bool,
    modelmeans: bool,
    s_obs: &'a [f64],
    m_obs: Option<&'a [f64]>,
    base_roles: &'a [Option<SemParamRole>],
}

struct SemEvaluated {
    /// `(I - B)^-1`.
    a_inv: Vec<f64>,
    psi: Vec<f64>,
    phi: Vec<f64>,
    sig_yy: Vec<f64>,
    sig_o: Vec<f64>,
    mu_o: Vec<f64>,
    /// Analytic `d(Sig_o[ri, cj]) / d(param_k)` indexed as `(ri * d_o + cj) * k_act + k`.
    j_sig: Vec<f64>,
    /// Analytic `d(mu_o[i]) / d(param_k)` indexed as `i * k_act + k`.
    j_mu: Vec<f64>,
}

fn sem_parse_param_roles(
    stripes: &[(String, String)],
    endog: &[String],
    exog: &[String],
    q_o: usize,
    is_xconditional: bool,
) -> Vec<Option<SemParamRole>> {
    let pos = |v: &[String], name: &str| v.iter().position(|s| s == name);
    stripes
        .iter()
        .map(|(eq, name)| {
            if eq == "/" {
                if let Some(s) = name
                    .strip_prefix("var(e.")
                    .and_then(|s| s.strip_suffix(')'))
                {
                    pos(endog, s).map(|eq| SemParamRole::ErrVar { eq })
                } else if let Some(s) = name.strip_prefix("var(").and_then(|s| s.strip_suffix(')'))
                {
                    pos(exog, s)
                        .filter(|&k| !is_xconditional || k >= q_o)
                        .map(|x| SemParamRole::ExogVar { x })
                } else if let Some(s) = name.strip_prefix("mean(").and_then(|s| s.strip_suffix(')'))
                {
                    pos(exog, s)
                        .filter(|&k| !is_xconditional || k >= q_o)
                        .map(|x| SemParamRole::ExogMean { x })
                } else if let Some((l, r)) = name
                    .strip_prefix("cov(")
                    .and_then(|s| s.strip_suffix(')'))
                    .and_then(|s| s.split_once(','))
                {
                    let ((le, lv), (re, rv)) = (
                        sem_split_error_prefix(l.trim()),
                        sem_split_error_prefix(r.trim()),
                    );
                    if le && re {
                        Some(SemParamRole::ErrCov {
                            i: pos(endog, lv)?,
                            j: pos(endog, rv)?,
                        })
                    } else if !le && !re {
                        let (a, b) = (pos(exog, lv)?, pos(exog, rv)?);
                        (!is_xconditional || a >= q_o || b >= q_o)
                            .then_some(SemParamRole::ExogCov { i: a, j: b })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if let Some(eq_i) = pos(endog, eq) {
                if name == "_cons" {
                    Some(SemParamRole::Intercept { eq: eq_i })
                } else if let Some(sy) = pos(endog, name) {
                    Some(SemParamRole::Beta {
                        eq: eq_i,
                        src_y: sy,
                    })
                } else {
                    pos(exog, name).map(|sx| SemParamRole::Gamma {
                        eq: eq_i,
                        src_x: sx,
                    })
                }
            } else {
                None
            }
        })
        .collect()
}

/// Evaluate model-implied `(Psi, Sig_yy, Sig_o, mu_o)` and analytic Jacobians w.r.t. `jac_roles`.
fn sem_eval_moments_and_jacobians(
    spec: &SemMomentSpec<'_>,
    b_vals: &[f64],
    mu_x_obs_override: Option<&[f64]>,
    phi_obs_override: Option<&[f64]>,
    jac_roles: &[Option<SemParamRole>],
    need_jac: bool,
) -> Option<SemEvaluated> {
    let (p_o, q_o, p, q, d_o) = (spec.p_o, spec.q_o, spec.p, spec.q, spec.d_o);
    let (mut b_sem, mut g_sem, mut alpha, mut psi, mut phi, mut mu_x) = (
        vec![0.0; p * p],
        vec![0.0; p * q],
        vec![0.0; p],
        vec![0.0; p * p],
        vec![0.0; q * q],
        vec![0.0; q],
    );
    if spec.is_xconditional && q_o > 0 {
        for a in 0..q_o {
            for c in 0..q_o {
                phi[a * q + c] = phi_obs_override
                    .map_or(spec.s_obs[(p_o + a) * d_o + (p_o + c)], |ov| {
                        ov[a * q_o + c]
                    });
            }
        }
        if spec.modelmeans {
            if let Some(ov) = mu_x_obs_override {
                mu_x[..q_o].copy_from_slice(&ov[..q_o]);
            } else if let Some(m_obs) = spec.m_obs {
                mu_x[..q_o].copy_from_slice(&m_obs[p_o..p_o + q_o]);
            }
        }
    }
    for (idx, &role_opt) in spec.base_roles.iter().enumerate() {
        let Some(role) = role_opt else { continue };
        let c = b_vals.get(idx).copied().unwrap_or(0.0);
        match role {
            SemParamRole::Beta { eq, src_y } => b_sem[eq * p + src_y] = c,
            SemParamRole::Gamma { eq, src_x } => g_sem[eq * q + src_x] = c,
            SemParamRole::Intercept { eq } => alpha[eq] = c,
            SemParamRole::ErrVar { eq } => psi[eq * p + eq] = c,
            SemParamRole::ErrCov { i, j } => {
                psi[i * p + j] = c;
                psi[j * p + i] = c;
            }
            SemParamRole::ExogVar { x } => phi[x * q + x] = c,
            SemParamRole::ExogCov { i, j } => {
                phi[i * q + j] = c;
                phi[j * q + i] = c;
            }
            SemParamRole::ExogMean { x } if spec.modelmeans => mu_x[x] = c,
            SemParamRole::ExogMean { .. } => {}
        }
    }

    let i_minus_b: Vec<f64> = (0..p * p)
        .map(|idx| if idx / p == idx % p { 1.0 } else { 0.0 } - b_sem[idx])
        .collect();
    let (a_inv, _) = sem_lu_inv_logabsdet(&i_minus_b, p)?;
    let r_mat = if q > 0 {
        matmul(&a_inv, &g_sem, p, p, q)
    } else {
        Vec::new()
    };
    let sig_yx = if q > 0 {
        matmul(&r_mat, &phi, p, q, q)
    } else {
        Vec::new()
    };
    let mut inner = psi.clone();
    if q > 0 {
        let gpg = matmul(
            &matmul(&g_sem, &phi, p, q, q),
            &transpose(&g_sem, p, q),
            p,
            q,
            p,
        );
        for (dst, &val) in inner.iter_mut().zip(&gpg) {
            *dst += val;
        }
    }
    let sig_yy = matmul(
        &matmul(&a_inv, &inner, p, p, p),
        &transpose(&a_inv, p, p),
        p,
        p,
        p,
    );
    let mut sig_o = vec![0.0; d_o * d_o];
    for i in 0..p_o {
        for j in 0..p_o {
            sig_o[i * d_o + j] = sig_yy[i * p + j];
        }
        for k in 0..q_o {
            sig_o[i * d_o + (p_o + k)] = sig_yx[i * q + k];
            sig_o[(p_o + k) * d_o + i] = sig_yx[i * q + k];
        }
    }
    for a in 0..q_o {
        for c in 0..q_o {
            sig_o[(p_o + a) * d_o + (p_o + c)] = phi[a * q + c];
        }
    }

    let (mut mu_y, mut mu_o) = (vec![0.0; p], vec![0.0; d_o]);
    if spec.modelmeans {
        let rhs: Vec<f64> = (0..p)
            .map(|i| alpha[i] + (0..q).map(|k| g_sem[i * q + k] * mu_x[k]).sum::<f64>())
            .collect();
        for i in 0..p {
            mu_y[i] = (0..p).map(|j| a_inv[i * p + j] * rhs[j]).sum();
        }
        mu_o[..p_o].copy_from_slice(&mu_y[..p_o]);
        mu_o[p_o..d_o].copy_from_slice(&mu_x[..q_o]);
    }

    let k_act = jac_roles.len();
    let mut j_sig = if need_jac {
        vec![0.0; d_o * d_o * k_act]
    } else {
        Vec::new()
    };
    let mut j_mu = if need_jac && spec.modelmeans {
        vec![0.0; d_o * k_act]
    } else {
        Vec::new()
    };
    if need_jac {
        for (k, &role_opt) in jac_roles.iter().enumerate() {
            let Some(role) = role_opt else { continue };
            for ri in 0..d_o {
                for cj in 0..=ri {
                    let val = match role {
                        SemParamRole::Beta { eq, src_y } => {
                            if ri < p_o && cj < p_o {
                                a_inv[ri * p + eq] * sig_yy[src_y * p + cj]
                                    + sig_yy[ri * p + src_y] * a_inv[cj * p + eq]
                            } else if ri >= p_o && cj < p_o {
                                a_inv[cj * p + eq] * sig_yx[src_y * q + (ri - p_o)]
                            } else {
                                0.0
                            }
                        }
                        SemParamRole::Gamma { eq, src_x } => {
                            if ri < p_o && cj < p_o {
                                a_inv[ri * p + eq] * sig_yx[cj * q + src_x]
                                    + sig_yx[ri * q + src_x] * a_inv[cj * p + eq]
                            } else if ri >= p_o && cj < p_o {
                                a_inv[cj * p + eq] * phi[src_x * q + (ri - p_o)]
                            } else {
                                0.0
                            }
                        }
                        SemParamRole::ErrVar { eq } => {
                            if ri < p_o && cj < p_o {
                                a_inv[ri * p + eq] * a_inv[cj * p + eq]
                            } else {
                                0.0
                            }
                        }
                        SemParamRole::ErrCov { i: i0, j: j0 } => {
                            if ri < p_o && cj < p_o {
                                a_inv[ri * p + i0] * a_inv[cj * p + j0]
                                    + a_inv[ri * p + j0] * a_inv[cj * p + i0]
                            } else {
                                0.0
                            }
                        }
                        SemParamRole::ExogVar { x } => {
                            if ri < p_o && cj < p_o {
                                r_mat[ri * q + x] * r_mat[cj * q + x]
                            } else if ri >= p_o && cj < p_o {
                                if ri - p_o == x {
                                    r_mat[cj * q + x]
                                } else {
                                    0.0
                                }
                            } else if ri - p_o == x && cj - p_o == x {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        SemParamRole::ExogCov { i: i0, j: j0 } => {
                            if ri < p_o && cj < p_o {
                                r_mat[ri * q + i0] * r_mat[cj * q + j0]
                                    + r_mat[ri * q + j0] * r_mat[cj * q + i0]
                            } else if ri >= p_o && cj < p_o {
                                let kk = ri - p_o;
                                (if kk == j0 { r_mat[cj * q + i0] } else { 0.0 })
                                    + (if kk == i0 { r_mat[cj * q + j0] } else { 0.0 })
                            } else {
                                let (ra, rb) = (ri - p_o, cj - p_o);
                                if (ra == i0 && rb == j0) || (ra == j0 && rb == i0) {
                                    1.0
                                } else {
                                    0.0
                                }
                            }
                        }
                        SemParamRole::Intercept { .. } | SemParamRole::ExogMean { .. } => 0.0,
                    };
                    if val != 0.0 {
                        j_sig[(ri * d_o + cj) * k_act + k] = val;
                        j_sig[(cj * d_o + ri) * k_act + k] = val;
                    }
                }
            }
            if spec.modelmeans {
                match role {
                    SemParamRole::Beta { eq, src_y } => {
                        for i in 0..p_o {
                            j_mu[i * k_act + k] = a_inv[i * p + eq] * mu_y[src_y];
                        }
                    }
                    SemParamRole::Gamma { eq, src_x } => {
                        for i in 0..p_o {
                            j_mu[i * k_act + k] = a_inv[i * p + eq] * mu_x[src_x];
                        }
                    }
                    SemParamRole::Intercept { eq } => {
                        for i in 0..p_o {
                            j_mu[i * k_act + k] = a_inv[i * p + eq];
                        }
                    }
                    SemParamRole::ExogMean { x } => {
                        for i in 0..p_o {
                            j_mu[i * k_act + k] = r_mat[i * q + x];
                        }
                        if x < q_o {
                            j_mu[(p_o + x) * k_act + k] = 1.0;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Some(SemEvaluated {
        a_inv,
        psi,
        phi,
        sig_yy,
        sig_o,
        mu_o,
        j_sig,
        j_mu,
    })
}

/// Evaluate the analytic Gaussian ML gradient w.r.t. `aug_roles` at `(b_vals, mu_x_obs, phi_obs)`.
fn sem_eval_ml_grad_aug(
    spec: &SemMomentSpec<'_>,
    b_vals: &[f64],
    mu_x_obs: &[f64],
    phi_obs: &[f64],
    aug_roles: &[Option<SemParamRole>],
    n_obs: f64,
) -> Option<Vec<f64>> {
    let ev = sem_eval_moments_and_jacobians(
        spec,
        b_vals,
        Some(mu_x_obs),
        Some(phi_obs),
        aug_roles,
        true,
    )?;
    let (d_o, k_aug) = (spec.d_o, aug_roles.len());
    let w_inv = invert_sym(&ev.sig_o, d_o)?;
    let delta: Vec<f64> = if spec.modelmeans {
        let m_obs = spec.m_obs?;
        (0..d_o).map(|i| m_obs[i] - ev.mu_o[i]).collect()
    } else {
        vec![0.0; d_o]
    };
    let t_diff: Vec<f64> = (0..d_o * d_o)
        .map(|idx| spec.s_obs[idx] + delta[idx / d_o] * delta[idx % d_o] - ev.sig_o[idx])
        .collect();
    let g_sig = matmul(
        &matmul(&w_inv, &t_diff, d_o, d_o, d_o),
        &w_inv,
        d_o,
        d_o,
        d_o,
    );
    let g_mu: Vec<f64> = if spec.modelmeans {
        (0..d_o)
            .map(|i| n_obs * (0..d_o).map(|j| w_inv[i * d_o + j] * delta[j]).sum::<f64>())
            .collect()
    } else {
        Vec::new()
    };
    let mut grad = vec![0.0; k_aug];
    for (k, gk) in grad.iter_mut().enumerate() {
        let mut acc = 0.0;
        for i in 0..d_o {
            acc += 0.5 * n_obs * g_sig[i * d_o + i] * ev.j_sig[(i * d_o + i) * k_aug + k];
            for j in 0..i {
                acc += n_obs * g_sig[i * d_o + j] * ev.j_sig[(i * d_o + j) * k_aug + k];
            }
        }
        if spec.modelmeans {
            for (i, &gmi) in g_mu.iter().enumerate() {
                acc += gmi * ev.j_mu[i * k_aug + k];
            }
        }
        *gk = acc;
    }
    Some(grad)
}

/// Evaluate `(N/2) * tr(W * E_{r1,c1} * U * E_{r2,c2})` in O(1) for symmetric elementary basis `E_{r,c}`.
#[inline]
fn sem_q_elem(
    w: &[f64],
    u: &[f64],
    d_o: usize,
    p1: (usize, usize),
    p2: (usize, usize),
    n_obs: f64,
) -> f64 {
    let e1: &[(usize, usize)] = if p1.0 == p1.1 {
        &[p1]
    } else {
        &[p1, (p1.1, p1.0)]
    };
    let e2: &[(usize, usize)] = if p2.0 == p2.1 {
        &[p2]
    } else {
        &[p2, (p2.1, p2.0)]
    };
    let s: f64 = e1
        .iter()
        .flat_map(|&(a, b)| {
            e2.iter()
                .map(move |&(c, d)| w[d * d_o + a] * u[b * d_o + c])
        })
        .sum();
    0.5 * n_obs * s
}

/// Under `xconditional`, compute the augmented OIM parameter covariance over free `e(b)` entries
/// (`V[k,k] > 0`), observed exogenous means `mu_{x_o}` (when `modelmeans`), and `vech(Phi_{o,o})`,
/// subtracting the `Sig_xx`-only OIM block `Q(D0, D0)` on `vech(Phi_{o,o})` and inverting via
/// positive-pivot symmetric sweep (`sym_invsym_pivoted`, matching Stata's `invsym`).
/// Evaluates in unit-variance rescaled coordinates (`c_i = 1/sqrt(S_ii)`) so finite-difference
/// steps and `sym_invsym_pivoted` tolerances are strictly invariant across extreme/mixed scales.
fn sem_xcond_augmented_vce(
    spec: &SemMomentSpec<'_>,
    b_orig: &[f64],
    v_orig: &[f64],
    n_obs: f64,
) -> Option<(Vec<Option<SemParamRole>>, Vec<f64>, SemEvaluated)> {
    let (k_b, p_o, q_o, d_o) = (b_orig.len(), spec.p_o, spec.q_o, spec.d_o);
    let c_obs: Vec<f64> = (0..d_o)
        .map(|i| {
            let sd = spec.s_obs[i * d_o + i].sqrt();
            if sd > 0.0 && sd.is_finite() {
                1.0 / sd
            } else {
                1.0
            }
        })
        .collect();
    let sc_y = |i: usize| if i < p_o { c_obs[i] } else { 1.0 };
    let sc_x = |a: usize| if a < q_o { c_obs[p_o + a] } else { 1.0 };
    let s_sc: Vec<f64> = (0..d_o * d_o)
        .map(|idx| spec.s_obs[idx] * c_obs[idx / d_o] * c_obs[idx % d_o])
        .collect();
    let m_sc: Option<Vec<f64>> = spec
        .m_obs
        .map(|m| (0..d_o).map(|i| m[i] * c_obs[i]).collect());
    let b_sc: Vec<f64> = b_orig
        .iter()
        .enumerate()
        .map(|(k, &v)| match spec.base_roles[k] {
            Some(SemParamRole::Beta { eq, src_y }) => v * sc_y(eq) / sc_y(src_y),
            Some(SemParamRole::Gamma { eq, src_x }) => v * sc_y(eq) / sc_x(src_x),
            Some(SemParamRole::Intercept { eq }) => v * sc_y(eq),
            Some(SemParamRole::ErrVar { eq }) => v * sc_y(eq) * sc_y(eq),
            Some(SemParamRole::ErrCov { i, j }) => v * sc_y(i) * sc_y(j),
            Some(SemParamRole::ExogVar { x }) => v * sc_x(x) * sc_x(x),
            Some(SemParamRole::ExogCov { i, j }) => v * sc_x(i) * sc_x(j),
            Some(SemParamRole::ExogMean { x }) => v * sc_x(x),
            None => v,
        })
        .collect();
    let spec_sc = SemMomentSpec {
        s_obs: &s_sc,
        m_obs: m_sc.as_deref(),
        ..*spec
    };

    let (mut free_b_idx, mut aug_roles, mut aug_vals) = (Vec::new(), Vec::new(), Vec::new());
    for (k, &role_opt) in spec.base_roles.iter().enumerate() {
        let vd = v_orig.get(k * k_b + k).copied().unwrap_or(0.0);
        if vd > 0.0 && vd.is_finite() && role_opt.is_some() {
            free_b_idx.push(k);
            aug_roles.push(role_opt);
            aug_vals.push(b_sc[k]);
        }
    }
    let n_free_b = free_b_idx.len();
    let mut mu_x_base = vec![0.0; q_o];
    if spec.modelmeans
        && let Some(m_obs) = m_sc.as_deref()
    {
        mu_x_base.copy_from_slice(&m_obs[p_o..p_o + q_o]);
        for (a, &mv) in mu_x_base.iter().enumerate() {
            aug_roles.push(Some(SemParamRole::ExogMean { x: a }));
            aug_vals.push(mv);
        }
    }
    let n_before_phi = aug_roles.len();
    let mut phi_base = vec![0.0; q_o * q_o];
    let mut phi_pairs = Vec::with_capacity(q_o * (q_o + 1) / 2);
    for a in 0..q_o {
        for c in 0..q_o {
            phi_base[a * q_o + c] = s_sc[(p_o + a) * d_o + (p_o + c)];
        }
        phi_pairs.push((a, a));
        aug_roles.push(Some(SemParamRole::ExogVar { x: a }));
        aug_vals.push(phi_base[a * q_o + a]);
    }
    for a in 0..q_o {
        for b in (a + 1)..q_o {
            phi_pairs.push((a, b));
            aug_roles.push(Some(SemParamRole::ExogCov { i: a, j: b }));
            aug_vals.push(phi_base[a * q_o + b]);
        }
    }

    let mut ev = sem_eval_moments_and_jacobians(
        &spec_sc,
        &b_sc,
        Some(&mu_x_base),
        Some(&phi_base),
        &aug_roles,
        true,
    )?;
    let k_aug = aug_roles.len();
    if k_aug == 0 {
        let ev_raw = sem_eval_moments_and_jacobians(spec, b_orig, None, None, &[], false)?;
        return Some((aug_roles, Vec::new(), ev_raw));
    }

    let mut h_aug = vec![0.0; k_aug * k_aug];
    let (mut b_w, mut mux_w, mut phi_w) = (b_sc, mu_x_base, phi_base);
    let mut perturb_eval = |col: usize, delta_step: f64| -> Option<Vec<f64>> {
        if col < n_free_b {
            b_w[free_b_idx[col]] = aug_vals[col] + delta_step;
        } else if col < n_before_phi {
            mux_w[col - n_free_b] = aug_vals[col] + delta_step;
        } else {
            let (ra, rb) = phi_pairs[col - n_before_phi];
            phi_w[ra * q_o + rb] = aug_vals[col] + delta_step;
            phi_w[rb * q_o + ra] = aug_vals[col] + delta_step;
        }
        let g = sem_eval_ml_grad_aug(&spec_sc, &b_w, &mux_w, &phi_w, &aug_roles, n_obs);
        if col < n_free_b {
            b_w[free_b_idx[col]] = aug_vals[col];
        } else if col < n_before_phi {
            mux_w[col - n_free_b] = aug_vals[col];
        } else {
            let (ra, rb) = phi_pairs[col - n_before_phi];
            phi_w[ra * q_o + rb] = aug_vals[col];
            phi_w[rb * q_o + ra] = aug_vals[col];
        }
        g
    };
    for col in 0..k_aug {
        let step = 1e-6 * aug_vals[col].abs().max(1.0);
        let (gp, gm) = (perturb_eval(col, step)?, perturb_eval(col, -step)?);
        for row in 0..k_aug {
            h_aug[row * k_aug + col] = -(gp[row] - gm[row]) / (2.0 * step);
        }
    }
    symmetrize(&mut h_aug, k_aug);

    let w_inv = invert_sym(&ev.sig_o, d_o)?;
    let delta: Vec<f64> = if spec.modelmeans {
        let m_obs = m_sc.as_deref()?;
        (0..d_o).map(|i| m_obs[i] - ev.mu_o[i]).collect()
    } else {
        vec![0.0; d_o]
    };
    let m2s: Vec<f64> = (0..d_o * d_o)
        .map(|idx| 2.0 * (s_sc[idx] + delta[idx / d_o] * delta[idx % d_o]) - ev.sig_o[idx])
        .collect();
    let u_mat = matmul(&matmul(&w_inv, &m2s, d_o, d_o, d_o), &w_inv, d_o, d_o, d_o);
    for (i, &(a1, b1)) in phi_pairs.iter().enumerate() {
        for (j, &(a2, b2)) in phi_pairs[..=i].iter().enumerate() {
            let qv = sem_q_elem(
                &w_inv,
                &u_mat,
                d_o,
                (p_o + a1, p_o + b1),
                (p_o + a2, p_o + b2),
                n_obs,
            );
            h_aug[(n_before_phi + i) * k_aug + (n_before_phi + j)] -= qv;
            if i != j {
                h_aug[(n_before_phi + j) * k_aug + (n_before_phi + i)] -= qv;
            }
        }
    }
    let (v_aug_sc, _) = sym_invsym_pivoted(&h_aug, k_aug);

    // Unscale `(sig_o, mu_o, j_sig, j_mu)` back to original units (parameter scale cancels in J*V*J').
    let ev_raw = sem_eval_moments_and_jacobians(spec, b_orig, None, None, &[], false)?;
    ev.sig_o = ev_raw.sig_o;
    ev.mu_o = ev_raw.mu_o;
    for ri in 0..d_o {
        for cj in 0..d_o {
            let inv_c = 1.0 / (c_obs[ri] * c_obs[cj]);
            for k in 0..k_aug {
                ev.j_sig[(ri * d_o + cj) * k_aug + k] *= inv_c;
            }
        }
        if spec.modelmeans {
            let inv_c = 1.0 / c_obs[ri];
            for k in 0..k_aug {
                ev.j_mu[ri * k_aug + k] *= inv_c;
            }
        }
    }
    Some((aug_roles, v_aug_sc, ev))
}

#[inline]
fn quad_sym(j: &[f64], v: &[f64], k: usize) -> f64 {
    (0..k)
        .filter(|&a| j[a] != 0.0)
        .map(|a| j[a] * (0..k).map(|b| v[a * k + b] * j[b]).sum::<f64>())
        .sum()
}

fn estat_residuals(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    match e_cmd.as_str() {
        "sem" => estat_residuals_sem(session, args),
        "factor" | "factormat" | "pca" | "pcamat" => Err(SessionError::not_implemented(format!(
            "estat residuals after {e_cmd} is not implemented"
        ))),
        _ => Err(SessionError::runtime(
            321,
            format!("estat residuals not valid after {e_cmd}"),
        )),
    }
}

/// Pure-Rust `estat residuals` after `sem`, black-box verified against StataNow/SE 19.5 across
/// raw, normalized, and standardized mean & covariance residuals, `normalized`, `standardized`,
/// `sample`, `nm1`, `format()`, observed & latent models, `xconditional`/`noxconditional`,
/// `nomeans`, `noconstant`, constraints, `vce(oim|eim|opg|sbentler|robust|cluster)`, weights,
/// and `method(ml|mlmv)`.
#[allow(clippy::too_many_lines)]
fn estat_residuals_sem(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_args(args);
    if !main_raw.is_empty() {
        return Err(SessionError::runtime(
            101,
            "if/in and varlist not allowed with estat residuals after sem",
        ));
    }

    let (mut show_normalized, mut show_standardized, mut use_sample, mut use_nm1, mut saw_format) =
        (false, false, false, false, false);
    let mut display_fmt = "%9.3f".to_string();
    let set_once = |flag: &mut bool, label: &str| -> Result<(), SessionError> {
        if std::mem::replace(flag, true) {
            return Err(SessionError::runtime(
                198,
                format!("option {label} may not be specified more than once"),
            ));
        }
        Ok(())
    };
    for opt in split_option_tokens(opts_raw) {
        let name = opt.name.as_str();
        if abbrev(name, "normalized", 4) && opt.arg.is_none() {
            set_once(&mut show_normalized, "normalized")?;
        } else if abbrev(name, "standardized", 5) && opt.arg.is_none() {
            set_once(&mut show_standardized, "standardized")?;
        } else if abbrev(name, "sample", 3) && opt.arg.is_none() {
            set_once(&mut use_sample, "sample")?;
        } else if abbrev(name, "nm1", 2) && opt.arg.is_none() {
            set_once(&mut use_nm1, "nm1")?;
        } else if abbrev(name, "format", 3) {
            set_once(&mut saw_format, "format()")?;
            let raw_arg = opt.arg.as_deref().ok_or_else(|| {
                SessionError::runtime(198, "option format() requires parentheses")
            })?;
            let trimmed = raw_arg.trim();
            if !trimmed.is_empty() {
                let mut explicit_pct: Option<String> = None;
                let mut first_var_fmt: Option<String> = None;
                let mut saw_non_pct = false;
                let resolve_var_idx = |tok: &str| -> Result<usize, SessionError> {
                    let ds = session.dataset();
                    if let Some(idx) = ds.variable_index(tok) {
                        return Ok(idx);
                    }
                    let matches: Vec<usize> = ds
                        .variables()
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| v.name.starts_with(tok))
                        .map(|(i, _)| i)
                        .collect();
                    if matches.len() == 1 {
                        Ok(matches[0])
                    } else {
                        Err(SessionError::runtime(
                            111,
                            format!("variable {tok} not found"),
                        ))
                    }
                };
                for tok in trimmed.split_whitespace() {
                    if tok.starts_with('%') {
                        if crate::runtime::expr_ext::parse_display_format(tok).is_none() {
                            return Err(SessionError::runtime(
                                120,
                                format!("invalid %format `{tok}`"),
                            ));
                        }
                        explicit_pct = Some(tok.to_string());
                    } else if tok.contains('?') {
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid format `{tok}`"),
                        ));
                    } else if tok.contains('*') {
                        return Err(SessionError::runtime(
                            111,
                            format!("variable {tok} not found"),
                        ));
                    } else if matches!(tok, "_n" | "_N" | "_pi" | "_cons" | "_rc") {
                        saw_non_pct = true;
                    } else if tok.parse::<f64>().is_ok_and(f64::is_finite) {
                        // Stata accepts finite numeric literals anywhere inside format().
                    } else if let Some(after_minus) = tok.strip_prefix('-') {
                        if after_minus
                            .as_bytes()
                            .first()
                            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                        {
                            return Err(SessionError::runtime(
                                111,
                                format!("variable {tok} not found"),
                            ));
                        }
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid format `{tok}`"),
                        ));
                    } else if tok.contains('-') {
                        let Some((lhs, rhs)) = tok.split_once('-') else {
                            return Err(SessionError::runtime(
                                111,
                                format!("variable {tok} not found"),
                            ));
                        };
                        if !lhs
                            .as_bytes()
                            .first()
                            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                            || rhs.is_empty()
                            || rhs.contains('-')
                        {
                            return Err(SessionError::runtime(
                                198,
                                format!("invalid format `{tok}`"),
                            ));
                        }
                        let i0 = resolve_var_idx(lhs)?;
                        let i1 = resolve_var_idx(rhs)?;
                        let (lo, hi) = if i0 <= i1 { (i0, i1) } else { (i1, i0) };
                        for idx in lo..=hi {
                            let var = &session.dataset().variables()[idx];
                            if !saw_non_pct
                                && first_var_fmt.is_none()
                                && var.storage_type().is_numeric()
                                && crate::runtime::expr_ext::parse_display_format(
                                    &var.display_format,
                                )
                                .is_some()
                            {
                                first_var_fmt = Some(var.display_format.clone());
                            }
                            saw_non_pct = true;
                        }
                    } else if !tok
                        .as_bytes()
                        .first()
                        .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                    {
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid format `{tok}`"),
                        ));
                    } else {
                        let idx = resolve_var_idx(tok)?;
                        let var = &session.dataset().variables()[idx];
                        if !saw_non_pct
                            && first_var_fmt.is_none()
                            && var.storage_type().is_numeric()
                            && crate::runtime::expr_ext::parse_display_format(&var.display_format)
                                .is_some()
                        {
                            first_var_fmt = Some(var.display_format.clone());
                        }
                        saw_non_pct = true;
                    }
                }
                if let Some(pf) = explicit_pct {
                    display_fmt = pf;
                } else if let Some(vf) = first_var_fmt {
                    display_fmt = vf;
                }
            }
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let (
        n_obs,
        n_groups,
        n_missing,
        modelmeans,
        vce_str,
        method_str,
        is_xconditional,
        oyvars,
        lyvars,
        oxvars,
        lxvars,
        b_mat,
        v_mat_opt,
        s_mat_obj,
        means_mat_opt,
    ) = {
        let e = session.e_returns();
        let split_m = |k: &str| -> Vec<String> {
            e.get_macro(k)
                .map(|s| s.split_whitespace().map(str::to_string).collect())
                .unwrap_or_default()
        };
        let get_s = |k: &str| match e.get_scalar(k) {
            Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
            _ => None,
        };
        let b_m = e
            .get_matrix("b")
            .cloned()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
        let s_m = e
            .get_matrix("S")
            .cloned()
            .ok_or_else(|| SessionError::runtime(321, "e(S) not found"))?;
        (
            get_s("N").unwrap_or(f64::NAN),
            get_s("N_groups").unwrap_or(1.0),
            get_s("N_missing").unwrap_or(0.0),
            get_s("modelmeans").unwrap_or(0.0) != 0.0,
            e.get_macro("vce").unwrap_or("oim").to_ascii_lowercase(),
            e.get_macro("method").unwrap_or("ml").to_ascii_lowercase(),
            e.get_macro("xconditional").is_some(),
            split_m("oyvars"),
            split_m("lyvars"),
            split_m("oxvars"),
            split_m("lxvars"),
            b_m,
            e.get_matrix("V").cloned(),
            s_m,
            e.get_matrix("means").cloned(),
        )
    };

    if method_str != "ml" && method_str != "mlmv" {
        return Err(SessionError::not_implemented(format!(
            "estat residuals after sem, method({method_str})"
        )));
    }
    if n_groups > 1.0 {
        return Err(SessionError::not_implemented(
            "estat residuals after multi-group sem",
        ));
    }
    if n_missing > 0.0 {
        return Err(SessionError::runtime(
            322,
            "estat residuals not allowed with missing values",
        ));
    }
    if show_standardized && is_xconditional && vce_str != "oim" {
        return Err(SessionError::runtime(
            322,
            format!("standardized residuals not allowed with xconditional and vce({vce_str})"),
        ));
    }

    let (p_o, p_l, q_o, q_l) = (oyvars.len(), lyvars.len(), oxvars.len(), lxvars.len());
    let (p, q, d_o) = (p_o + p_l, q_o + q_l, p_o + q_o);
    if p_o == 0 || s_mat_obj.rows != d_o || s_mat_obj.cols != d_o {
        return Err(SessionError::runtime(
            321,
            "estat residuals not valid for last sem estimates",
        ));
    }
    let obs_vars: Vec<String> = oyvars.iter().chain(oxvars.iter()).cloned().collect();
    let endog: Vec<String> = oyvars.iter().chain(lyvars.iter()).cloned().collect();
    let exog: Vec<String> = oxvars.iter().chain(lxvars.iter()).cloned().collect();
    let mat_vals = |m: &StataMatrix, nan_fallback: f64| -> Vec<f64> {
        m.values
            .iter()
            .map(|c| match c {
                MatrixCell::Finite(v) if v.is_finite() => *v,
                _ => nan_fallback,
            })
            .collect()
    };
    let s_obs = mat_vals(&s_mat_obj, f64::NAN);
    let m_obs_vec = if modelmeans {
        let mm = means_mat_opt
            .as_ref()
            .filter(|m| m.values.len() == d_o)
            .ok_or_else(|| SessionError::runtime(321, "e(means) not found"))?;
        Some(mat_vals(mm, f64::NAN))
    } else {
        None
    };
    let b_vals = mat_vals(&b_mat, 0.0);
    let k_b = b_vals.len();
    let base_roles = sem_parse_param_roles(&b_mat.col_stripes, &endog, &exog, q_o, is_xconditional);
    let spec = SemMomentSpec {
        p_o,
        q_o,
        p,
        q,
        d_o,
        is_xconditional,
        modelmeans,
        s_obs: &s_obs,
        m_obs: m_obs_vec.as_deref(),
        base_roles: &base_roles,
    };

    let (ev, v_used, k_used) = if show_standardized {
        let v_mat = v_mat_opt
            .as_ref()
            .filter(|v| v.rows == k_b && v.cols == k_b)
            .ok_or_else(|| SessionError::runtime(321, "e(V) not found"))?;
        let v_orig = mat_vals(v_mat, 0.0);
        if is_xconditional
            && q_o > 0
            && let Some((aug_roles, v_aug, ev_aug)) =
                sem_xcond_augmented_vce(&spec, &b_vals, &v_orig, n_obs)
        {
            (ev_aug, v_aug, aug_roles.len())
        } else {
            let ev_plain =
                sem_eval_moments_and_jacobians(&spec, &b_vals, None, None, &base_roles, true)
                    .ok_or_else(|| SessionError::runtime(506, "singular structural matrix"))?;
            (ev_plain, v_orig, k_b)
        }
    } else {
        let ev_plain = sem_eval_moments_and_jacobians(&spec, &b_vals, None, None, &[], false)
            .ok_or_else(|| SessionError::runtime(506, "singular structural matrix"))?;
        (ev_plain, Vec::new(), 0)
    };

    let m_div = if use_nm1 { n_obs - 1.0 } else { n_obs };
    let c_mat = if use_sample { &s_obs } else { &ev.sig_o };
    let div_sqrt = |num: f64, var: f64| {
        if var > 0.0 && var.is_finite() {
            num / var.sqrt()
        } else {
            f64::NAN
        }
    };

    let (mut res_cov, mut nres_cov) = (vec![0.0; d_o * d_o], vec![f64::NAN; d_o * d_o]);
    let mut sres_cov = if show_standardized {
        vec![f64::NAN; d_o * d_o]
    } else {
        Vec::new()
    };
    for ri in 0..d_o {
        for cj in 0..=ri {
            let rc = s_obs[ri * d_o + cj] - ev.sig_o[ri * d_o + cj];
            let var_s = if m_div > 0.0 && m_div.is_finite() {
                (c_mat[ri * d_o + ri] * c_mat[cj * d_o + cj] + c_mat[ri * d_o + cj].powi(2)) / m_div
            } else {
                f64::NAN
            };
            let nrc = div_sqrt(rc, var_s);
            res_cov[ri * d_o + cj] = rc;
            res_cov[cj * d_o + ri] = rc;
            nres_cov[ri * d_o + cj] = nrc;
            nres_cov[cj * d_o + ri] = nrc;
            if show_standardized {
                let vh = if k_used > 0 {
                    quad_sym(
                        &ev.j_sig[(ri * d_o + cj) * k_used..(ri * d_o + cj + 1) * k_used],
                        &v_used,
                        k_used,
                    )
                } else {
                    0.0
                };
                let src = div_sqrt(rc, var_s - vh);
                sres_cov[ri * d_o + cj] = src;
                sres_cov[cj * d_o + ri] = src;
            }
        }
    }

    let (mut res_mean, mut nres_mean, mut sres_mean) = (Vec::new(), Vec::new(), Vec::new());
    if let Some(m_obs) = m_obs_vec.as_deref() {
        (res_mean, nres_mean) = (vec![0.0; d_o], vec![f64::NAN; d_o]);
        if show_standardized {
            sres_mean = vec![f64::NAN; d_o];
        }
        for i in 0..d_o {
            let rm = m_obs[i] - ev.mu_o[i];
            let var_m = if m_div > 0.0 && m_div.is_finite() {
                c_mat[i * d_o + i] / m_div
            } else {
                f64::NAN
            };
            res_mean[i] = rm;
            nres_mean[i] = div_sqrt(rm, var_m);
            if show_standardized {
                let vh = if k_used > 0 {
                    quad_sym(&ev.j_mu[i * k_used..(i + 1) * k_used], &v_used, k_used)
                } else {
                    0.0
                };
                sres_mean[i] = div_sqrt(rm, var_m - vh);
            }
        }
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N_groups", StataScalar::from_f64(n_groups));
    if use_nm1 {
        r.set_macro("nm1", "nm1");
    }
    if use_sample {
        r.set_macro("sample", "sample");
    }
    r.set_matrix(
        "nobs",
        plain_matrix(&names(&["N"]), &names(&["c1"]), &[n_obs]),
    );
    r.set_matrix("res_cov", plain_matrix(&obs_vars, &obs_vars, &res_cov));
    r.set_matrix("nres_cov", plain_matrix(&obs_vars, &obs_vars, &nres_cov));
    if show_standardized {
        r.set_matrix("sres_cov", plain_matrix(&obs_vars, &obs_vars, &sres_cov));
    }
    if modelmeans {
        r.set_matrix(
            "res_mean",
            plain_matrix(&names(&["raw"]), &obs_vars, &res_mean),
        );
        r.set_matrix(
            "nres_mean",
            plain_matrix(&names(&["normalized"]), &obs_vars, &nres_mean),
        );
        if show_standardized {
            r.set_matrix(
                "sres_mean",
                plain_matrix(&names(&["standardized"]), &obs_vars, &sres_mean),
            );
        }
    }

    if session.output_enabled() {
        let fmt_v = |v: f64| {
            let num = if v.is_finite() {
                crate::dataset::StataNum::Finite(v)
            } else {
                crate::dataset::StataNum::Missing(StataMissing::Dot)
            };
            crate::commands::community_helpers::format_cell(num, &display_fmt)
        };
        let hdr: String = obs_vars.iter().map(|v| format!(" {v:>10}")).collect();
        session.write_output_line("");
        session.write_output_line("Residuals of observed variables");
        if modelmeans {
            session.write_output_line("");
            session.write_output_line("  Mean residuals");
            session.write_output_line(&format!("  {:>12} |{hdr}", ""));
            for (show, lbl, vals) in [
                (true, "raw", &res_mean),
                (show_normalized, "normalized", &nres_mean),
                (show_standardized, "standardized", &sres_mean),
            ] {
                if show {
                    let cells: String =
                        vals.iter().map(|&v| format!(" {:>10}", fmt_v(v))).collect();
                    session.write_output_line(&format!("  {lbl:>12} |{cells}"));
                }
            }
        }
        for (show, lbl, vals) in [
            (true, "raw", &res_cov),
            (show_normalized, "normalized", &nres_cov),
            (show_standardized, "standardized", &sres_cov),
        ] {
            if show {
                session.write_output_line("");
                session.write_output_line(&format!("  Covariance residuals ({lbl})"));
                session.write_output_line(&format!("  {:>12} |{hdr}", ""));
                for (i, rname) in obs_vars.iter().enumerate() {
                    let cells: String = (0..=i)
                        .map(|j| format!(" {:>10}", fmt_v(vals[i * d_o + j])))
                        .collect();
                    session.write_output_line(&format!("  {rname:>12} |{cells}"));
                }
            }
        }
    }

    session.set_last_rc(0);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat teffects (after sem)
// ---------------------------------------------------------------------------------------------

/// Moore-Penrose pseudoinverse of a square `n x n` matrix via `faer` SVD (used as fallback when
/// `I - B` in a non-recursive `sem` is singular).
fn sem_pinv(a: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let fa = faer::Mat::<f64>::from_fn(n, n, |i, j| a[i * n + j]);
    let Ok(svd) = rustata_mata::dense::svd(fa.as_ref()) else {
        return vec![0.0; n * n];
    };
    let (fu, fs, fv) = (svd.U(), svd.S().column_vector(), svd.V());
    let s_max = (0..n).map(|k| fs[k].abs()).fold(0.0f64, f64::max);
    let tol = s_max * (n as f64) * 1e-12;
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..n {
                let sk = fs[k];
                if sk > tol {
                    acc += fv[(i, k)] * (1.0 / sk) * fu[(j, k)];
                }
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn estat_teffects(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    match e_cmd.as_str() {
        "sem" => estat_teffects_sem(session, args),
        _ => Err(SessionError::runtime(
            321,
            format!("estat teffects not valid after {e_cmd}"),
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SemEffectSrc {
    Endog(usize),
    Exog(usize),
}

struct SemEffectCol {
    eq: usize,
    src: SemEffectSrc,
    has_dir: bool,
    has_ind: bool,
}

/// Pure-Rust `estat teffects` after `sem`, black-box verified against StataNow/SE 19.5 across
/// direct, indirect, and total effects, exact analytic delta-method VCEs, `standardized`,
/// `compact`, `nodirect`, `noindirect`, `nototal`, `level()`, display format options, observed &
/// latent/2nd-order/MIMIC/non-recursive/singular-`I-B` models, constraints, all VCEs, weights,
/// `method(ml|mlmv)`, and `estimates restore`.
#[allow(clippy::too_many_lines)]
fn estat_teffects_sem(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_args(args);
    if !main_raw.is_empty() {
        return Err(SessionError::runtime(
            101,
            "if/in and varlist not allowed with estat teffects after sem",
        ));
    }

    let (
        mut compact,
        mut standardized,
        mut nodirect,
        mut noindirect,
        mut nototal,
        mut saw_cformat,
        mut saw_pformat,
        mut saw_sformat,
        mut saw_coeflegend,
        mut saw_selegend,
        mut noci,
        mut nopvalues,
        mut saw_lstretch,
        mut saw_nolstretch,
        mut saw_vsquish,
        mut saw_baselevels,
        mut saw_allbaselevels,
        mut saw_nolabel,
        mut saw_empty_level,
        mut saw_cnsreport,
        mut saw_nocnsreport,
        mut saw_fvlabel,
        mut saw_nofvlabel,
        mut saw_empty_fvwrap,
        mut saw_nonempty_fvwrap,
        mut saw_empty_fvwrapon,
        mut saw_nonempty_fvwrapon,
    ) = (
        false, false, false, false, false, false, false, false, false, false, false, false, false,
        false, false, false, false, false, false, false, false, false, false, false, false, false,
        false,
    );
    let mut nonempty_levels = 0usize;
    let mut level = 95.0f64;
    let mut cformat = "%9.0g".to_string();
    let mut pformat = "%5.3f".to_string();
    let mut sformat = "%8.2f".to_string();
    let set_once = |flag: &mut bool, label: &str| -> Result<(), SessionError> {
        if std::mem::replace(flag, true) {
            return Err(SessionError::runtime(
                198,
                format!("option {label} may not be specified more than once"),
            ));
        }
        Ok(())
    };
    let parse_fmt = |flag: &mut bool,
                     opt_arg: Option<&str>,
                     opt_name: &str|
     -> Result<Option<String>, SessionError> {
        let raw = opt_arg.ok_or_else(|| {
            SessionError::runtime(198, format!("option {opt_name}() requires parentheses"))
        })?;
        let trimmed = raw.trim();
        let prev = std::mem::replace(flag, true);
        if trimmed.is_empty() {
            return Ok(None);
        }
        if prev {
            return Err(SessionError::runtime(
                198,
                format!("option {opt_name}() may not be specified more than once"),
            ));
        }
        let ok = matches!(
            crate::runtime::expr_ext::parse_display_format(trimmed),
            Some(fmt) if !matches!(fmt, crate::runtime::expr_ext::DisplayFormat::Str { .. })
        );
        if !ok {
            return Err(SessionError::runtime(
                7,
                format!("invalid {opt_name} `{trimmed}`"),
            ));
        }
        Ok(Some(trimmed.to_string()))
    };

    for opt in
        split_option_tokens(opts_raw.trim_end_matches(|c: char| c == ',' || c.is_whitespace()))
    {
        let name = opt.name.as_str();
        if abbrev(name, "compact", 4) && opt.arg.is_none() {
            set_once(&mut compact, "compact")?;
        } else if abbrev(name, "standardized", 5) && opt.arg.is_none() {
            set_once(&mut standardized, "standardized")?;
        } else if abbrev(name, "nodirect", 5) && opt.arg.is_none() {
            set_once(&mut nodirect, "nodirect")?;
        } else if abbrev(name, "noindirect", 7) && opt.arg.is_none() {
            set_once(&mut noindirect, "noindirect")?;
        } else if abbrev(name, "nototal", 5) && opt.arg.is_none() {
            set_once(&mut nototal, "nototal")?;
        } else if abbrev(name, "level", 1) {
            let raw = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option level() requires parentheses"))?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                saw_empty_level = true;
                level = 95.0;
            } else {
                let unsigned = trimmed.strip_prefix('+').unwrap_or(trimmed);
                if unsigned.is_empty() || !unsigned.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid level({trimmed})"),
                    ));
                }
                let val: f64 = unsigned
                    .parse()
                    .map_err(|_| SessionError::runtime(198, format!("invalid level({trimmed})")))?;
                let too_many_dec = unsigned
                    .split_once('.')
                    .is_some_and(|(_, frac)| frac.len() > 2);
                if !(10.0..=99.99).contains(&val) || too_many_dec {
                    return Err(SessionError::runtime(
                        198,
                        "level() must be between 10 and 99.99 inclusive with at most two decimals",
                    ));
                }
                let is_default_95 = (val - 95.0).abs() < 1e-12;
                if nonempty_levels >= 2
                    || ((saw_empty_level || nonempty_levels >= 1) && !is_default_95)
                {
                    return Err(SessionError::runtime(
                        198,
                        "option level() may not be specified more than once",
                    ));
                }
                nonempty_levels += 1;
                level = val;
            }
        } else if name == "cformat" {
            if let Some(f) = parse_fmt(&mut saw_cformat, opt.arg.as_deref(), "cformat")? {
                cformat = f;
            }
        } else if name == "pformat" {
            if let Some(f) = parse_fmt(&mut saw_pformat, opt.arg.as_deref(), "pformat")? {
                pformat = f;
            }
        } else if name == "sformat" {
            if let Some(f) = parse_fmt(&mut saw_sformat, opt.arg.as_deref(), "sformat")? {
                sformat = f;
            }
        } else if name == "noci" && opt.arg.is_none() {
            set_once(&mut noci, "noci")?;
        } else if abbrev(name, "nopvalues", 4) && opt.arg.is_none() {
            set_once(&mut nopvalues, "nopvalues")?;
        } else if name == "lstretch" && opt.arg.is_none() {
            set_once(&mut saw_lstretch, "lstretch")?;
        } else if name == "nolstretch" && opt.arg.is_none() {
            saw_nolstretch = true;
        } else if (abbrev(name, "noomitted", 6) || abbrev(name, "noemptycells", 7))
            && opt.arg.is_none()
        {
            // Accepted (duplicates allowed in Stata).
        } else if abbrev(name, "coeflegend", 5) && opt.arg.is_none() {
            set_once(&mut saw_coeflegend, "coeflegend")?;
        } else if name == "selegend" && opt.arg.is_none() {
            set_once(&mut saw_selegend, "selegend")?;
        } else if name == "vsquish" && opt.arg.is_none() {
            set_once(&mut saw_vsquish, "vsquish")?;
        } else if abbrev(name, "baselevels", 4) && opt.arg.is_none() {
            set_once(&mut saw_baselevels, "baselevels")?;
        } else if abbrev(name, "allbaselevels", 7) && opt.arg.is_none() {
            set_once(&mut saw_allbaselevels, "allbaselevels")?;
        } else if abbrev(name, "nolabel", 5) && opt.arg.is_none() {
            set_once(&mut saw_nolabel, "nolabel")?;
        } else if abbrev(name, "cnsreport", 4) && opt.arg.is_none() {
            saw_cnsreport = true;
        } else if abbrev(name, "nocnsreport", 6) && opt.arg.is_none() {
            set_once(&mut saw_nocnsreport, "nocnsreport")?;
        } else if abbrev(name, "nofvlabel", 7) && opt.arg.is_none() {
            saw_nofvlabel = true;
        } else if abbrev(name, "fvlabel", 5) && opt.arg.is_none() {
            set_once(&mut saw_fvlabel, "fvlabel")?;
        } else if name == "fvwrap" {
            let raw = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option fvwrap() requires ()"))?
                .trim();
            if raw.is_empty() {
                saw_empty_fvwrap = true;
            } else {
                if saw_empty_fvwrap || saw_nonempty_fvwrap {
                    return Err(SessionError::runtime(
                        198,
                        "option fvwrap() may not be specified more than once",
                    ));
                }
                let unsigned = raw.strip_prefix('+').unwrap_or(raw);
                let ok_int = !unsigned.is_empty()
                    && unsigned.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                    && unsigned
                        .parse::<f64>()
                        .is_ok_and(|v| v.is_finite() && v >= 0.0 && v.fract() == 0.0);
                if !ok_int {
                    return Err(SessionError::runtime(198, format!("invalid fvwrap({raw})")));
                }
                saw_nonempty_fvwrap = true;
            }
        } else if name == "fvwrapon" {
            let raw = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option fvwrapon() requires ()"))?
                .trim();
            if raw.is_empty() {
                saw_empty_fvwrapon = true;
            } else {
                if saw_empty_fvwrapon || saw_nonempty_fvwrapon {
                    return Err(SessionError::runtime(
                        198,
                        "option fvwrapon() may not be specified more than once",
                    ));
                }
                if !(abbrev(raw, "word", 2) || abbrev(raw, "width", 2)) {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid fvwrapon({raw})"),
                    ));
                }
                saw_nonempty_fvwrapon = true;
            }
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if saw_cnsreport && saw_nocnsreport {
        return Err(SessionError::runtime(
            198,
            "options cnsreport and nocnsreport may not be combined",
        ));
    }
    if saw_fvlabel && saw_nofvlabel {
        return Err(SessionError::runtime(
            198,
            "options fvlabel and nofvlabel may not be combined",
        ));
    }
    if noci && nopvalues {
        return Err(SessionError::runtime(
            198,
            "options noci and nopvalues may not be combined",
        ));
    }
    if saw_lstretch && saw_nolstretch {
        return Err(SessionError::runtime(
            198,
            "options lstretch and nolstretch may not be combined",
        ));
    }
    if saw_coeflegend && saw_selegend {
        return Err(SessionError::runtime(
            198,
            "options coeflegend and selegend may not be combined",
        ));
    }
    if standardized && (saw_coeflegend || saw_selegend || noci || nopvalues) {
        return Err(SessionError::runtime(
            198,
            "options standardized and coeflegend/selegend/noci/nopvalues may not be combined",
        ));
    }

    let (
        n_obs,
        n_groups,
        method_str,
        is_xconditional,
        oyvars,
        lyvars,
        oxvars,
        lxvars,
        mvars_opt,
        b_mat,
        v_mat,
        s_mat_opt,
        cns_mat_opt,
    ) = {
        let e = session.e_returns();
        let split_m = |k: &str| -> Vec<String> {
            e.get_macro(k)
                .map(|s| s.split_whitespace().map(str::to_string).collect())
                .unwrap_or_default()
        };
        let get_s = |k: &str| match e.get_scalar(k) {
            Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
            _ => None,
        };
        let b_m = e
            .get_matrix("b")
            .cloned()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
        let v_m = e
            .get_matrix("V")
            .cloned()
            .ok_or_else(|| SessionError::runtime(321, "e(V) not found"))?;
        (
            get_s("N").unwrap_or(f64::NAN),
            get_s("N_groups").unwrap_or(1.0),
            e.get_macro("method").unwrap_or("ml").to_ascii_lowercase(),
            e.get_macro("xconditional").is_some(),
            split_m("oyvars"),
            split_m("lyvars"),
            split_m("oxvars"),
            split_m("lxvars"),
            e.get_macro("mvars")
                .map(|s| s.split_whitespace().map(str::to_string).collect::<Vec<_>>()),
            b_m,
            v_m,
            e.get_matrix("S").cloned(),
            e.get_matrix("Cns").cloned(),
        )
    };

    if method_str != "ml" && method_str != "mlmv" {
        return Err(SessionError::not_implemented(format!(
            "estat teffects after sem, method({method_str})"
        )));
    }
    if n_groups > 1.0 {
        return Err(SessionError::not_implemented(
            "estat teffects after multi-group sem",
        ));
    }
    if nodirect && noindirect && nototal {
        session.r_returns_mut().clear();
        session.set_last_rc(0);
        return Ok(());
    }

    let (p_o, p_l, q_o, q_l) = (oyvars.len(), lyvars.len(), oxvars.len(), lxvars.len());
    let (p, q, d_o) = (p_o + p_l, q_o + q_l, p_o + q_o);
    let endog: Vec<String> = oyvars.iter().chain(lyvars.iter()).cloned().collect();
    let exog: Vec<String> = oxvars.iter().chain(lxvars.iter()).cloned().collect();
    let mat_vals = |m: &StataMatrix| -> Vec<f64> {
        m.values
            .iter()
            .map(|c| match c {
                MatrixCell::Finite(v) if v.is_finite() => *v,
                _ => 0.0,
            })
            .collect()
    };
    let b_vals = mat_vals(&b_mat);
    let k_b = b_vals.len();
    if v_mat.rows != k_b || v_mat.cols != k_b {
        return Err(SessionError::runtime(
            321,
            "estat teffects not valid for last sem estimates",
        ));
    }
    let v_vals = mat_vals(&v_mat);
    let roles = sem_parse_param_roles(&b_mat.col_stripes, &endog, &exog, q_o, is_xconditional);

    let (mut b_sem, mut g_sem, mut psi, mut phi) = (
        vec![0.0; p * p],
        vec![0.0; p * q],
        vec![0.0; p * p],
        vec![0.0; q * q],
    );
    if is_xconditional
        && q_o > 0
        && let Some(s_m) = s_mat_opt.as_ref()
        && s_m.rows == d_o
        && s_m.cols == d_o
    {
        let s_obs = mat_vals(s_m);
        for a in 0..q_o {
            for c in 0..q_o {
                phi[a * q + c] = s_obs[(p_o + a) * d_o + (p_o + c)];
            }
        }
    }
    for (idx, &role_opt) in roles.iter().enumerate() {
        let Some(role) = role_opt else { continue };
        let c = b_vals[idx];
        match role {
            SemParamRole::Beta { eq, src_y } => b_sem[eq * p + src_y] = c,
            SemParamRole::Gamma { eq, src_x } => g_sem[eq * q + src_x] = c,
            SemParamRole::ErrVar { eq } => psi[eq * p + eq] = c,
            SemParamRole::ErrCov { i, j } => {
                psi[i * p + j] = c;
                psi[j * p + i] = c;
            }
            SemParamRole::ExogVar { x } => phi[x * q + x] = c,
            SemParamRole::ExogCov { i, j } => {
                phi[i * q + j] = c;
                phi[j * q + i] = c;
            }
            SemParamRole::Intercept { .. } | SemParamRole::ExogMean { .. } => {}
        }
    }

    // Directed edge presence (`B != 0`, `G != 0`) and reachability closure (exact even with cycles).
    let r1: Vec<bool> = b_sem.iter().map(|&v| v != 0.0).collect();
    let g_edge: Vec<bool> = g_sem.iter().map(|&v| v != 0.0).collect();
    let mut r_plus = r1.clone();
    for m in 0..p {
        for i in 0..p {
            if r_plus[i * p + m] {
                for j in 0..p {
                    if r_plus[m * p + j] {
                        r_plus[i * p + j] = true;
                    }
                }
            }
        }
    }
    let mut r_2plus = vec![false; p * p];
    for i in 0..p {
        for j in 0..p {
            r_2plus[i * p + j] = (0..p).any(|m| r1[i * p + m] && r_plus[m * p + j]);
        }
    }
    let mut ind_yx = vec![false; p * q];
    for i in 0..p {
        for k in 0..q {
            ind_yx[i * q + k] = (0..p).any(|m| r_plus[i * p + m] && g_edge[m * q + k]);
        }
    }

    // Measurement indicator and exact Stata equation ordering: `s[n_ly..] ++ oy_meas ++ s[..n_ly]`,
    // where `s = oy_struct ++ lyvars` and `oy_meas` are observed endogenous measurement indicators.
    // Prefer `e(mvars)` when posted by `sem` (covers `@0`-attached indicators), falling back to
    // the nonzero `B`/`G` graph test otherwise.
    let is_measure: Vec<bool> = if let Some(ref mvars) = mvars_opt {
        endog
            .iter()
            .enumerate()
            .map(|(i, nm)| i < p_o && mvars.iter().any(|m| m == nm))
            .collect()
    } else {
        (0..p)
            .map(|i| {
                i < p_o
                    && (0..p_o).all(|j| !r1[i * p + j])
                    && (0..q_o).all(|k| !g_edge[i * q + k])
                    && ((p_o..p).any(|j| r1[i * p + j]) || (q_o..q).any(|k| g_edge[i * q + k]))
                    && (0..p).all(|r| !r1[r * p + i])
            })
            .collect()
    };
    let (oy_struct, oy_meas): (Vec<usize>, Vec<usize>) = (0..p_o).partition(|&i| !is_measure[i]);
    let s_eqs: Vec<usize> = oy_struct.into_iter().chain(p_o..p).collect();
    let eq_order: Vec<usize> = s_eqs[p_l..]
        .iter()
        .chain(oy_meas.iter())
        .chain(s_eqs[..p_l].iter())
        .copied()
        .collect();

    let mut cols = Vec::new();
    for &eq in &eq_order {
        for j in 0..p {
            if r_plus[eq * p + j] {
                cols.push(SemEffectCol {
                    eq,
                    src: SemEffectSrc::Endog(j),
                    has_dir: r1[eq * p + j],
                    has_ind: r_2plus[eq * p + j],
                });
            }
        }
        for k in 0..q {
            if g_edge[eq * q + k] || ind_yx[eq * q + k] {
                cols.push(SemEffectCol {
                    eq,
                    src: SemEffectSrc::Exog(k),
                    has_dir: g_edge[eq * q + k],
                    has_ind: ind_yx[eq * q + k],
                });
            }
        }
    }
    let k_eff = cols.len();
    if k_eff == 0 {
        session.r_returns_mut().clear();
        session.set_last_rc(0);
        return Ok(());
    }

    // Total & indirect effect matrices: `A^{-1} = (I - B)^{-1}` (falling back to Moore-Penrose
    // pseudoinverse if `I - B` is singular), `T_yy = A^{-1} - I`, `T_yx = A^{-1} G`.
    let i_minus_b: Vec<f64> = (0..p * p)
        .map(|idx| if idx / p == idx % p { 1.0 } else { 0.0 } - b_sem[idx])
        .collect();
    let a_inv = sem_lu_inv_logabsdet(&i_minus_b, p)
        .map(|(inv, _)| inv)
        .unwrap_or_else(|| sem_pinv(&i_minus_b, p));
    let t_yx = if q > 0 {
        matmul(&a_inv, &g_sem, p, p, q)
    } else {
        Vec::new()
    };
    let t_yy: Vec<f64> = (0..p * p)
        .map(|idx| a_inv[idx] - if idx / p == idx % p { 1.0 } else { 0.0 })
        .collect();

    let (mut direct, mut indirect, mut total) =
        (vec![0.0; k_eff], vec![0.0; k_eff], vec![0.0; k_eff]);
    let (mut code_dir, mut code_ind, code_tot) =
        (vec![0.0; k_eff], vec![0.0; k_eff], vec![0.0; k_eff]);
    let mut b_pclass = vec![1.0; k_eff];
    for (c, col) in cols.iter().enumerate() {
        let (d_val, t_val) = match col.src {
            SemEffectSrc::Endog(j) => (b_sem[col.eq * p + j], t_yy[col.eq * p + j]),
            SemEffectSrc::Exog(k) => (g_sem[col.eq * q + k], t_yx[col.eq * q + k]),
        };
        direct[c] = if col.has_dir { d_val } else { 0.0 };
        total[c] = t_val;
        indirect[c] = if col.has_ind { t_val - d_val } else { 0.0 };
        code_dir[c] = if col.has_dir { 0.0 } else { 10.0 };
        code_ind[c] = if col.has_ind { 0.0 } else { 10.0 };
        b_pclass[c] = if is_measure[col.eq] { 2.0 } else { 1.0 };
    }

    // Analytic Jacobians `(k_eff x k_b)` of `(direct, indirect, total)` w.r.t. `e(b)`, and
    // delta-method VCEs `J * e(V) * J'`.
    let (mut j_dir, mut j_ind, mut j_tot) = (
        vec![0.0; k_eff * k_b],
        vec![0.0; k_eff * k_b],
        vec![0.0; k_eff * k_b],
    );
    for (m, &role_opt) in roles.iter().enumerate() {
        match role_opt {
            Some(SemParamRole::Beta {
                eq: e_m,
                src_y: s_m,
            }) => {
                for (c, col) in cols.iter().enumerate() {
                    let dd = if col.has_dir && col.eq == e_m && col.src == SemEffectSrc::Endog(s_m)
                    {
                        1.0
                    } else {
                        0.0
                    };
                    let dt = match col.src {
                        SemEffectSrc::Endog(j) => a_inv[col.eq * p + e_m] * a_inv[s_m * p + j],
                        SemEffectSrc::Exog(k) => a_inv[col.eq * p + e_m] * t_yx[s_m * q + k],
                    };
                    j_dir[c * k_b + m] = dd;
                    j_tot[c * k_b + m] = dt;
                    j_ind[c * k_b + m] = if col.has_ind { dt - dd } else { 0.0 };
                }
            }
            Some(SemParamRole::Gamma {
                eq: e_m,
                src_x: s_m,
            }) => {
                for (c, col) in cols.iter().enumerate() {
                    let dd = if col.has_dir && col.eq == e_m && col.src == SemEffectSrc::Exog(s_m) {
                        1.0
                    } else {
                        0.0
                    };
                    let dt = match col.src {
                        SemEffectSrc::Endog(_) => 0.0,
                        SemEffectSrc::Exog(k) if k == s_m => a_inv[col.eq * p + e_m],
                        SemEffectSrc::Exog(_) => 0.0,
                    };
                    j_dir[c * k_b + m] = dd;
                    j_tot[c * k_b + m] = dt;
                    j_ind[c * k_b + m] = if col.has_ind { dt - dd } else { 0.0 };
                }
            }
            _ => {}
        }
    }
    let delta_vce = |jac: &[f64]| -> Vec<f64> {
        let jv = matmul(jac, &v_vals, k_eff, k_b, k_b);
        let mut out = matmul(&jv, &transpose(jac, k_eff, k_b), k_eff, k_b, k_eff);
        symmetrize(&mut out, k_eff);
        out
    };
    let v_dir = delta_vce(&j_dir);
    let mut v_ind = delta_vce(&j_ind);
    let mut v_tot = delta_vce(&j_tot);
    // Stata zeroes near-zero (`< 1e-13`) diagonal entries (and their full row/col) in
    // `V_indirect` and `V_total` and records them as constrained in `Cns_indirect`/`Cns_total`,
    // while leaving `V_direct` untouched.
    const V_ZERO_TOL: f64 = 1e-13;
    let zero_tiny_v = |vm: &mut [f64], has_flag: &dyn Fn(&SemEffectCol) -> bool| -> Vec<usize> {
        let mut zeroed = Vec::new();
        for c in 0..k_eff {
            let d = vm[c * k_eff + c];
            if !(has_flag(&cols[c]) && d >= V_ZERO_TOL && d.is_finite()) {
                for r in 0..k_eff {
                    vm[c * k_eff + r] = 0.0;
                    vm[r * k_eff + c] = 0.0;
                }
                zeroed.push(c);
            }
        }
        zeroed
    };
    let ind_cns_cols = zero_tiny_v(&mut v_ind, &|c| c.has_ind);
    let tot_cns_cols = zero_tiny_v(&mut v_tot, &|_| true);

    // Optional standardized effects `E * sqrt(Var(src) / Var(tgt))` from model-implied variances.
    let (mut dir_std, mut ind_std, mut tot_std) = (Vec::new(), Vec::new(), Vec::new());
    if standardized {
        let mut inner = psi;
        if q > 0 {
            let gpg = matmul(
                &matmul(&g_sem, &phi, p, q, q),
                &transpose(&g_sem, p, q),
                p,
                q,
                p,
            );
            for (dst, &val) in inner.iter_mut().zip(&gpg) {
                *dst += val;
            }
        }
        let sig_yy = matmul(
            &matmul(&a_inv, &inner, p, p, p),
            &transpose(&a_inv, p, p),
            p,
            p,
            p,
        );
        dir_std.reserve(k_eff);
        ind_std.reserve(k_eff);
        tot_std.reserve(k_eff);
        for (c, col) in cols.iter().enumerate() {
            let vt = sig_yy[col.eq * p + col.eq];
            let vs = match col.src {
                SemEffectSrc::Endog(j) => sig_yy[j * p + j],
                SemEffectSrc::Exog(k) => phi[k * q + k],
            };
            let sc = if vs > 0.0 && vt > 0.0 && vs.is_finite() && vt.is_finite() {
                (vs / vt).sqrt()
            } else {
                0.0
            };
            dir_std.push(direct[c] * sc);
            ind_std.push(indirect[c] * sc);
            tot_std.push(total[c] * sc);
        }
    }

    // Build stripes (`o.` on no-path entries of `direct`/`V_direct` and `indirect`/`V_indirect`)
    // and `Cns_*` matrices for zero-variance (`V[c,c] <= 0`) entries.
    let src_name = |src: SemEffectSrc| -> &str {
        match src {
            SemEffectSrc::Endog(j) => endog[j].as_str(),
            SemEffectSrc::Exog(k) => exog[k].as_str(),
        }
    };
    let base_stripes: Vec<(String, String)> = cols
        .iter()
        .map(|col| (endog[col.eq].clone(), src_name(col.src).to_string()))
        .collect();
    let dir_stripes: Vec<(String, String)> = cols
        .iter()
        .map(|col| {
            let nm = src_name(col.src);
            (
                endog[col.eq].clone(),
                if col.has_dir {
                    nm.to_string()
                } else {
                    format!("o.{nm}")
                },
            )
        })
        .collect();
    let ind_stripes: Vec<(String, String)> = cols
        .iter()
        .map(|col| {
            let nm = src_name(col.src);
            (
                endog[col.eq].clone(),
                if col.has_ind {
                    nm.to_string()
                } else {
                    format!("o.{nm}")
                },
            )
        })
        .collect();
    let r1_row = vec![(String::new(), "r1".to_string())];
    let mk_row = |stripes: &[(String, String)], vals: &[f64]| {
        StataMatrix::new(
            1,
            k_eff,
            r1_row.clone(),
            stripes.to_vec(),
            vals.iter().map(|&v| cell(v)).collect(),
        )
    };
    let mk_v = |stripes: &[(String, String)], vals: &[f64]| {
        StataMatrix::new(
            k_eff,
            k_eff,
            stripes.to_vec(),
            stripes.to_vec(),
            vals.iter().map(|&v| cell(v)).collect(),
        )
    };
    let mk_cns_mat = |entries: &[(usize, f64)]| -> Option<StataMatrix> {
        if entries.is_empty() {
            return None;
        }
        let nr = entries.len();
        let nc = k_eff + 1;
        let mut vals = vec![0.0; nr * nc];
        for (ri, &(c, rhs)) in entries.iter().enumerate() {
            vals[ri * nc + c] = 1.0;
            vals[ri * nc + k_eff] = rhs;
        }
        let r_stripes = (1..=nr).map(|i| (String::new(), format!("r{i}"))).collect();
        let mut c_stripes = base_stripes.clone();
        c_stripes.push(("_Cns".to_string(), "_r".to_string()));
        Some(StataMatrix::new(
            nr,
            nc,
            r_stripes,
            c_stripes,
            vals.iter().map(|&v| cell(v)).collect(),
        ))
    };
    let src_key = |src: SemEffectSrc| -> (bool, usize) {
        match src {
            SemEffectSrc::Endog(j) => (false, j),
            SemEffectSrc::Exog(k) => (true, k),
        }
    };
    let mut dir_cns_entries: Vec<(usize, f64)> = Vec::new();
    if let Some(cns_m) = cns_mat_opt.as_ref()
        && cns_m.cols == k_b + 1
    {
        let cns_vals = mat_vals(cns_m);
        for ri in 0..cns_m.rows {
            let row = &cns_vals[ri * (k_b + 1)..(ri + 1) * (k_b + 1)];
            let nz: Vec<usize> = (0..k_b).filter(|&m| row[m] != 0.0).collect();
            if nz.len() == 1 {
                let m = nz[0];
                let target = match roles[m] {
                    Some(SemParamRole::Beta { eq, src_y }) => {
                        Some((eq, SemEffectSrc::Endog(src_y)))
                    }
                    Some(SemParamRole::Gamma { eq, src_x }) => {
                        Some((eq, SemEffectSrc::Exog(src_x)))
                    }
                    _ => None,
                };
                if let Some((eq, src)) = target
                    && let Some(c) = cols
                        .iter()
                        .position(|col| col.has_dir && col.eq == eq && col.src == src)
                {
                    dir_cns_entries.push((c, row[k_b] / row[m]));
                }
            }
        }
    } else {
        for (c, col) in cols.iter().enumerate() {
            if col.has_dir && !(v_dir[c * k_eff + c] > 0.0 && v_dir[c * k_eff + c].is_finite()) {
                dir_cns_entries.push((c, direct[c]));
            }
        }
    }
    for (c, col) in cols.iter().enumerate() {
        if !col.has_dir {
            dir_cns_entries.push((c, 0.0));
        }
    }
    // Stata orders `Cns_direct` rows by unrotated `(Beta-block, Gamma-block)` ->
    // `(is_exog, eq in 0..p, src_idx)`, and orders `Cns_indirect`/`Cns_total` rows by unrotated
    // `endog` equation order -> `(eq in 0..p, is_exog, src_idx)`.
    dir_cns_entries.sort_by_key(|&(c, _)| {
        let (is_exog, s) = src_key(cols[c].src);
        (is_exog, cols[c].eq, s)
    });
    dir_cns_entries.dedup_by_key(|(c, _)| *c);
    let mut ind_cns_entries: Vec<(usize, f64)> =
        ind_cns_cols.iter().map(|&c| (c, indirect[c])).collect();
    ind_cns_entries.sort_by_key(|&(c, _)| {
        let (is_exog, s) = src_key(cols[c].src);
        (cols[c].eq, is_exog, s)
    });
    let mut tot_cns_entries: Vec<(usize, f64)> =
        tot_cns_cols.iter().map(|&c| (c, total[c])).collect();
    tot_cns_entries.sort_by_key(|&(c, _)| {
        let (is_exog, s) = src_key(cols[c].src);
        (cols[c].eq, is_exog, s)
    });

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N_groups", StataScalar::from_f64(n_groups));
    r.set_matrix(
        "nobs",
        plain_matrix(&names(&["N"]), &names(&["c1"]), &[n_obs]),
    );
    r.set_matrix("b_pclass", mk_row(&base_stripes, &b_pclass));
    r.set_matrix("direct", mk_row(&dir_stripes, &direct));
    r.set_matrix("V_direct", mk_v(&dir_stripes, &v_dir));
    r.set_matrix("code_direct", mk_row(&base_stripes, &code_dir));
    r.set_matrix("indirect", mk_row(&ind_stripes, &indirect));
    r.set_matrix("V_indirect", mk_v(&ind_stripes, &v_ind));
    r.set_matrix("code_indirect", mk_row(&base_stripes, &code_ind));
    r.set_matrix("total", mk_row(&base_stripes, &total));
    r.set_matrix("V_total", mk_v(&base_stripes, &v_tot));
    r.set_matrix("code_total", mk_row(&base_stripes, &code_tot));
    if let Some(m) = mk_cns_mat(&dir_cns_entries) {
        r.set_matrix("Cns_direct", m);
    }
    if let Some(m) = mk_cns_mat(&ind_cns_entries) {
        r.set_matrix("Cns_indirect", m);
    }
    if let Some(m) = mk_cns_mat(&tot_cns_entries) {
        r.set_matrix("Cns_total", m);
    }
    if standardized {
        r.set_matrix("direct_std", mk_row(&base_stripes, &dir_std));
        r.set_matrix("indirect_std", mk_row(&base_stripes, &ind_std));
        r.set_matrix("total_std", mk_row(&base_stripes, &tot_std));
    }

    if session.output_enabled() {
        use statrs::distribution::{ContinuousCDF, Normal};
        let norm = Normal::standard();
        let z_crit = norm.inverse_cdf(0.5 + level / 200.0);
        let fmt_with = |v: f64, fmt: &str| {
            let num = if v.is_finite() {
                crate::dataset::StataNum::Finite(v)
            } else {
                crate::dataset::StataNum::Missing(StataMissing::Dot)
            };
            crate::commands::community_helpers::format_cell(num, fmt)
        };
        let legend_prefix = if saw_coeflegend {
            Some("_b")
        } else if saw_selegend {
            Some("_se")
        } else {
            None
        };
        let blocks = [
            (
                "Direct effects",
                !nodirect,
                direct.as_slice(),
                v_dir.as_slice(),
                code_dir.as_slice(),
                dir_std.as_slice(),
            ),
            (
                "Indirect effects",
                !noindirect,
                indirect.as_slice(),
                v_ind.as_slice(),
                code_ind.as_slice(),
                ind_std.as_slice(),
            ),
            (
                "Total effects",
                !nototal,
                total.as_slice(),
                v_tot.as_slice(),
                code_tot.as_slice(),
                tot_std.as_slice(),
            ),
        ];
        for (title, show, eff, vm, codes, std_v) in blocks {
            if !show {
                continue;
            }
            session.write_output_line("");
            session.write_output_line(title);
            if legend_prefix.is_some() {
                let col_hdr = if saw_selegend {
                    "Std. err."
                } else {
                    "Coefficient"
                };
                session.write_output_line(&format!("  {:>16} | {:>10}  Legend", "", col_hdr));
            } else {
                let mut hdr = format!("  {:>16} | {:>10} {:>10}", "", "Coefficient", "Std. err.");
                if !nopvalues {
                    hdr.push_str(&format!(" {:>8} {:>6}", "z", "P>|z|"));
                }
                if !noci {
                    let ci_hdr = format!("[{level}% conf. interval]");
                    hdr.push_str(&format!(" {:>22}", ci_hdr));
                }
                if standardized {
                    hdr.push_str("  Std. coef.");
                }
                session.write_output_line(&hdr);
            }
            let mut last_eq = "";
            for (c, col) in cols.iter().enumerate() {
                if compact && codes[c] != 0.0 {
                    continue;
                }
                let eq_name = endog[col.eq].as_str();
                if eq_name != last_eq {
                    session.write_output_line(&format!("  {eq_name:<16} |"));
                    last_eq = eq_name;
                }
                let v_nm = src_name(col.src);
                if codes[c] != 0.0 {
                    if saw_selegend {
                        session.write_output_line(&format!(
                            "  {v_nm:>16} | {:>10}  _se[{eq_name}:o.{v_nm}]",
                            "."
                        ));
                    } else {
                        session.write_output_line(&format!("  {v_nm:>16} |  0  (no path)"));
                    }
                    continue;
                }
                let coef = eff[c];
                let se = vm[c * k_eff + c].max(0.0).sqrt();
                if let Some(lp) = legend_prefix {
                    let disp_val = if saw_selegend {
                        if se > 0.0 {
                            fmt_with(se, &cformat)
                        } else {
                            ".".to_string()
                        }
                    } else {
                        fmt_with(coef, &cformat)
                    };
                    session.write_output_line(&format!(
                        "  {v_nm:>16} | {:>10}  {lp}[{eq_name}:{v_nm}]",
                        disp_val
                    ));
                    continue;
                }
                let mut row = format!(
                    "  {v_nm:>16} | {:>10} {:>10}",
                    fmt_with(coef, &cformat),
                    if se > 0.0 {
                        fmt_with(se, &cformat)
                    } else {
                        "(constrained)".to_string()
                    }
                );
                if !nopvalues {
                    if se > 0.0 {
                        let z = coef / se;
                        let p = 2.0 * (1.0 - norm.cdf(z.abs()));
                        row.push_str(&format!(
                            " {:>8} {:>6}",
                            fmt_with(z, &sformat),
                            fmt_with(p, &pformat)
                        ));
                    } else {
                        row.push_str(&format!(" {:>8} {:>6}", ".", "."));
                    }
                }
                if !noci {
                    if se > 0.0 {
                        row.push_str(&format!(
                            " {:>10} {:>10}",
                            fmt_with(coef - z_crit * se, &cformat),
                            fmt_with(coef + z_crit * se, &cformat)
                        ));
                    } else {
                        row.push_str(&format!(" {:>10} {:>10}", ".", "."));
                    }
                }
                if standardized {
                    row.push_str(&format!("  {:>10}", fmt_with(std_v[c], &cformat)));
                }
                session.write_output_line(&row);
            }
        }
    }

    session.set_last_rc(0);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat mindices (after sem)
// ---------------------------------------------------------------------------------------------

fn estat_mindices(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    match e_cmd.as_str() {
        "sem" => estat_mindices_sem(session, args),
        _ => Err(SessionError::runtime(
            321,
            format!("estat mindices not valid after {e_cmd}"),
        )),
    }
}

#[derive(Clone, Copy)]
enum SemMiSource {
    /// Candidate parameter not currently present in `e(b)` (omitted / `@0` slope or cov).
    Omitted(usize),
    /// Candidate parameter present in `e(b)` at index `b_idx`, subject to >=1 `e(Cns)` row.
    Constrained(usize),
}

struct SemMiCandidate {
    role: SemParamRole,
    stripe: (String, String),
    pclass: u8,
    source: SemMiSource,
}

struct SemMiPattern {
    mask: Vec<usize>,
    n_m: f64,
    s_m: Vec<f64>,
    zbar_m: Vec<f64>,
    n_m_info: f64,
    zbar_m_info: Vec<f64>,
}

struct SemMiObs {
    pat_idx: usize,
    vals: Vec<f64>,
    cluster_key: Option<String>,
}

/// Orthonormal basis `T` (row-major `n x d_null`) of `ker(A)` for constraint rows `rows`.
fn sem_constraint_nullspace(rows: &[Vec<f64>], n: usize) -> (Vec<f64>, usize) {
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut norm_rows: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for r in rows {
        let nrm = r.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if nrm > 1e-15 && nrm.is_finite() {
            norm_rows.push(r.iter().map(|&v| v / nrm).collect());
        }
    }
    if norm_rows.is_empty() {
        let mut eye = vec![0.0; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return (eye, n);
    }
    let mut ata = vec![0.0; n * n];
    for r in &norm_rows {
        for i in 0..n {
            if r[i] == 0.0 {
                continue;
            }
            for j in i..n {
                ata[i * n + j] += r[i] * r[j];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            ata[i * n + j] = ata[j * n + i];
        }
    }
    let (vals, vecs) = sym_eigen(&ata, n);
    let max_ev = vals.iter().copied().fold(0.0f64, f64::max);
    let tol = 1e-10 * max_ev.max(1.0);
    let null_cols: Vec<usize> = (0..n).filter(|&j| vals[j].abs() <= tol).collect();
    let d_null = null_cols.len();
    let mut t_mat = vec![0.0; n * d_null];
    for (ci, &eig_j) in null_cols.iter().enumerate() {
        for r in 0..n {
            t_mat[r * d_null + ci] = vecs[r * n + eig_j];
        }
    }
    (t_mat, d_null)
}

/// Orthonormal basis `U` (row-major `n x d_k`) for the orthogonal complement of `span(T_0)`
/// (`n x d_0`) inside `span(T_1)` (`n x d_1`).
fn sem_ortho_complement(
    t0: &[f64],
    d0: usize,
    t1: &[f64],
    d1: usize,
    n: usize,
) -> (Vec<f64>, usize) {
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for c1 in 0..d1 {
        let mut v: Vec<f64> = (0..n).map(|r| t1[r * d1 + c1]).collect();
        for _ in 0..2 {
            for c0 in 0..d0 {
                let dot: f64 = (0..n).map(|r| v[r] * t0[r * d0 + c0]).sum();
                for r in 0..n {
                    v[r] -= dot * t0[r * d0 + c0];
                }
            }
            for prev in &cols {
                let dot: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
                for r in 0..n {
                    v[r] -= dot * prev[r];
                }
            }
        }
        let nrm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm > 1e-7 && nrm.is_finite() {
            for x in &mut v {
                *x /= nrm;
            }
            cols.push(v);
        }
    }
    let dk = cols.len();
    let mut u_mat = vec![0.0; n * dk];
    for (ci, col) in cols.iter().enumerate() {
        for r in 0..n {
            u_mat[r * dk + ci] = col[r];
        }
    }
    (u_mat, dk)
}

fn sem_role_scale(role: Option<SemParamRole>, c_obs: &[f64], p_o: usize, q_o: usize) -> f64 {
    let sc_y = |i: usize| if i < p_o { c_obs[i] } else { 1.0 };
    let sc_x = |a: usize| if a < q_o { c_obs[p_o + a] } else { 1.0 };
    match role {
        Some(SemParamRole::Beta { eq, src_y }) => sc_y(eq) / sc_y(src_y),
        Some(SemParamRole::Gamma { eq, src_x }) => sc_y(eq) / sc_x(src_x),
        Some(SemParamRole::Intercept { eq }) => sc_y(eq),
        Some(SemParamRole::ErrVar { eq }) => sc_y(eq) * sc_y(eq),
        Some(SemParamRole::ErrCov { i, j }) => sc_y(i) * sc_y(j),
        Some(SemParamRole::ExogVar { x }) => sc_x(x) * sc_x(x),
        Some(SemParamRole::ExogCov { i, j }) => sc_x(i) * sc_x(j),
        Some(SemParamRole::ExogMean { x }) => sc_x(x),
        None => 1.0,
    }
}

/// Pure-Rust `estat mindices` after `sem`, black-box verified against StataNow/SE 19.5 across
/// `minchi2(#)`, `showpclass(...)`, all 9 parameter classes (`1..=9`), `Standard:EPC`, analytic
/// cross-term EIM (`oim`, `eim`, `fw`, `iw`), robust & clustered sandwich score tests (`robust`,
/// `cluster`, `pw`), `method(ml)` & missing-data `method(mlmv)`, `xconditional`/`noxconditional`,
/// `nomeans`/`noconstant`, fixed `@val` & equality `@label` (`df >= 1`) constraints via `e(Cns)`,
/// observed & latent CFA/mediation/MIMIC/2nd-order/non-recursive topologies, and `estimates restore`.
#[allow(clippy::too_many_lines)]
fn estat_mindices_sem(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (
        n_obs,
        n_groups,
        n_missing,
        modelmeans,
        vce_str,
        method_str,
        wtype_str,
        wexp_str,
        clustvar_opt,
        is_xconditional,
        oyvars,
        lyvars,
        oxvars,
        lxvars,
        mvars_opt,
        b_mat,
        v_mat,
        s_mat_obj,
        means_mat_opt,
        wsum_opt,
        cns_mat_opt,
    ) = {
        let e = session.e_returns();
        let split_m = |k: &str| -> Vec<String> {
            e.get_macro(k)
                .map(|s| s.split_whitespace().map(str::to_string).collect())
                .unwrap_or_default()
        };
        let get_s = |k: &str| match e.get_scalar(k) {
            Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
            _ => None,
        };
        let b_m = e
            .get_matrix("b")
            .cloned()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
        let v_m = e
            .get_matrix("V")
            .cloned()
            .ok_or_else(|| SessionError::runtime(321, "e(V) not found"))?;
        let s_m = e
            .get_matrix("S")
            .cloned()
            .ok_or_else(|| SessionError::runtime(321, "e(S) not found"))?;
        let wsum_v = e.get_matrix("wsum").and_then(|m| match m.values.first() {
            Some(MatrixCell::Finite(v)) if v.is_finite() && *v > 0.0 => Some(*v),
            _ => None,
        });
        (
            get_s("N").unwrap_or(f64::NAN),
            get_s("N_groups").unwrap_or(1.0),
            get_s("N_missing").unwrap_or(0.0),
            get_s("modelmeans").unwrap_or(0.0) != 0.0,
            e.get_macro("vce").unwrap_or("oim").to_ascii_lowercase(),
            e.get_macro("method").unwrap_or("ml").to_ascii_lowercase(),
            e.get_macro("wtype")
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase(),
            e.get_macro("wexp").unwrap_or("").trim().to_string(),
            e.get_macro("clustvar")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            e.get_macro("xconditional").is_some(),
            split_m("oyvars"),
            split_m("lyvars"),
            split_m("oxvars"),
            split_m("lxvars"),
            e.get_macro("mvars")
                .map(|s| s.split_whitespace().map(str::to_string).collect::<Vec<_>>()),
            b_m,
            v_m,
            s_m,
            e.get_matrix("means").cloned(),
            wsum_v,
            e.get_matrix("Cns").cloned(),
        )
    };

    // Stata 19.5 validates estimation context (`method`, `N_groups`, `vce`, stored matrices,
    // and live dataset/esample presence when required) BEFORE parsing varlist/options.
    if method_str != "ml" && method_str != "mlmv" {
        return Err(SessionError::not_implemented(format!(
            "estat mindices after sem, method({method_str})"
        )));
    }
    if n_groups > 1.0 {
        return Err(SessionError::not_implemented(
            "estat mindices after multi-group sem",
        ));
    }
    if matches!(vce_str.as_str(), "opg" | "sbentler") {
        return Err(SessionError::runtime(
            322,
            format!("estat mindices not allowed with vce({vce_str})"),
        ));
    }
    let is_robust = matches!(vce_str.as_str(), "robust" | "cluster");
    let is_cluster = vce_str == "cluster";
    let mlmv_has_missing = method_str == "mlmv" && n_missing > 0.0;

    let (p_o, p_l, q_o, q_l) = (oyvars.len(), lyvars.len(), oxvars.len(), lxvars.len());
    let (p, q, d_o) = (p_o + p_l, q_o + q_l, p_o + q_o);
    if p_o == 0 || s_mat_obj.rows != d_o || s_mat_obj.cols != d_o {
        return Err(SessionError::runtime(
            321,
            "estat mindices not valid for last sem estimates",
        ));
    }
    let obs_vars: Vec<String> = oyvars.iter().chain(oxvars.iter()).cloned().collect();
    let endog: Vec<String> = oyvars.iter().chain(lyvars.iter()).cloned().collect();
    let exog: Vec<String> = oxvars.iter().chain(lxvars.iter()).cloned().collect();
    let mat_vals = |m: &StataMatrix| -> Vec<f64> {
        m.values
            .iter()
            .map(|c| match c {
                MatrixCell::Finite(v) if v.is_finite() => *v,
                _ => 0.0,
            })
            .collect()
    };
    let s_obs = mat_vals(&s_mat_obj);
    let m_obs_vec = if modelmeans {
        let mm = means_mat_opt
            .as_ref()
            .filter(|m| m.values.len() == d_o)
            .ok_or_else(|| SessionError::runtime(321, "e(means) not found"))?;
        Some(mat_vals(mm))
    } else {
        None
    };
    let b_vals = mat_vals(&b_mat);
    let v_vals = mat_vals(&v_mat);
    let k_b = b_vals.len();
    if v_mat.rows != k_b || v_mat.cols != k_b {
        return Err(SessionError::runtime(
            321,
            "estat mindices not valid for last sem estimates",
        ));
    }

    // Dataset/esample presence check (returns r(111) before option parsing when dataset is needed).
    let live_esample: Option<Vec<bool>> = if is_robust || mlmv_has_missing {
        session.materialize_deferred_esample();
        let n_ds = session.dataset().n_obs();
        let esample_vec: Vec<bool> = match session.e_sample() {
            Some(live) if live.len() == n_ds => live.to_vec(),
            _ => match session.active_estimation() {
                Some(est) if est.esample.len() == n_ds => est.esample.clone(),
                _ => {
                    return Err(SessionError::runtime(
                        111,
                        "estimation sample not available in current dataset",
                    ));
                }
            },
        };
        for vn in &obs_vars {
            if session.dataset().variable(vn).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {vn} not found"),
                ));
            }
        }
        if is_cluster {
            let cv = clustvar_opt
                .as_deref()
                .ok_or_else(|| SessionError::runtime(111, "cluster variable not found"))?;
            if session.dataset().variable(cv).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {cv} not found"),
                ));
            }
        }
        Some(esample_vec)
    } else {
        None
    };

    let (main_raw, opts_raw) = split_args(args);
    if !main_raw.is_empty() {
        return Err(SessionError::runtime(
            101,
            "if/in and varlist not allowed with estat mindices after sem",
        ));
    }
    let opts_clean = opts_raw.trim_end_matches(|c: char| c == ',' || c.is_whitespace());
    let has_top_level_comma = {
        let mut depth = 0usize;
        let mut found = false;
        for ch in opts_clean.chars() {
            match ch {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    found = true;
                    break;
                }
                _ => {}
            }
        }
        found
    };
    if has_top_level_comma {
        return Err(SessionError::runtime(
            198,
            "invalid comma in estat mindices options",
        ));
    }

    const DEFAULT_MINCHI2: f64 = 3.841_458_820_694_124;
    let mut minchi2 = DEFAULT_MINCHI2;
    let mut saw_minchi2 = false;
    let mut saw_showpclass = false;
    let mut showpclass_none = false;
    let mut show_class = [true; 10]; // 1..=9

    for opt in split_option_tokens(opts_clean) {
        let name = opt.name.as_str();
        if abbrev(name, "minchi2", 3) {
            if std::mem::replace(&mut saw_minchi2, true) {
                return Err(SessionError::runtime(
                    198,
                    "option minchi2() may not be specified more than once",
                ));
            }
            let raw = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option minchi2() requires ()"))?
                .trim();
            if raw.is_empty() {
                minchi2 = DEFAULT_MINCHI2;
            } else {
                let parse_nonneg_elem = |tok: &str| -> Result<f64, SessionError> {
                    if tok == "."
                        || (tok.len() == 2
                            && tok.starts_with('.')
                            && tok.as_bytes()[1].is_ascii_lowercase())
                    {
                        return Err(SessionError::runtime(
                            127,
                            "minchi2() missing value not allowed",
                        ));
                    }
                    let v: f64 = tok.parse().map_err(|_| {
                        SessionError::runtime(121, format!("invalid numlist in minchi2({raw})"))
                    })?;
                    if !v.is_finite() {
                        return Err(SessionError::runtime(
                            121,
                            format!("invalid numlist in minchi2({raw})"),
                        ));
                    }
                    if v < 0.0 {
                        return Err(SessionError::runtime(125, "minchi2() must be nonnegative"));
                    }
                    Ok(v)
                };
                let mut first_val: Option<f64> = None;
                let mut count = 0usize;
                for piece in raw
                    .split(|c: char| c.is_whitespace() || c == ',')
                    .filter(|s| !s.is_empty())
                {
                    if let Some((a_str, b_str)) = piece.split_once('/') {
                        if a_str.is_empty() || b_str.is_empty() || b_str.contains('/') {
                            return Err(SessionError::runtime(
                                121,
                                format!("invalid numlist in minchi2({raw})"),
                            ));
                        }
                        let a = parse_nonneg_elem(a_str)?;
                        let b = parse_nonneg_elem(b_str)?;
                        if first_val.is_none() {
                            first_val = Some(a);
                        }
                        count += if (a - b).abs() < 1e-12 { 1 } else { 2 };
                    } else {
                        let v = parse_nonneg_elem(piece)?;
                        if first_val.is_none() {
                            first_val = Some(v);
                        }
                        count += 1;
                    }
                }
                if count == 0 {
                    minchi2 = DEFAULT_MINCHI2;
                } else if count > 1 {
                    return Err(SessionError::runtime(
                        123,
                        "invalid numlist has too many elements",
                    ));
                } else {
                    minchi2 = first_val.unwrap_or(DEFAULT_MINCHI2);
                }
            }
        } else if abbrev(name, "showpclass", 5) {
            if std::mem::replace(&mut saw_showpclass, true) {
                return Err(SessionError::runtime(
                    198,
                    "option showpclass() may not be specified more than once",
                ));
            }
            let raw = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option showpclass() requires ()"))?
                .trim();
            if raw.is_empty() {
                show_class = [true; 10];
            } else {
                show_class = [false; 10];
                let toks: Vec<&str> = raw.split_whitespace().collect();
                let mut seen_all = false;
                let mut seen_none = false;
                let mut seen_cls = [false; 10];
                for &tok in &toks {
                    if tok == "all" {
                        if std::mem::replace(&mut seen_all, true) {
                            return Err(SessionError::runtime(
                                198,
                                "duplicate pclass `all` in showpclass()",
                            ));
                        }
                        show_class = [true; 10];
                    } else if tok == "none" {
                        if std::mem::replace(&mut seen_none, true) {
                            return Err(SessionError::runtime(
                                198,
                                "duplicate pclass `none` in showpclass()",
                            ));
                        }
                    } else {
                        let cls_idx = if abbrev(tok, "scoef", 4) {
                            Some(1)
                        } else if abbrev(tok, "mcoef", 4) {
                            Some(2)
                        } else if abbrev(tok, "scons", 4) {
                            Some(3)
                        } else if abbrev(tok, "mcons", 4) {
                            Some(4)
                        } else if abbrev(tok, "serrvar", 4) {
                            Some(5)
                        } else if abbrev(tok, "merrvar", 4) {
                            Some(6)
                        } else if abbrev(tok, "smerrcov", 4) {
                            Some(7)
                        } else if abbrev(tok, "meanex", 4) {
                            Some(8)
                        } else if abbrev(tok, "covex", 3) {
                            Some(9)
                        } else {
                            None
                        };
                        let Some(ci) = cls_idx else {
                            return Err(SessionError::runtime(
                                198,
                                format!("invalid pclass `{tok}` in showpclass()"),
                            ));
                        };
                        if std::mem::replace(&mut seen_cls[ci], true) {
                            return Err(SessionError::runtime(
                                198,
                                format!("duplicate pclass `{tok}` in showpclass()"),
                            ));
                        }
                        show_class[ci] = true;
                    }
                }
                if seen_none {
                    if toks.len() > 1 {
                        return Err(SessionError::runtime(
                            198,
                            "showpclass(none) may not be combined with other classes",
                        ));
                    }
                    showpclass_none = true;
                }
            }
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let base_roles = sem_parse_param_roles(&b_mat.col_stripes, &endog, &exog, q_o, is_xconditional);
    let spec_raw = SemMomentSpec {
        p_o,
        q_o,
        p,
        q,
        d_o,
        is_xconditional,
        modelmeans,
        s_obs: &s_obs,
        m_obs: m_obs_vec.as_deref(),
        base_roles: &base_roles,
    };
    let ev_raw = sem_eval_moments_and_jacobians(&spec_raw, &b_vals, None, None, &[], false)
        .ok_or_else(|| SessionError::runtime(506, "singular structural matrix"))?;

    // Unit-variance rescaling so information matrix inversion & identification thresholds are
    // strictly invariant across extreme/mixed variable scales (`1e-5` .. `1e+5`).
    let c_obs: Vec<f64> = (0..d_o)
        .map(|i| {
            let sd = s_obs[i * d_o + i].sqrt();
            if sd > 0.0 && sd.is_finite() {
                1.0 / sd
            } else {
                1.0
            }
        })
        .collect();
    let s_sc: Vec<f64> = (0..d_o * d_o)
        .map(|idx| s_obs[idx] * c_obs[idx / d_o] * c_obs[idx % d_o])
        .collect();
    let m_sc: Option<Vec<f64>> = m_obs_vec
        .as_deref()
        .map(|m| (0..d_o).map(|i| m[i] * c_obs[i]).collect());
    let b_sc: Vec<f64> = b_vals
        .iter()
        .enumerate()
        .map(|(k, &v)| v * sem_role_scale(base_roles[k], &c_obs, p_o, q_o))
        .collect();

    // Collect observation patterns (and per-observation records if robust/cluster) in rescaled units.
    // On the complete-data OIM/EIM fast path, Stata scales the log-likelihood, score, and
    // information matrix by `e(wsum)` (equals `e(N)` for unweighted & `[fw]`, and `sum(iw)` for
    // `[iw]` even when `e(N) = N_raw`), while `r(nobs)` always posts `e(N)`.
    let (patterns, obs_records): (Vec<SemMiPattern>, Vec<SemMiObs>) =
        if !is_robust && !mlmv_has_missing {
            let full_mask: Vec<usize> = (0..d_o).collect();
            let zbar_m = m_sc.clone().unwrap_or_else(|| vec![0.0; d_o]);
            let w_total = wsum_opt.unwrap_or(n_obs);
            (
                vec![SemMiPattern {
                    mask: full_mask,
                    n_m: w_total,
                    s_m: s_sc.clone(),
                    zbar_m: zbar_m.clone(),
                    n_m_info: w_total,
                    zbar_m_info: zbar_m,
                }],
                Vec::new(),
            )
        } else {
            let esample_vec = live_esample.expect("validated above");
            // Weighted MLMV: read row weights for `fw`/`iw`/`pw` (`pweight` & robust `fweight` use
            // unweighted scores/per-obs sandwiches with weighted pattern EIM, verified to 1e-17).
            let read_row_weights =
                mlmv_has_missing && matches!(wtype_str.as_str(), "fweight" | "iweight" | "pweight");
            let w_ast = if read_row_weights {
                let rhs = wexp_str.strip_prefix('=').unwrap_or(&wexp_str).trim();
                Some(crate::runtime::expr::parse_expr(rhs)?)
            } else {
                None
            };

            type PatRow = (Vec<f64>, f64, Option<String>);
            let mut pat_rows: std::collections::BTreeMap<Vec<usize>, Vec<PatRow>> =
                std::collections::BTreeMap::new();
            let mut total_rows = 0usize;
            for (r_idx, &in_s) in esample_vec.iter().enumerate() {
                if !in_s {
                    continue;
                }
                let mut mask = Vec::with_capacity(d_o);
                let mut vals = Vec::with_capacity(d_o);
                for (j, vn) in obs_vars.iter().enumerate() {
                    if let Some(crate::dataset::StataNum::Finite(v)) = session
                        .dataset()
                        .variable(vn)
                        .and_then(|var| var.data().get_num(r_idx))
                    {
                        mask.push(j);
                        vals.push(v * c_obs[j]);
                    }
                }
                if mlmv_has_missing {
                    if mask.is_empty() {
                        continue;
                    }
                } else if mask.len() != d_o {
                    continue;
                }
                let w_i = if let Some(ref ast) = w_ast {
                    match crate::runtime::expr::eval_expr(ast, session, Some(r_idx))? {
                        crate::dataset::StataValue::Numeric(crate::dataset::StataNum::Finite(
                            w,
                        )) if w.is_finite() && w > 0.0 => w,
                        _ => continue,
                    }
                } else {
                    1.0
                };
                let ckey = if is_cluster {
                    let cv = clustvar_opt.as_deref().unwrap_or("");
                    let cell_v = session
                        .dataset()
                        .variable(cv)
                        .and_then(|var| var.data().get(r_idx));
                    let k = match cell_v {
                        Some(crate::dataset::StataValue::Numeric(
                            crate::dataset::StataNum::Finite(x),
                        )) => format!("N:{:016x}", if x == 0.0 { 0.0 } else { x }.to_bits()),
                        Some(crate::dataset::StataValue::Str(s)) => format!("S:{s}"),
                        Some(crate::dataset::StataValue::StrBytes(b)) => {
                            format!("S:{}", crate::byte_text::bytes_to_text(&b))
                        }
                        Some(crate::dataset::StataValue::StrL(l)) => {
                            format!("S:{}", crate::byte_text::bytes_to_text(l.as_bytes()))
                        }
                        _ => continue,
                    };
                    Some(k)
                } else {
                    None
                };
                pat_rows.entry(mask).or_default().push((vals, w_i, ckey));
                total_rows += 1;
            }
            if total_rows == 0 {
                return Err(SessionError::runtime(
                    111,
                    "no valid observations in estimation sample",
                ));
            }
            let mut pats = Vec::with_capacity(pat_rows.len());
            let mut obs_recs = if is_robust {
                Vec::with_capacity(total_rows)
            } else {
                Vec::new()
            };
            for (pat_idx, (mask, rows)) in pat_rows.into_iter().enumerate() {
                let dm = mask.len();
                let w_for_score = |w: f64| if is_robust { 1.0 } else { w };
                let n_m: f64 = rows.iter().map(|(_, w, _)| w_for_score(*w)).sum();
                let n_m_info: f64 = rows.iter().map(|(_, w, _)| *w).sum();
                let mut zbar_m = vec![0.0; dm];
                let mut zbar_m_info = vec![0.0; dm];
                for (vals, w, _) in &rows {
                    let ws = w_for_score(*w);
                    for a in 0..dm {
                        zbar_m[a] += ws * vals[a];
                        zbar_m_info[a] += w * vals[a];
                    }
                }
                for a in 0..dm {
                    zbar_m[a] /= n_m;
                    zbar_m_info[a] /= n_m_info;
                }
                let mut s_m = vec![0.0; dm * dm];
                for (vals, w, _) in &rows {
                    let ws = w_for_score(*w);
                    for a in 0..dm {
                        let da = vals[a] - zbar_m[a];
                        for b in 0..=a {
                            s_m[a * dm + b] += ws * da * (vals[b] - zbar_m[b]);
                        }
                    }
                }
                for a in 0..dm {
                    for b in 0..=a {
                        let v = s_m[a * dm + b] / n_m;
                        s_m[a * dm + b] = v;
                        s_m[b * dm + a] = v;
                    }
                }
                if is_robust {
                    for (vals, _, ckey) in rows {
                        obs_recs.push(SemMiObs {
                            pat_idx,
                            vals,
                            cluster_key: ckey,
                        });
                    }
                }
                pats.push(SemMiPattern {
                    mask,
                    n_m,
                    s_m,
                    zbar_m,
                    n_m_info,
                    zbar_m_info,
                });
            }
            (pats, obs_recs)
        };

    // Extract linear constraint rows `C_sc` (`nr x k_b`) in rescaled coordinates alongside
    // scale-invariant involvement masks from raw `e(Cns)` (so extreme `1e-7`/`1e+7` variable
    // scales never drop a constraint row via `raw_c / sc` underflow).
    let mut cns_rows_sc: Vec<Vec<f64>> = Vec::new();
    let mut cns_involves: Vec<Vec<bool>> = Vec::new();
    let mut is_b_constrained = vec![false; k_b];
    if let Some(cns_m) = cns_mat_opt.as_ref()
        && cns_m.cols == k_b + 1
    {
        let cvals = mat_vals(cns_m);
        for r in 0..cns_m.rows {
            let mut row = vec![0.0; k_b];
            let mut inv_mask = vec![false; k_b];
            let mut any_nz = false;
            for j in 0..k_b {
                let raw_c = cvals[r * (k_b + 1) + j];
                if raw_c.abs() > 1e-12 {
                    is_b_constrained[j] = true;
                    inv_mask[j] = true;
                    any_nz = true;
                    let sc = sem_role_scale(base_roles[j], &c_obs, p_o, q_o);
                    row[j] = raw_c / sc;
                }
            }
            if any_nz {
                cns_rows_sc.push(row);
                cns_involves.push(inv_mask);
            }
        }
    } else {
        // Fallback if `e(Cns)` was not stored: zero-variance diagonal entries are treated as fixed.
        for j in 0..k_b {
            let vd = v_vals[j * k_b + j];
            if !(vd > 0.0 && vd.is_finite()) {
                is_b_constrained[j] = true;
                let mut row = vec![0.0; k_b];
                row[j] = 1.0;
                let mut inv_mask = vec![false; k_b];
                inv_mask[j] = true;
                cns_rows_sc.push(row);
                cns_involves.push(inv_mask);
            }
        }
    }

    // Measurement-variable classification (`is_measure`), preferring `e(mvars)` when present.
    let is_measure: Vec<bool> = if let Some(ref mvars) = mvars_opt {
        endog
            .iter()
            .enumerate()
            .map(|(i, nm)| i < p_o && mvars.iter().any(|m| m == nm))
            .collect()
    } else {
        let mut r1 = vec![false; p * p];
        let mut g_edge = vec![false; p * q];
        for (idx, &role_opt) in base_roles.iter().enumerate() {
            if b_vals[idx] == 0.0 {
                continue;
            }
            match role_opt {
                Some(SemParamRole::Beta { eq, src_y }) => r1[eq * p + src_y] = true,
                Some(SemParamRole::Gamma { eq, src_x }) => g_edge[eq * q + src_x] = true,
                _ => {}
            }
        }
        (0..p)
            .map(|i| {
                i < p_o
                    && (0..p_o).all(|j| !r1[i * p + j])
                    && (0..q_o).all(|k| !g_edge[i * q + k])
                    && ((p_o..p).any(|j| r1[i * p + j]) || (q_o..q).any(|k| g_edge[i * q + k]))
                    && (0..p).all(|r| !r1[r * p + i])
            })
            .collect()
    };
    let (oy_struct, oy_meas): (Vec<usize>, Vec<usize>) = (0..p_o).partition(|&i| !is_measure[i]);
    let has_structural = !oy_struct.is_empty() || p_l > 0;

    // Map existing `e(b)` roles -> index in `0..k_b`.
    let mut role_to_b: std::collections::HashMap<SemParamRole, usize> =
        std::collections::HashMap::with_capacity(k_b);
    for (idx, &role_opt) in base_roles.iter().enumerate() {
        if let Some(r) = role_opt {
            role_to_b.insert(r.canonical(), idx);
        }
    }

    // Enumerate candidate parameters in exact StataNow/SE 19.5 row order.
    let mut all_roles: Vec<Option<SemParamRole>> = base_roles.clone();
    let mut candidates: Vec<SemMiCandidate> = Vec::new();
    let mut push_cand = |role: SemParamRole, stripe: (String, String), pclass: u8| {
        if !show_class[pclass as usize] {
            return;
        }
        let canon = role.canonical();
        if let Some(&b_idx) = role_to_b.get(&canon) {
            if is_b_constrained[b_idx] {
                candidates.push(SemMiCandidate {
                    role: canon,
                    stripe,
                    pclass,
                    source: SemMiSource::Constrained(b_idx),
                });
            }
        } else {
            let c_idx = all_roles.len();
            all_roles.push(Some(canon));
            candidates.push(SemMiCandidate {
                role: canon,
                stripe,
                pclass,
                source: SemMiSource::Omitted(c_idx),
            });
        }
    };

    // 1. Structural equations (`oy_struct ++ lyvars`).
    for &eq in oy_struct.iter().chain((p_o..p).collect::<Vec<_>>().iter()) {
        for src_y in 0..p {
            if src_y != eq {
                push_cand(
                    SemParamRole::Beta { eq, src_y },
                    (endog[eq].clone(), endog[src_y].clone()),
                    1,
                );
            }
        }
        for (src_x, x_nm) in exog.iter().enumerate() {
            push_cand(
                SemParamRole::Gamma { eq, src_x },
                (endog[eq].clone(), x_nm.clone()),
                1,
            );
        }
        if modelmeans {
            push_cand(
                SemParamRole::Intercept { eq },
                (endog[eq].clone(), "_cons".to_string()),
                3,
            );
        }
    }
    // 2. Measurement equations (`oy_meas`).
    for &eq in &oy_meas {
        if has_structural {
            for src_y in 0..p {
                if src_y != eq {
                    push_cand(
                        SemParamRole::Beta { eq, src_y },
                        (endog[eq].clone(), endog[src_y].clone()),
                        2,
                    );
                }
            }
            for (src_x, x_nm) in exog.iter().enumerate() {
                push_cand(
                    SemParamRole::Gamma { eq, src_x },
                    (endog[eq].clone(), x_nm.clone()),
                    2,
                );
            }
        } else {
            // Pure CFA / measurement model: only latent exogenous cross-loadings.
            for (src_x, x_nm) in exog.iter().enumerate().skip(q_o) {
                push_cand(
                    SemParamRole::Gamma { eq, src_x },
                    (endog[eq].clone(), x_nm.clone()),
                    2,
                );
            }
        }
        if modelmeans {
            push_cand(
                SemParamRole::Intercept { eq },
                (endog[eq].clone(), "_cons".to_string()),
                4,
            );
        }
    }
    // 3. Exogenous means (`modelmeans` only).
    if modelmeans {
        for (x, x_nm) in exog.iter().enumerate() {
            if is_xconditional && x < q_o {
                continue;
            }
            push_cand(
                SemParamRole::ExogMean { x },
                ("/".to_string(), format!("mean({x_nm})")),
                8,
            );
        }
    }
    // 4. Error variances.
    for (eq, y_nm) in endog.iter().enumerate() {
        let pc = if is_measure[eq] { 6 } else { 5 };
        push_cand(
            SemParamRole::ErrVar { eq },
            ("/".to_string(), format!("var(e.{y_nm})")),
            pc,
        );
    }
    // 5. Exogenous variances.
    for (x, x_nm) in exog.iter().enumerate() {
        if is_xconditional && x < q_o {
            continue;
        }
        push_cand(
            SemParamRole::ExogVar { x },
            ("/".to_string(), format!("var({x_nm})")),
            9,
        );
    }
    // 6. Error covariances (`0 <= i < j < p`).
    for i in 0..p {
        for j in (i + 1)..p {
            let pc = match (is_measure[i], is_measure[j]) {
                (false, false) => 5,
                (true, true) => 6,
                _ => 7,
            };
            push_cand(
                SemParamRole::ErrCov { i, j },
                (
                    "/".to_string(),
                    format!("cov(e.{},e.{})", endog[i], endog[j]),
                ),
                pc,
            );
        }
    }
    // 7. Exogenous covariances (`0 <= a < b < q`).
    for a in 0..q {
        for b in (a + 1)..q {
            if is_xconditional && a < q_o && b < q_o {
                continue;
            }
            push_cand(
                SemParamRole::ExogCov { i: a, j: b },
                ("/".to_string(), format!("cov({},{})", exog[a], exog[b])),
                9,
            );
        }
    }

    // Tangent-space basis `T_0` (`k_b x d_0`) of the current constrained model.
    // Check `d0 == 0` (`r(3200)`) and `showpclass(none)` (`r(9801)`) BEFORE the
    // `candidates.is_empty()` fast return so all-fixed models and `showpclass(none)` always
    // raise their exact StataNow/SE 19.5 return codes.
    let (t0, d0) = sem_constraint_nullspace(&cns_rows_sc, k_b);
    if d0 == 0 {
        return Err(SessionError::runtime(3200, "conformability error"));
    }
    if showpclass_none {
        return Err(SessionError::runtime(
            9801,
            "showpclass(none) leaves nothing to display",
        ));
    }

    if candidates.is_empty() {
        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("N_groups", StataScalar::from_f64(n_groups));
        r.set_matrix(
            "nobs",
            plain_matrix(&names(&["N"]), &names(&["c1"]), &[n_obs]),
        );
        if session.output_enabled() {
            session.write_output_line("(no modification indices to report)");
        }
        session.set_last_rc(0);
        return Ok(());
    }

    // Evaluate model-implied moments & analytic Jacobians for all `k_all` parameters once.
    let spec_sc = SemMomentSpec {
        s_obs: &s_sc,
        m_obs: m_sc.as_deref(),
        ..spec_raw
    };
    let ev_sc = sem_eval_moments_and_jacobians(&spec_sc, &b_sc, None, None, &all_roles, true)
        .ok_or_else(|| SessionError::runtime(506, "singular structural matrix"))?;

    let k_all = all_roles.len();
    let mut g_all = vec![0.0; k_all];
    let mut i_all = vec![0.0; k_all * k_all];

    // Precompute per-pattern inverses for fast robust per-observation scoring as well.
    let mut pat_sig_inv: Vec<Vec<f64>> = Vec::with_capacity(patterns.len());
    let mut pat_mu_m: Vec<Vec<f64>> = Vec::with_capacity(patterns.len());
    let mut pat_tr_sinv_ds: Vec<Vec<f64>> = Vec::with_capacity(patterns.len());
    let mut pat_ds_all: Vec<Vec<Vec<f64>>> = Vec::with_capacity(patterns.len());
    let mut pat_dm_all: Vec<Vec<Vec<f64>>> = Vec::with_capacity(patterns.len());

    for pat in &patterns {
        let dm = pat.mask.len();
        let mut sig_m = vec![0.0; dm * dm];
        let mut mu_m = vec![0.0; dm];
        for a in 0..dm {
            let oa = pat.mask[a];
            mu_m[a] = if modelmeans { ev_sc.mu_o[oa] } else { 0.0 };
            for b in 0..dm {
                sig_m[a * dm + b] = ev_sc.sig_o[oa * d_o + pat.mask[b]];
            }
        }
        let sinv = invert_sym(&sig_m, dm)
            .ok_or_else(|| SessionError::runtime(506, "singular implied covariance matrix"))?;
        let d_m: Vec<f64> = if modelmeans {
            (0..dm).map(|a| pat.zbar_m[a] - mu_m[a]).collect()
        } else {
            vec![0.0; dm]
        };
        let u_m: Vec<f64> = (0..dm)
            .map(|a| (0..dm).map(|b| sinv[a * dm + b] * d_m[b]).sum())
            .collect();
        let u_m_info: Vec<f64> = if modelmeans {
            (0..dm)
                .map(|a| {
                    (0..dm)
                        .map(|b| sinv[a * dm + b] * (pat.zbar_m_info[b] - mu_m[b]))
                        .sum()
                })
                .collect()
        } else {
            vec![0.0; dm]
        };
        let diff_m: Vec<f64> = (0..dm * dm)
            .map(|idx| pat.s_m[idx] + d_m[idx / dm] * d_m[idx % dm] - sig_m[idx])
            .collect();
        let w_m = matmul(&matmul(&sinv, &diff_m, dm, dm, dm), &sinv, dm, dm, dm);

        // Extract per-parameter pattern slices `dS_k`, `dM_k`, `A_k = Sinv * dS_k`, `B_k = Sinv * dM_k`,
        // and `C_k = dS_k * u_m` once per pattern for fast O(k_all^2 * dm^2) EIM accumulation.
        let mut ds_list: Vec<Vec<f64>> = Vec::with_capacity(k_all);
        let mut dm_list: Vec<Vec<f64>> = Vec::with_capacity(k_all);
        let mut a_list: Vec<Vec<f64>> = Vec::with_capacity(k_all);
        let mut b_list: Vec<Vec<f64>> = Vec::with_capacity(k_all);
        let mut c_list: Vec<Vec<f64>> = Vec::with_capacity(k_all);
        let mut tr_list: Vec<f64> = Vec::with_capacity(k_all);

        for (k, g_slot) in g_all.iter_mut().enumerate() {
            let mut dsk = vec![0.0; dm * dm];
            let mut any_ds = false;
            for a in 0..dm {
                let oa = pat.mask[a];
                for b in 0..=a {
                    let ob = pat.mask[b];
                    let val = ev_sc.j_sig[(oa * d_o + ob) * k_all + k];
                    if val != 0.0 {
                        dsk[a * dm + b] = val;
                        dsk[b * dm + a] = val;
                        any_ds = true;
                    }
                }
            }
            let mut dmk = vec![0.0; dm];
            let mut any_dm = false;
            if modelmeans {
                for (a, dst) in dmk.iter_mut().enumerate() {
                    let val = ev_sc.j_mu[pat.mask[a] * k_all + k];
                    if val != 0.0 {
                        *dst = val;
                        any_dm = true;
                    }
                }
            }
            let mut sc_k = 0.0;
            if any_ds {
                for a in 0..dm {
                    sc_k += 0.5 * pat.n_m * w_m[a * dm + a] * dsk[a * dm + a];
                    for b in 0..a {
                        sc_k += pat.n_m * w_m[a * dm + b] * dsk[a * dm + b];
                    }
                }
            }
            if any_dm {
                for a in 0..dm {
                    sc_k += pat.n_m * u_m[a] * dmk[a];
                }
            }
            *g_slot += sc_k;

            let ak = if any_ds {
                matmul(&sinv, &dsk, dm, dm, dm)
            } else {
                Vec::new()
            };
            let tr_k = if any_ds {
                (0..dm).map(|a| ak[a * dm + a]).sum::<f64>()
            } else {
                0.0
            };
            let bk: Vec<f64> = if any_dm {
                (0..dm)
                    .map(|a| (0..dm).map(|b| sinv[a * dm + b] * dmk[b]).sum())
                    .collect()
            } else {
                Vec::new()
            };
            let ck: Vec<f64> = if any_ds && modelmeans {
                (0..dm)
                    .map(|a| (0..dm).map(|b| dsk[a * dm + b] * u_m_info[b]).sum())
                    .collect()
            } else {
                Vec::new()
            };
            ds_list.push(dsk);
            dm_list.push(dmk);
            a_list.push(ak);
            b_list.push(bk);
            c_list.push(ck);
            tr_list.push(tr_k);
        }

        let nm = pat.n_m_info;
        for i in 0..k_all {
            let ai = &a_list[i];
            let bi = &b_list[i];
            let ci = &c_list[i];
            let dmi = &dm_list[i];
            for j in i..k_all {
                let mut val = 0.0;
                if !ai.is_empty() && !a_list[j].is_empty() {
                    let aj = &a_list[j];
                    let mut tr_aa = 0.0;
                    for r in 0..dm {
                        for c in 0..dm {
                            tr_aa += ai[r * dm + c] * aj[c * dm + r];
                        }
                    }
                    val += 0.5 * nm * tr_aa;
                }
                if !bi.is_empty() && !b_list[j].is_empty() {
                    let bj = &b_list[j];
                    let dot_m: f64 = (0..dm).map(|a| dmi[a] * bj[a]).sum();
                    val += nm * dot_m;
                }
                if modelmeans {
                    if !bi.is_empty() && !c_list[j].is_empty() {
                        let cj = &c_list[j];
                        val += nm * (0..dm).map(|a| bi[a] * cj[a]).sum::<f64>();
                    }
                    if !b_list[j].is_empty() && !ci.is_empty() {
                        let bj = &b_list[j];
                        val += nm * (0..dm).map(|a| bj[a] * ci[a]).sum::<f64>();
                    }
                }
                if val != 0.0 {
                    i_all[i * k_all + j] += val;
                    if i != j {
                        i_all[j * k_all + i] += val;
                    }
                }
            }
        }

        if is_robust {
            pat_sig_inv.push(sinv);
            pat_mu_m.push(mu_m);
            pat_tr_sinv_ds.push(tr_list);
            pat_ds_all.push(ds_list);
            pat_dm_all.push(dm_list);
        }
    }

    // Build per-unit score matrix `s_units` (`n_units x k_all`) for robust / cluster VCEs.
    let (s_units, n_units): (Vec<f64>, usize) = if is_robust {
        let mut cluster_map: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut units: Vec<Vec<f64>> = if is_cluster {
            Vec::new()
        } else {
            vec![vec![0.0; k_all]; obs_records.len()]
        };
        for (obs_i, rec) in obs_records.iter().enumerate() {
            let p_idx = rec.pat_idx;
            let dm = patterns[p_idx].mask.len();
            let sinv = &pat_sig_inv[p_idx];
            let mu_m = &pat_mu_m[p_idx];
            let tr_list = &pat_tr_sinv_ds[p_idx];
            let ds_list = &pat_ds_all[p_idx];
            let dm_list = &pat_dm_all[p_idx];
            let d_vec: Vec<f64> = if modelmeans {
                (0..dm).map(|a| rec.vals[a] - mu_m[a]).collect()
            } else {
                (0..dm)
                    .map(|a| rec.vals[a] - patterns[p_idx].zbar_m[a])
                    .collect()
            };
            let r_vec: Vec<f64> = (0..dm)
                .map(|a| (0..dm).map(|b| sinv[a * dm + b] * d_vec[b]).sum())
                .collect();
            let u_idx = if is_cluster {
                let key = rec.cluster_key.as_deref().unwrap_or("").to_string();
                if let Some(&idx) = cluster_map.get(&key) {
                    idx
                } else {
                    let idx = units.len();
                    cluster_map.insert(key, idx);
                    units.push(vec![0.0; k_all]);
                    idx
                }
            } else {
                obs_i
            };
            let dst = &mut units[u_idx];
            for k in 0..k_all {
                let dsk = &ds_list[k];
                let mut quad = 0.0;
                for a in 0..dm {
                    let ra = r_vec[a];
                    quad += ra * ra * dsk[a * dm + a];
                    for b in 0..a {
                        quad += 2.0 * ra * r_vec[b] * dsk[a * dm + b];
                    }
                }
                let mut s_ik = 0.5 * (quad - tr_list[k]);
                if modelmeans {
                    let dmk = &dm_list[k];
                    for a in 0..dm {
                        s_ik += r_vec[a] * dmk[a];
                    }
                }
                dst[k] += s_ik;
            }
        }
        let nu = units.len();
        if nu < 2 {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        let mut flat = Vec::with_capacity(nu * k_all);
        for row in units {
            flat.extend(row);
        }
        (flat, nu)
    } else {
        (Vec::new(), 0)
    };

    // Constrained model information inverse `I_00^{-1}` in tangent coordinates `T_0`.
    let mut i_bb = vec![0.0; k_b * k_b];
    for a in 0..k_b {
        for b in 0..k_b {
            i_bb[a * k_b + b] = i_all[a * k_all + b];
        }
    }
    let i_00_inv = if d0 > 0 {
        let it0 = matmul(&i_bb, &t0, k_b, k_b, d0);
        let mut i_00 = matmul(&transpose(&t0, k_b, d0), &it0, d0, k_b, d0);
        symmetrize(&mut i_00, d0);
        sym_invsym_pivoted(&i_00, d0).0
    } else {
        Vec::new()
    };
    let s_0: Vec<f64> = if is_robust && d0 > 0 {
        let mut out = vec![0.0; n_units * d0];
        for u in 0..n_units {
            let su = &s_units[u * k_all..u * k_all + k_b];
            for j in 0..d0 {
                let mut acc = 0.0;
                for a in 0..k_b {
                    acc += su[a] * t0[a * d0 + j];
                }
                out[u * d0 + j] = acc;
            }
        }
        out
    } else {
        Vec::new()
    };

    let rob_dof_scale = if is_robust {
        (n_units as f64) / ((n_units - 1) as f64)
    } else {
        1.0
    };

    // Evaluate each candidate parameter.
    let mut kept_stripes: Vec<(String, String)> = Vec::new();
    let mut kept_pclass: Vec<f64> = Vec::new();
    let mut kept_vals: Vec<f64> = Vec::new();

    for cand in &candidates {
        let eval_opt: Option<(f64, usize, f64)> = match cand.source {
            SemMiSource::Omitted(c_idx) => {
                let i_cc = i_all[c_idx * k_all + c_idx];
                if !i_cc.is_finite() || i_cc.abs() <= 1e-12 {
                    None
                } else {
                    let mut i_c0 = vec![0.0; d0];
                    for j in 0..d0 {
                        let mut acc = 0.0;
                        for a in 0..k_b {
                            acc += i_all[c_idx * k_all + a] * t0[a * d0 + j];
                        }
                        i_c0[j] = acc;
                    }
                    let mut w_vec = vec![0.0; d0];
                    for j in 0..d0 {
                        let mut acc = 0.0;
                        for a in 0..d0 {
                            acc += i_00_inv[j * d0 + a] * i_c0[a];
                        }
                        w_vec[j] = acc;
                    }
                    let h = i_cc - i_c0.iter().zip(&w_vec).map(|(a, b)| a * b).sum::<f64>();
                    let tol = 1e-8 * i_cc.abs().max(1e-12);
                    let identified = if is_robust {
                        h.is_finite() && h.abs() > tol
                    } else {
                        h.is_finite() && h > tol
                    };
                    if !identified {
                        None
                    } else {
                        let s_c = g_all[c_idx];
                        let epc_sc = s_c / h;
                        let mi = if is_robust {
                            let mut s_tilde = 0.0;
                            let mut ss = 0.0;
                            for u in 0..n_units {
                                let proj: f64 = (0..d0).map(|j| w_vec[j] * s_0[u * d0 + j]).sum();
                                let st = s_units[u * k_all + c_idx] - proj;
                                s_tilde += st;
                                ss += st * st;
                            }
                            let v_rob = rob_dof_scale * ss;
                            if v_rob > 1e-15 && v_rob.is_finite() {
                                (s_tilde * s_tilde) / v_rob
                            } else {
                                f64::NAN
                            }
                        } else {
                            (s_c * s_c) / h
                        };
                        (mi.is_finite() && epc_sc.is_finite()).then_some((mi, 1, epc_sc))
                    }
                }
            }
            SemMiSource::Constrained(b_idx) => {
                let keep_rows: Vec<Vec<f64>> = cns_rows_sc
                    .iter()
                    .zip(&cns_involves)
                    .filter(|(_, mask)| !mask[b_idx])
                    .map(|(r, _)| r.clone())
                    .collect();
                let (t1, d1) = sem_constraint_nullspace(&keep_rows, k_b);
                let (u_mat, dk) = sem_ortho_complement(&t0, d0, &t1, d1, k_b);
                if dk == 0 {
                    None
                } else {
                    let ut = transpose(&u_mat, k_b, dk);
                    let i_bu = matmul(&i_bb, &u_mat, k_b, k_b, dk);
                    let mut i_uu = matmul(&ut, &i_bu, dk, k_b, dk);
                    symmetrize(&mut i_uu, dk);
                    let i_u0 = if d0 > 0 {
                        matmul(&transpose(&i_bu, k_b, dk), &t0, dk, k_b, d0)
                    } else {
                        Vec::new()
                    };
                    let w_mat = if d0 > 0 {
                        matmul(&i_u0, &i_00_inv, dk, d0, d0)
                    } else {
                        Vec::new()
                    };
                    let mut s_k = i_uu.clone();
                    if d0 > 0 {
                        let sub = matmul(&w_mat, &transpose(&i_u0, dk, d0), dk, d0, dk);
                        for (dst, &v) in s_k.iter_mut().zip(&sub) {
                            *dst -= v;
                        }
                    }
                    symmetrize(&mut s_k, dk);
                    let g_u: Vec<f64> = (0..dk)
                        .map(|r| (0..k_b).map(|a| u_mat[a * dk + r] * g_all[a]).sum())
                        .collect();
                    let max_iuu = (0..dk)
                        .map(|i| i_uu[i * dk + i].abs())
                        .fold(0.0f64, f64::max);
                    let tol = 1e-8 * max_iuu.max(1e-12);
                    let inv_res: Option<(Vec<f64>, usize)> = if dk == 1 {
                        let h = s_k[0];
                        let ok = if is_robust {
                            max_iuu > 1e-12 && h.is_finite() && h.abs() > tol
                        } else {
                            max_iuu > 1e-12 && h.is_finite() && h > tol
                        };
                        ok.then(|| (vec![1.0 / h], 1))
                    } else if max_iuu <= 1e-12 {
                        None
                    } else {
                        let (vals, vecs) = sym_eigen(&s_k, dk);
                        let mut inv_m = vec![0.0; dk * dk];
                        let mut rk = 0usize;
                        for j in 0..dk {
                            let ev = vals[j];
                            let ok = if is_robust {
                                ev.is_finite() && ev.abs() > tol
                            } else {
                                ev.is_finite() && ev > tol
                            };
                            if ok {
                                rk += 1;
                                for r in 0..dk {
                                    for c in 0..dk {
                                        inv_m[r * dk + c] +=
                                            vecs[r * dk + j] * vecs[c * dk + j] / ev;
                                    }
                                }
                            }
                        }
                        (rk > 0).then_some((inv_m, rk))
                    };
                    if let Some((sk_inv, df_eff)) = inv_res {
                        let delta_u: Vec<f64> = (0..dk)
                            .map(|r| (0..dk).map(|c| sk_inv[r * dk + c] * g_u[c]).sum())
                            .collect();
                        // Full step in `b_sc`: `(U_k - T_0 * W_mat') * delta_u`, take entry `b_idx`.
                        let mut epc_sc: f64 =
                            (0..dk).map(|c| u_mat[b_idx * dk + c] * delta_u[c]).sum();
                        if d0 > 0 {
                            for j in 0..d0 {
                                let t0_bj = t0[b_idx * d0 + j];
                                if t0_bj != 0.0 {
                                    let wd: f64 =
                                        (0..dk).map(|c| w_mat[c * d0 + j] * delta_u[c]).sum();
                                    epc_sc -= t0_bj * wd;
                                }
                            }
                        }
                        let mi = if is_robust {
                            let mut s_tilde = vec![0.0; dk];
                            let mut v_rob = vec![0.0; dk * dk];
                            for u in 0..n_units {
                                let su = &s_units[u * k_all..u * k_all + k_b];
                                let mut st = vec![0.0; dk];
                                for r in 0..dk {
                                    let mut val: f64 =
                                        (0..k_b).map(|a| u_mat[a * dk + r] * su[a]).sum();
                                    if d0 > 0 {
                                        for j in 0..d0 {
                                            val -= w_mat[r * d0 + j] * s_0[u * d0 + j];
                                        }
                                    }
                                    st[r] = val;
                                    s_tilde[r] += val;
                                }
                                for r in 0..dk {
                                    for c in 0..=r {
                                        v_rob[r * dk + c] += st[r] * st[c];
                                    }
                                }
                            }
                            for r in 0..dk {
                                for c in 0..=r {
                                    let v = rob_dof_scale * v_rob[r * dk + c];
                                    v_rob[r * dk + c] = v;
                                    v_rob[c * dk + r] = v;
                                }
                            }
                            if let Some(vr_inv) = invert_sym(&v_rob, dk) {
                                quad_sym(&s_tilde, &vr_inv, dk)
                            } else {
                                let (vr_inv, rk_r) = sym_invsym_pivoted(&v_rob, dk);
                                if rk_r > 0 {
                                    quad_sym(&s_tilde, &vr_inv, dk)
                                } else {
                                    f64::NAN
                                }
                            }
                        } else {
                            g_u.iter().zip(&delta_u).map(|(a, b)| a * b).sum()
                        };
                        (mi.is_finite() && epc_sc.is_finite()).then_some((mi, df_eff, epc_sc))
                    } else {
                        None
                    }
                }
            }
        };

        let Some((mi_raw, df, epc_sc)) = eval_opt else {
            continue;
        };
        let mi = if mi_raw > -1e-12 && mi_raw < 0.0 {
            0.0
        } else {
            mi_raw
        };
        if !mi.is_finite() || mi < minchi2 {
            continue;
        }
        let epc = epc_sc / sem_role_scale(Some(cand.role), &c_obs, p_o, q_o);
        if !epc.is_finite() {
            continue;
        }
        let p_mi = chi2_tail(df as f64, mi.max(0.0));
        let std_epc = match cand.role {
            SemParamRole::Beta { eq, src_y } => {
                let vt = ev_raw.sig_yy[eq * p + eq];
                let vs = ev_raw.sig_yy[src_y * p + src_y];
                if vt > 0.0 && vs >= 0.0 && vt.is_finite() && vs.is_finite() {
                    epc * (vs / vt).sqrt()
                } else {
                    f64::NAN
                }
            }
            SemParamRole::Gamma { eq, src_x } => {
                let vt = ev_raw.sig_yy[eq * p + eq];
                let vs = ev_raw.phi[src_x * q + src_x];
                if vt > 0.0 && vs >= 0.0 && vt.is_finite() && vs.is_finite() {
                    epc * (vs / vt).sqrt()
                } else {
                    f64::NAN
                }
            }
            SemParamRole::Intercept { eq } => {
                let vt = ev_raw.sig_yy[eq * p + eq];
                if vt > 0.0 && vt.is_finite() {
                    epc / vt.sqrt()
                } else {
                    f64::NAN
                }
            }
            SemParamRole::ExogMean { x } => {
                let vx = ev_raw.phi[x * q + x];
                if vx > 0.0 && vx.is_finite() {
                    epc / vx.sqrt()
                } else {
                    f64::NAN
                }
            }
            SemParamRole::ErrVar { eq } => {
                let vt = ev_raw.sig_yy[eq * p + eq];
                if vt > 0.0 && vt.is_finite() {
                    epc / vt
                } else {
                    f64::NAN
                }
            }
            SemParamRole::ExogVar { x } => {
                let vx = ev_raw.phi[x * q + x];
                if vx > 0.0 && vx.is_finite() {
                    epc / vx
                } else {
                    f64::NAN
                }
            }
            SemParamRole::ErrCov { i, j } => {
                let vi = ev_raw.psi[i * p + i];
                let vj = ev_raw.psi[j * p + j];
                if vi > 0.0 && vj > 0.0 && vi.is_finite() && vj.is_finite() {
                    epc / (vi * vj).sqrt()
                } else {
                    f64::NAN
                }
            }
            SemParamRole::ExogCov { i, j } => {
                let vi = ev_raw.phi[i * q + i];
                let vj = ev_raw.phi[j * q + j];
                if vi > 0.0 && vj > 0.0 && vi.is_finite() && vj.is_finite() {
                    epc / (vi * vj).sqrt()
                } else {
                    f64::NAN
                }
            }
        };

        kept_stripes.push(cand.stripe.clone());
        kept_pclass.push(cand.pclass as f64);
        kept_vals.extend_from_slice(&[mi, df as f64, p_mi, epc, std_epc]);
    }

    let k_out = kept_stripes.len();
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N_groups", StataScalar::from_f64(n_groups));
    r.set_matrix(
        "nobs",
        plain_matrix(&names(&["N"]), &names(&["c1"]), &[n_obs]),
    );
    if k_out > 0 {
        let col_stripes = vec![
            (String::new(), "MI".to_string()),
            (String::new(), "df".to_string()),
            (String::new(), "P>MI".to_string()),
            (String::new(), "EPC".to_string()),
            ("Standard".to_string(), "EPC".to_string()),
        ];
        r.set_matrix(
            "mindices",
            StataMatrix::new(
                k_out,
                5,
                kept_stripes.clone(),
                col_stripes,
                kept_vals.iter().map(|&v| cell(v)).collect(),
            ),
        );
        r.set_matrix(
            "mindices_pclass",
            StataMatrix::new(
                1,
                k_out,
                vec![(String::new(), "r1".to_string())],
                kept_stripes.clone(),
                kept_pclass.iter().map(|&v| cell(v)).collect(),
            ),
        );
    }

    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line("Modification indices");
        if k_out == 0 {
            session.write_output_line("(no modification indices to report)");
        } else {
            session.write_output_line(&format!(
                "  {:>24} | {:>9} {:>3} {:>6} {:>11} {:>11}",
                "", "MI", "df", "P>MI", "EPC", "Standard EPC"
            ));
            let fmt_opt = |v: f64, w: usize, p: usize| {
                if v.is_finite() {
                    format!("{v:>w$.p$}")
                } else {
                    format!("{:>w$}", ".")
                }
            };
            for (idx, (eq, nm)) in kept_stripes.iter().enumerate() {
                let lbl = if eq == "/" {
                    nm.clone()
                } else {
                    format!("{eq} <- {nm}")
                };
                let base = idx * 5;
                session.write_output_line(&format!(
                    "  {:>24} | {} {:>3.0} {} {} {}",
                    lbl,
                    fmt_opt(kept_vals[base], 9, 3),
                    kept_vals[base + 1],
                    fmt_opt(kept_vals[base + 2], 6, 2),
                    fmt_opt(kept_vals[base + 3], 11, 7),
                    fmt_opt(kept_vals[base + 4], 11, 7),
                ));
            }
        }
    }

    session.set_last_rc(0);
    Ok(())
}

/// `estat gof` after `poisson`.  Like Stata, the deviance comes from the stored log likelihood and
/// the outcome, and only the Pearson statistic from the fitted values of the data in memory.
fn estat_gof_poisson(session: &mut StataSession, pearson_opt: bool) -> Result<(), SessionError> {
    session.materialize_deferred_esample();
    let model = session
        .active_estimation()
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let design = &model.design;
    let depvar = &model.depvar;
    materialize_ts_columns(session, std::slice::from_ref(depvar))?;
    let offset_spec: Option<(String, bool)> = session
        .e_returns()
        .get_macro("offset")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| {
            if let Some(inner) = raw.strip_prefix("ln(").and_then(|s| s.strip_suffix(')')) {
                (inner.trim().to_string(), true)
            } else {
                (raw.to_string(), false)
            }
        });
    let wtype = session
        .e_returns()
        .get_macro("wtype")
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let w_ast: Option<crate::runtime::expr::Expr> =
        if matches!(wtype.as_str(), "fweight" | "pweight" | "iweight") {
            let wexp = session
                .e_returns()
                .get_macro("wexp")
                .unwrap_or("")
                .trim()
                .trim_start_matches('=')
                .trim();
            if wexp.is_empty() {
                None
            } else {
                Some(crate::runtime::expr::parse_expr(wexp)?)
            }
        } else if !wtype.is_empty() {
            return Err(SessionError::runtime(
                101,
                format!("{wtype} not allowed with estat gof"),
            ));
        } else {
            None
        };
    // Black-box: no row left is no error here, but the deviance is missing.
    let live_esample = sample_mask(session, 2000).unwrap_or_default();
    let offset_var = offset_spec.as_ref().map(|(name, _)| name);
    for name in std::iter::once(depvar).chain(offset_var) {
        if session.dataset().variable(name).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {name} not found"),
            ));
        }
    }
    // Errors of the model's variables, also when no row is left. `regexs()` stays as it is.
    if session.dataset().n_obs() > 0 {
        design.evaluate_xb(session.dataset(), 0, &model.b, UnseenLevelPolicy::Zero)?;
    }
    let parts = design.columns.iter().flat_map(|column| &column.components);
    for part in parts.filter(|_| session.dataset().n_obs() == 0) {
        if let FittedComponent::Continuous { var, .. } | FittedComponent::FactorLevel { var, .. } =
            part
            && let Some(name) = var.rsplit('.').next()
            && session.dataset().variable(name).is_none()
        {
            let message = format!("variable {name} not found");
            return Err(SessionError::runtime(111, message));
        }
    }
    let type_mismatch = || SessionError::runtime(109, "type mismatch");
    let outcome = session.dataset().variable(depvar);
    if outcome.is_some_and(|var| var.storage_type().is_string()) {
        return Err(type_mismatch());
    }
    if let (Some(ast), false) = (&w_ast, live_esample.contains(&true)) {
        let row = (session.dataset().n_obs() > 0).then_some(0);
        let captures = session.last_regex_captures();
        let value = crate::runtime::expr::eval_expr(ast, session, row);
        session.set_last_regex_captures(captures);
        value?.as_num().map_err(|_| type_mismatch())?;
    }
    let missing = || SessionError::runtime(301, "last estimates not found");
    let stored = |name| e_scalar(session, name).ok_or_else(missing);
    let df = (stored("N")? - stored("df_m")? - 1.0).max(0.0);
    let ll = stored("ll")?;
    let mut dev = if live_esample.is_empty() {
        f64::NAN
    } else {
        -2.0 * ll
    };
    let mut pearson = 0.0_f64;
    for (r, &in_s) in live_esample.iter().enumerate() {
        if !in_s {
            continue;
        }
        let w = match &w_ast {
            Some(ast) => match crate::runtime::expr::eval_expr(ast, session, Some(r))? {
                crate::dataset::StataValue::Numeric(crate::dataset::StataNum::Finite(v))
                    if v > 0.0 =>
                {
                    v
                }
                crate::dataset::StataValue::Numeric(_) => continue,
                _ => return Err(type_mismatch()),
            },
            None => 1.0,
        };
        let Some(yv) = numeric_at(session, depvar, r) else {
            continue;
        };
        let y_log_y = if yv > 0.0 { yv * yv.ln() } else { 0.0 };
        dev += 2.0 * w * (y_log_y - yv - statrs::function::gamma::ln_gamma(yv + 1.0));
        let off = match &offset_spec {
            Some((ov, is_log)) => match numeric_at(session, ov, r) {
                Some(v) if !*is_log || v > 0.0 => {
                    if *is_log {
                        v.ln()
                    } else {
                        v
                    }
                }
                _ => continue,
            },
            None => 0.0,
        };
        let Some(xb) =
            design.evaluate_xb(session.dataset(), r, &model.b, UnseenLevelPolicy::Zero)?
        else {
            continue;
        };
        let eta = xb + off;
        let mu = eta.exp();
        if mu > 0.0 && mu.is_finite() {
            pearson += w * (yv - mu) * (yv - mu) / mu;
        }
    }
    let p_d = if df > 0.0 {
        chi2_tail(df, dev)
    } else {
        f64::NAN
    };
    let p_p = if df > 0.0 {
        chi2_tail(df, pearson)
    } else {
        f64::NAN
    };
    if session.output_enabled() {
        session.write_output_line("");
        if pearson_opt {
            session.write_output_line(&format!(
                "         Pearson goodness-of-fit = {:>10.5}",
                pearson
            ));
            session.write_output_line(&format!(
                "               Prob > chi2({df:.0}) = {}",
                show(p_p, "%10.4f")
            ));
        } else {
            session.write_output_line(&format!(
                "        Deviance goodness-of-fit = {}",
                show(dev, "%10.5f")
            ));
            session.write_output_line(&format!(
                "               Prob > chi2({df:.0}) = {}",
                show(p_d, "%10.4f")
            ));
            session.write_output_line("");
            session.write_output_line(&format!(
                "         Pearson goodness-of-fit = {:>10.5}",
                pearson
            ));
            session.write_output_line(&format!(
                "               Prob > chi2({df:.0}) = {}",
                show(p_p, "%10.4f")
            ));
        }
    }
    let r = session.r_returns_mut();
    r.clear();
    if pearson_opt {
        r.set_scalar("chi2", StataScalar::from_f64(pearson));
        r.set_scalar("df", StataScalar::from_f64(df));
        r.set_scalar("p", StataScalar::from_f64(p_p));
    } else {
        r.set_scalar("df", StataScalar::from_f64(df));
        r.set_scalar("chi2_d", StataScalar::from_f64(dev));
        r.set_scalar("p_d", StataScalar::from_f64(p_d));
        r.set_scalar("chi2_p", StataScalar::from_f64(pearson));
        r.set_scalar("p_p", StataScalar::from_f64(p_p));
    }
    Ok(())
}

/// One period and the keys of [`DeclaredSeries`] of the rows of a sample that is one series.
fn sample_keys(
    data: &StataDataset,
    rows: &[usize],
) -> Result<(SeriesKey, Vec<SeriesKey>), SessionError> {
    let declared = DeclaredSeries::read(data)?;
    let mut mask = vec![false; data.n_obs()];
    rows.iter().for_each(|&row| mask[row] = true);
    declared.check_one_panel(&mask)?;
    let keys: Option<Vec<SeriesKey>> = rows.iter().map(|&row| declared.keys[row]).collect();
    let refused = |what| SessionError::runtime(451, what);
    let keys = keys.ok_or_else(|| refused("missing time value in sample"))?;
    let mut distinct = std::collections::HashSet::new();
    if !keys.iter().all(|key| distinct.insert(*key)) {
        return Err(refused("repeated time values in sample"));
    }
    Ok((declared.period, keys))
}

// ---------------------------------------------------------------------------------------------
// estat dwatson
// ---------------------------------------------------------------------------------------------

fn estat_dwatson(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_args(args);
    if !main_raw.is_empty() || !opts_raw.is_empty() {
        return Err(SessionError::runtime(
            198,
            "estat dwatson takes no arguments or options",
        ));
    }
    let diag = extract_ols_diag(session, "estat dwatson")?;
    diag.check(false)?;
    let (period, mut obs_times) = sample_keys(session.dataset(), &diag.sample_rows)?;
    let time_to_resid: HashMap<SeriesKey, f64> =
        (obs_times.iter().copied().zip(diag.resid.iter().copied())).collect();
    obs_times.sort_unstable();
    let begins = |t: &&SeriesKey| !time_to_resid.contains_key(&(**t - period));
    let n_gaps = obs_times.iter().filter(begins).count().saturating_sub(1);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &t in &obs_times {
        let e_t = time_to_resid[&t];
        den += e_t * e_t;
        if let Some(&e_prev) = time_to_resid.get(&(t - period)) {
            let diff = e_t - e_prev;
            num += diff * diff;
        }
    }
    let dw = if den > 0.0 { num / den } else { f64::NAN };
    let k = diag.cols.len() + usize::from(diag.has_cons);
    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line(&format!(
            "Durbin-Watson d-statistic({:>3}, {:>5}) = {:>9.6}",
            k, diag.n, dw
        ));
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("dw", StataScalar::from_f64(dw));
    r.set_scalar("k", StataScalar::from_f64(k as f64));
    r.set_scalar("N", StataScalar::from_f64(diag.n as f64));
    r.set_scalar("N_gaps", StataScalar::from_f64(n_gaps as f64));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat kmo
// ---------------------------------------------------------------------------------------------

fn estat_kmo(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_args(args);
    if !main_raw.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("estat kmo: unexpected `{main_raw}`"),
        ));
    }
    let mut novar = false;
    for opt in split_option_tokens(opts_raw) {
        let l = opt.name.to_ascii_lowercase();
        if l == "novar" {
            novar = true;
        } else if abbrev(&l, "format", 3) {
            // Accepted display option.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    if !matches!(e_cmd.as_str(), "pca" | "factor") {
        return Err(SessionError::runtime(
            321,
            "estat kmo is only valid after pca or factor",
        ));
    }
    let c_mat = session
        .e_returns()
        .get_matrix("C")
        .cloned()
        .ok_or_else(|| SessionError::runtime(321, "e(C) correlation matrix not found"))?;
    let p = c_mat.rows;
    if p < 2 || p != c_mat.cols {
        return Err(SessionError::runtime(
            459,
            "e(C) must be a square matrix with at least 2 variables",
        ));
    }
    let mut c_vals = vec![0.0_f64; p * p];
    for (idx, cell) in c_mat.values.iter().enumerate() {
        c_vals[idx] = match cell {
            MatrixCell::Finite(v) => *v,
            MatrixCell::Missing(_) => {
                return Err(SessionError::runtime(459, "e(C) contains missing values"));
            }
        };
    }
    // Black-box Stata 19.5: `estat kmo` computes partial correlations from `inv(e(C))` and
    // compares off-diagonal squares of `e(C)` directly (both after correlation `pca`/`factor`
    // and after `pca, covariance`).
    let inv_c = invert_sym(&c_vals, p)
        .or_else(|| invert(&c_vals, p))
        .ok_or_else(|| SessionError::runtime(498, "correlation matrix is singular"))?;
    let mut kmo_vars = Vec::with_capacity(p + 1);
    let mut sum_r2_all = 0.0_f64;
    let mut sum_q2_all = 0.0_f64;
    for i in 0..p {
        let aii = inv_c[i * p + i];
        let mut r2_i = 0.0_f64;
        let mut q2_i = 0.0_f64;
        for j in 0..p {
            if i == j {
                continue;
            }
            let cij = c_vals[i * p + j];
            r2_i += cij * cij;
            let ajj = inv_c[j * p + j];
            let denom = aii * ajj;
            if denom > 0.0 {
                let qij = -inv_c[i * p + j] / denom.sqrt();
                q2_i += qij * qij;
            }
        }
        sum_r2_all += r2_i;
        sum_q2_all += q2_i;
        let ki = if r2_i + q2_i > 0.0 {
            r2_i / (r2_i + q2_i)
        } else {
            f64::NAN
        };
        kmo_vars.push(ki);
    }
    let kmo_overall = if sum_r2_all + sum_q2_all > 0.0 {
        sum_r2_all / (sum_r2_all + sum_q2_all)
    } else {
        f64::NAN
    };
    kmo_vars.push(kmo_overall);

    let mut row_names: Vec<String> = c_mat.row_stripes.iter().map(|(_, n)| n.clone()).collect();
    row_names.push("Overall".to_string());
    let kmow = plain_matrix(&row_names, &names(&["kmo"]), &kmo_vars);

    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line("Kaiser-Meyer-Olkin measure of sampling adequacy");
        session.write_output_line("    -----------------------");
        session.write_output_line("        Variable |     kmo ");
        session.write_output_line("    -------------+---------");
        if !novar {
            for i in 0..p {
                session
                    .write_output_line(&format!("    {:>12} | {:>7.4}", row_names[i], kmo_vars[i]));
            }
            session.write_output_line("    -------------+---------");
        }
        session.write_output_line(&format!("         Overall | {:>7.4}", kmo_overall));
        session.write_output_line("    -----------------------");
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("kmo", StataScalar::from_f64(kmo_overall));
    r.set_matrix("kmow", kmow);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// estat common
// ---------------------------------------------------------------------------------------------

/// `estat common [, format(%fmt) rotated norotated]` after `factor` / `factormat`.
///
/// Black-box Stata 19.5 semantics:
/// - Minimum abbreviation is `estat com` (3 chars, lowercase).
/// - Valid only after `factor` / `factormat` (`r(321)` otherwise, checked before positional args).
/// - Positional arguments are `r(101)`; unknown or repeated options are `r(198)`.
/// - `format()` empty is accepted; an invalid display format returns `r(120)`.
/// - `rotated` / `norotated` are lowercase; when `e(f) == 0`, returns empty `r()` (even with
///   `norotated`). When `e(f) > 0` and unrotated (`e(r_Phi)` absent), `norotated` is `r(198)`.
/// - Otherwise returns `r(Phi)` (`f x f` factor correlation matrix with `Factor1..Factor{f}`).
fn estat_common(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    if !matches!(e_cmd.as_str(), "factor" | "factormat") {
        return Err(SessionError::runtime(
            321,
            "estat common is only valid after factor",
        ));
    }
    let (main_raw, opts_raw) = split_args(args);
    if !main_raw.is_empty() {
        return Err(SessionError::runtime(
            101,
            format!("estat common: unexpected `{main_raw}`"),
        ));
    }
    let mut norotated = false;
    let mut saw_rotated = false;
    let mut saw_format = false;
    for opt in split_option_tokens(opts_raw) {
        let name = opt.name.as_str();
        if abbrev(name, "norotated", 5) {
            opt.no_arg()?;
            if norotated || saw_rotated {
                return Err(SessionError::runtime(
                    198,
                    "option norotated specified more than once or combined with rotated",
                ));
            }
            norotated = true;
        } else if abbrev(name, "rotated", 3) {
            opt.no_arg()?;
            if saw_rotated || norotated {
                return Err(SessionError::runtime(
                    198,
                    "option rotated specified more than once or combined with norotated",
                ));
            }
            saw_rotated = true;
        } else if abbrev(name, "format", 3) {
            let raw_arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option format() requires ()"))?;
            if saw_format {
                return Err(SessionError::runtime(
                    198,
                    "option format() specified more than once",
                ));
            }
            saw_format = true;
            let fmt = raw_arg.trim();
            if !fmt.is_empty() && !is_valid_stata_num_format(fmt) {
                return Err(SessionError::runtime(
                    120,
                    format!("invalid %format `{fmt}`"),
                ));
            }
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let f_retained = e_scalar(session, "f")
        .map(|v| v.max(0.0) as usize)
        .unwrap_or(0);
    if f_retained == 0 {
        session.r_returns_mut().clear();
        if session.output_enabled() {
            session.write_output_line("(no factors retained)");
        }
        return Ok(());
    }

    let r_phi = session.e_returns().get_matrix("r_Phi").cloned();
    if norotated && r_phi.is_none() {
        return Err(SessionError::runtime(
            198,
            "option norotated not allowed when no rotation has been performed",
        ));
    }

    let phi_mat = if !norotated {
        if let Some(m) = r_phi {
            m
        } else if let Some(m) = session.e_returns().get_matrix("Phi").cloned() {
            m
        } else {
            identity_factor_phi(f_retained)
        }
    } else if let Some(m) = session.e_returns().get_matrix("Phi").cloned() {
        m
    } else {
        identity_factor_phi(f_retained)
    };

    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line("Correlation matrix of the common factors");
        let f = phi_mat.rows;
        let col_names: Vec<&str> = phi_mat
            .col_stripes
            .iter()
            .map(|(_, n)| n.as_str())
            .collect();
        let mut header = format!("{:>12} |", "Factors");
        for cn in &col_names {
            header.push_str(&format!(" {:>9}", cn));
        }
        session.write_output_line(&header);
        for i in 0..f {
            let rn = phi_mat
                .row_stripes
                .get(i)
                .map(|(_, n)| n.as_str())
                .unwrap_or("");
            let mut row_line = format!("{:>12} |", rn);
            for j in 0..phi_mat.cols {
                let v = match phi_mat.values.get(i * phi_mat.cols + j) {
                    Some(MatrixCell::Finite(x)) => format!("{x:>9.4}"),
                    _ => format!("{:>9}", "."),
                };
                row_line.push(' ');
                row_line.push_str(&v);
            }
            session.write_output_line(&row_line);
        }
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix("Phi", phi_mat);
    Ok(())
}

fn identity_factor_phi(f: usize) -> StataMatrix {
    let fnames: Vec<String> = (1..=f).map(|j| format!("Factor{j}")).collect();
    let mut vals = vec![0.0_f64; f * f];
    for j in 0..f {
        vals[j * f + j] = 1.0;
    }
    plain_matrix(&fnames, &fnames, &vals)
}

/// Validate a Stata numeric display format (`%[-~]?0?w(.d)?(f|g|e|fc|gc|ec)`).
fn is_valid_stata_num_format(fmt: &str) -> bool {
    let Some(rest) = fmt.strip_prefix('%') else {
        return false;
    };
    let rest = rest
        .strip_prefix('-')
        .or_else(|| rest.strip_prefix('~'))
        .unwrap_or(rest);
    let rest = rest.strip_prefix('0').unwrap_or(rest);
    let bytes = rest.as_bytes();
    let mut i = 0;
    let w_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == w_start {
        return false;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let d_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == d_start {
            return false;
        }
    }
    matches!(&rest[i..], "f" | "g" | "e" | "fc" | "gc" | "ec")
}

// ---------------------------------------------------------------------------------------------
// estat icc
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum IccModelKind {
    Mixed,
    XtMeLogit,
    MeGlm { v_e: f64, res_expr: &'static str },
    MeTobit,
}

/// Intraclass correlations (`estat icc [, level(#)]`) after `mixed`, `xtmixed`, `melogit`,
/// `xtmelogit`, `meologit`, `meoprobit`, `meprobit`, `mecloglog`, or `metobit` (clean-room
/// StataNow/SE 19.5 black-box parity: cumulative level-specific ICCs, delta-method SEs, and
/// logit-transformed CIs).
fn estat_icc(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    let e_cmd2 = session
        .e_returns()
        .get_macro("cmd2")
        .unwrap_or("")
        .to_string();
    // Validate whether `estat icc` belongs to the active estimator's `estat` command family
    // first (`regress` -> `r(321)` even with positional args/bad options), then parse syntax
    // (`r(101)` / `r(198)`), then validate model-specific restrictions (`ar`, `mepoisson`, no RE).
    let in_icc_family = matches!(e_cmd.as_str(), "mixed" | "xtmixed" | "xtmelogit" | "meglm");
    if !in_icc_family {
        return Err(SessionError::runtime(321, "invalid subcommand icc"));
    }

    let (pos, opts) = split_args(args);
    if !pos.is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let default_level = crate::runtime::ado_spine::confidence_level(session);
    let mut level_opt: Option<f64> = None;
    for opt in split_option_tokens(opts) {
        if crate::estimation::result::is_level_option(&opt.name) {
            if level_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option level() specified more than once",
                ));
            }
            let parsed_lvl = match opt.arg.as_deref() {
                Some(raw) if raw.trim().is_empty() => default_level,
                other => crate::estimation::result::parse_level_option(other)?,
            };
            level_opt = Some(parsed_lvl);
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let level = level_opt.unwrap_or(default_level);

    let pi_sq = std::f64::consts::PI * std::f64::consts::PI;
    let model_kind = match (e_cmd.as_str(), e_cmd2.as_str()) {
        ("mixed" | "xtmixed", _) => {
            if let Some(rstruct) = session.e_returns().get_macro("rstructure")
                && !rstruct.is_empty()
                && rstruct != "independent"
            {
                return Err(SessionError::runtime(
                    321,
                    "estat icc is only valid with independent residual structure",
                ));
            }
            IccModelKind::Mixed
        }
        ("xtmelogit", _) => IccModelKind::XtMeLogit,
        ("meglm", "melogit" | "meologit") => IccModelKind::MeGlm {
            v_e: pi_sq / 3.0,
            res_expr: "(_pi^2)/3",
        },
        ("meglm", "meprobit" | "meoprobit") => IccModelKind::MeGlm {
            v_e: 1.0,
            res_expr: "1",
        },
        ("meglm", "mecloglog") => IccModelKind::MeGlm {
            v_e: pi_sq / 6.0,
            res_expr: "(_pi^2)/6",
        },
        ("meglm", "metobit") => IccModelKind::MeTobit,
        _ => {
            return Err(SessionError::runtime(321, "invalid subcommand icc"));
        }
    };

    let ivars: Vec<String> = session
        .e_returns()
        .get_macro("ivars")
        .unwrap_or("")
        .split_whitespace()
        .map(str::to_string)
        .collect();
    if ivars.is_empty() {
        return Err(SessionError::runtime(
            321,
            "estat icc not valid for models without random effects",
        ));
    }

    let b_mat = session
        .e_returns()
        .get_matrix("b")
        .cloned()
        .ok_or_else(|| SessionError::runtime(321, "e(b) not found"))?;
    let v_mat = session
        .e_returns()
        .get_matrix("V")
        .cloned()
        .ok_or_else(|| SessionError::runtime(321, "e(V) not found"))?;
    let k_b = b_mat.cols;
    if b_mat.rows == 0 || v_mat.rows != k_b || v_mat.cols != k_b {
        return Err(SessionError::runtime(321, "e(b) and e(V) incompatible"));
    }

    let find_stripe = |eq: &str, name: &str| -> Option<usize> {
        b_mat
            .col_stripes
            .iter()
            .position(|(e, n)| e == eq && n == name)
    };
    let b_val = |idx: usize| -> Option<f64> {
        match b_mat.values.get(idx) {
            Some(MatrixCell::Finite(x)) if x.is_finite() => Some(*x),
            _ => None,
        }
    };
    let v_val = |i: usize, j: usize| -> f64 {
        match v_mat.values.get(i * k_b + j) {
            Some(MatrixCell::Finite(x)) if x.is_finite() => *x,
            _ => 0.0,
        }
    };

    // Inspect active estimation random-effect slots (`re:{l}:{r}:{lvl}:{name}` or `eb:...`) so
    // models with random slopes resolve the intercept variance and reject `noconstant` levels.
    let re_level_info: Vec<Vec<(usize, String)>> = {
        let mut per_lvl: Vec<Vec<(usize, String)>> = vec![Vec::new(); ivars.len()];
        if let Some(est) = session.active_estimation() {
            for fe in &est.absorbed_fe {
                if let Some(sv) = fe.saved_var.as_deref()
                    && (sv.starts_with("re:") || sv.starts_with("eb:"))
                {
                    let mut parts = sv.splitn(5, ':');
                    let _tag = parts.next();
                    if let (Some(l_s), Some(r_s), Some(_lvl_name), Some(re_name)) =
                        (parts.next(), parts.next(), parts.next(), parts.next())
                        && let (Ok(l_idx), Ok(r_idx)) = (l_s.parse::<usize>(), r_s.parse::<usize>())
                        && l_idx < ivars.len()
                    {
                        per_lvl[l_idx].push((r_idx, re_name.to_string()));
                    }
                }
            }
        }
        per_lvl
    };

    let n_levels = ivars.len();
    // Precompute per-level maximum `k` in `lns{l+1}_1_{k}:_cons`, plus `e(revars)` / `e(cmdline)`
    // metadata so restored estimates (`estimates use`, where `active_estimation()` is absent)
    // still identify each level's random intercept and reject `noconstant` levels accurately.
    let lns_max_k: Vec<usize> = (0..n_levels)
        .map(|l| {
            let prefix = format!("lns{}_1_", l + 1);
            b_mat
                .col_stripes
                .iter()
                .filter_map(|(eq, col)| {
                    if col != "_cons" {
                        return None;
                    }
                    eq.strip_prefix(&prefix)?.parse::<usize>().ok()
                })
                .max()
                .unwrap_or(0)
        })
        .collect();
    let revars_toks: Vec<String> = session
        .e_returns()
        .get_macro("revars")
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    let cmdline_level_nocons: Vec<bool> = {
        let mut flags = vec![false; n_levels];
        if let Some(cmdline) = session.e_returns().get_macro("cmdline") {
            let segs: Vec<&str> = cmdline.split("||").collect();
            if segs.len() > n_levels {
                for l in 0..n_levels {
                    let (_, lvl_opts) = crate::commands::split_options(segs[1 + l]);
                    for opt in split_option_tokens(lvl_opts) {
                        if abbrev(&opt.name.to_ascii_lowercase(), "noconstant", 3)
                            && opt.arg.is_none()
                        {
                            flags[l] = true;
                        }
                    }
                }
            }
        }
        flags
    };
    let lns_sum_k: usize = lns_max_k.iter().sum();

    let mut level_vars = Vec::with_capacity(n_levels);
    let mut level_param_idx = Vec::with_capacity(n_levels);
    let mut level_is_log_sd = Vec::with_capacity(n_levels);
    let mut level_exprs = Vec::with_capacity(n_levels);

    for l in 0..n_levels {
        match model_kind {
            IccModelKind::MeGlm { .. } | IccModelKind::MeTobit => {
                let lvl_label = if l == 0 {
                    ivars[0].clone()
                } else {
                    ivars[..=l].join(">")
                };
                let cname = format!("var(_cons[{lvl_label}])");
                let Some(idx) = find_stripe("/", &cname) else {
                    return Err(SessionError::runtime(
                        321,
                        "estat icc requires a random intercept at every level",
                    ));
                };
                let v = b_val(idx)
                    .ok_or_else(|| SessionError::runtime(321, "missing variance estimate"))?
                    .max(0.0);
                level_vars.push(v);
                level_param_idx.push(idx);
                level_is_log_sd.push(false);
                level_exprs.push(format!("_b[/{cname}]"));
            }
            IccModelKind::Mixed | IccModelKind::XtMeLogit => {
                let cons_k: usize = if !re_level_info[l].is_empty() {
                    let Some((r_idx, _)) =
                        re_level_info[l].iter().find(|(_, name)| name == "_cons")
                    else {
                        return Err(SessionError::runtime(
                            321,
                            "estat icc requires a random intercept at every level",
                        ));
                    };
                    *r_idx + 1
                } else {
                    let max_k = lns_max_k[l];
                    if max_k == 0 || cmdline_level_nocons[l] {
                        return Err(SessionError::runtime(
                            321,
                            "estat icc requires a random intercept at every level",
                        ));
                    }
                    if !revars_toks.is_empty() && lns_sum_k == revars_toks.len() {
                        let start: usize = lns_max_k[..l].iter().sum();
                        let slice = &revars_toks[start..start + max_k];
                        let Some(pos_c) = slice.iter().position(|t| t == "_cons") else {
                            return Err(SessionError::runtime(
                                321,
                                "estat icc requires a random intercept at every level",
                            ));
                        };
                        pos_c + 1
                    } else if !revars_toks.is_empty() && !revars_toks.iter().any(|t| t == "_cons") {
                        return Err(SessionError::runtime(
                            321,
                            "estat icc requires a random intercept at every level",
                        ));
                    } else {
                        // In `mixed` / `xtmelogit`, `_cons` is placed last within each level's RE
                        // block (`lns{l+1}_1_{q_l}` for independent/unstructured, or `lns{l+1}_1_1`
                        // when shared under identity/exchangeable).
                        max_k
                    }
                };
                let eq_specific = format!("lns{}_1_{}", l + 1, cons_k);
                let eq_shared = format!("lns{}_1_1", l + 1);
                let (eq_name, idx) = if let Some(i) = find_stripe(&eq_specific, "_cons") {
                    (eq_specific, i)
                } else if let Some(i) = find_stripe(&eq_shared, "_cons") {
                    (eq_shared, i)
                } else {
                    return Err(SessionError::runtime(
                        321,
                        "estat icc requires a random intercept at every level",
                    ));
                };
                let theta = b_val(idx)
                    .ok_or_else(|| SessionError::runtime(321, "missing variance estimate"))?;
                let v = (2.0 * theta).exp();
                level_vars.push(v);
                level_param_idx.push(idx);
                level_is_log_sd.push(true);
                level_exprs.push(format!("exp([{eq_name}]_b[_cons])^2"));
            }
        }
    }

    let (v_e, e_param_idx, res_expr): (f64, Option<(usize, bool)>, String) = match model_kind {
        IccModelKind::Mixed => {
            let Some(idx_e) = find_stripe("lnsig_e", "_cons") else {
                return Err(SessionError::runtime(321, "lnsig_e not found in e(b)"));
            };
            let theta_e = b_val(idx_e)
                .ok_or_else(|| SessionError::runtime(321, "missing residual variance estimate"))?;
            (
                (2.0 * theta_e).exp(),
                Some((idx_e, true)),
                "exp([lnsig_e]_b[_cons])^2".to_string(),
            )
        }
        IccModelKind::MeTobit => {
            let depvar = session
                .e_returns()
                .get_macro("depvar")
                .unwrap_or("")
                .trim()
                .to_string();
            let exact_name = format!("var(e.{depvar})");
            let found = if !depvar.is_empty() {
                find_stripe("/", &exact_name).map(|i| (i, exact_name))
            } else {
                None
            }
            .or_else(|| {
                b_mat
                    .col_stripes
                    .iter()
                    .enumerate()
                    .find(|(_, (eq, n))| eq == "/" && n.starts_with("var(e.") && n.ends_with(')'))
                    .map(|(i, (_, n))| (i, n.clone()))
            });
            let Some((idx_e, cname)) = found else {
                return Err(SessionError::runtime(
                    321,
                    "residual variance not found in e(b)",
                ));
            };
            let v = b_val(idx_e)
                .ok_or_else(|| SessionError::runtime(321, "missing residual variance estimate"))?
                .max(0.0);
            (v, Some((idx_e, false)), format!("_b[/{cname}]"))
        }
        IccModelKind::XtMeLogit => (pi_sq / 3.0, None, "(_pi^2)/3".to_string()),
        IccModelKind::MeGlm { v_e, res_expr } => (v_e, None, res_expr.to_string()),
    };

    let total_var: f64 = level_vars.iter().sum::<f64>() + v_e;
    if !total_var.is_finite() || total_var <= 0.0 {
        return Err(SessionError::runtime(
            321,
            "cannot compute ICC: non-positive total variance",
        ));
    }

    let std_norm = statrs::distribution::Normal::standard();
    let z_crit = statrs::distribution::ContinuousCDF::inverse_cdf(&std_norm, 0.5 + level / 200.0);
    let invlogit = |x: f64| -> f64 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let ex = x.exp();
            ex / (1.0 + ex)
        }
    };

    let den_expr = format!("(0 + {} + {res_expr})", level_exprs.join(" + "));

    struct IccRow {
        lvl: usize,
        label: String,
        icc: f64,
        se: f64,
        ll: f64,
        ul: f64,
        iccexp: String,
    }
    let mut out_rows = Vec::with_capacity(n_levels);

    for k in 0..n_levels {
        let lvl = n_levels + 1 - k;
        let num_var: f64 = level_vars[..=k].iter().sum();
        let icc = (num_var / total_var).clamp(0.0, 1.0);

        let mut grad: Vec<(usize, f64)> = Vec::with_capacity(n_levels + 1);
        for j in 0..n_levels {
            let d_v = if j <= k {
                (1.0 - icc) / total_var
            } else {
                -icc / total_var
            };
            let d_p = if level_is_log_sd[j] {
                d_v * 2.0 * level_vars[j]
            } else {
                d_v
            };
            grad.push((level_param_idx[j], d_p));
        }
        if let Some((idx_e, is_log_sd_e)) = e_param_idx {
            let d_v = -icc / total_var;
            let d_p = if is_log_sd_e { d_v * 2.0 * v_e } else { d_v };
            grad.push((idx_e, d_p));
        }
        let mut var_icc = 0.0;
        for &(ia, ga) in &grad {
            if ga == 0.0 {
                continue;
            }
            for &(ib, gb) in &grad {
                if gb != 0.0 {
                    var_icc += ga * v_val(ia, ib) * gb;
                }
            }
        }
        let se = if var_icc.is_finite() && var_icc > 0.0 {
            var_icc.sqrt()
        } else {
            0.0
        };
        let (ll, ul) = if icc <= 0.0 {
            (0.0, 0.0)
        } else if icc >= 1.0 {
            (1.0, 1.0)
        } else if se <= 0.0 || !se.is_finite() {
            (icc, icc)
        } else {
            let logit_icc = (icc / (1.0 - icc)).ln();
            let half = z_crit * se / (icc * (1.0 - icc));
            (invlogit(logit_icc - half), invlogit(logit_icc + half))
        };

        let label = ivars[..=k]
            .iter()
            .rev()
            .cloned()
            .collect::<Vec<_>>()
            .join("|");
        let num_expr = format!("(0 + {})", level_exprs[..=k].join(" + "));
        let iccexp = format!("{num_expr}/{den_expr}");
        out_rows.push(IccRow {
            lvl,
            label,
            icc,
            se,
            ll,
            ul,
            iccexp,
        });
    }

    session.write_output_line("");
    session.write_output_line("Intraclass correlation");
    session.write_output_line(&format!(
        "{:<24} | {:>10} {:>10}   [{:>4.0}% conf. interval]",
        "Level", "ICC", "Std. err.", level
    ));
    for row in &out_rows {
        session.write_output_line(&format!(
            "{:<24} | {:>10.7} {:>10.7}   {:>10.7} {:>10.7}",
            row.label, row.icc, row.se, row.ll, row.ul
        ));
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("level", StataScalar::Float(level));
    for row in &out_rows {
        r.set_scalar(format!("icc{}", row.lvl), StataScalar::Float(row.icc));
        r.set_scalar(format!("se{}", row.lvl), StataScalar::Float(row.se));
        r.set_matrix(
            format!("ci{}", row.lvl),
            plain_matrix(&names(&["icc"]), &names(&["ll", "ul"]), &[row.ll, row.ul]),
        );
        r.set_macro(format!("label{}", row.lvl), row.label.clone());
        r.set_macro(format!("iccexp{}", row.lvl), row.iccexp.clone());
    }
    Ok(())
}

/// `estat abond [, artests(#)]` — Arellano–Bond (1991) test for zero autocorrelation in
/// first-differenced errors after `xtabond`.
fn estat_abond(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or_default()
        .to_string();
    if e_cmd != "xtabond" {
        return Err(SessionError::runtime(321, "invalid subcommand abond"));
    }
    let e_est = session
        .e_returns()
        .get_macro("estimator")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let e_vce = session
        .e_returns()
        .get_macro("vce")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if e_est == "onestep" && e_vce != "robust" {
        return Err(SessionError::runtime(
            198,
            "artests not computed for one-step model with gmm vce",
        ));
    }

    let (main_raw, opts_raw) = crate::commands::split_options(args);
    if !main_raw.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("unexpected argument `{}`", main_raw.trim()),
        ));
    }
    let mut explicit_ar: Option<usize> = None;
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        if abbrev(&lower, "artests", 3) {
            let raw_k = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "artests() requires an integer"))?
                .trim();
            let k: i64 = raw_k
                .parse()
                .map_err(|_| SessionError::runtime(198, "invalid artests()"))?;
            if k < 1 {
                return Err(SessionError::runtime(125, "artests() must be >= 1"));
            }
            explicit_ar = Some(k as usize);
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let stored_ar = match session.e_returns().get_scalar("artests") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v >= 1.0 => *v as usize,
        _ => 2,
    };
    let req_ar = explicit_ar.unwrap_or(stored_ar);

    let arm_stats: Vec<(usize, Option<f64>)> = if let Some(cached) =
        crate::estimation::xt_heavy::lookup_xtabond_abond_cache(session, req_ar)?
    {
        cached
    } else {
        let n_show = req_ar.min(stored_ar);
        (1..=n_show)
            .map(|o| {
                let z = match session.e_returns().get_scalar(&format!("arm{o}")) {
                    Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
                    _ => None,
                };
                (o, z)
            })
            .collect()
    };

    let mut row_stripes = Vec::with_capacity(arm_stats.len());
    let mut values = Vec::with_capacity(arm_stats.len() * 3);
    session.write_output_line("");
    session.write_output_line(
        "Arellano-Bond test for zero autocorrelation in first-differenced errors",
    );
    session.write_output_line("  H0: No autocorrelation");
    session.write_output_line(&format!(
        "  {:>5} | {:>10}  {:>10}",
        "Order", "z", "Prob > z"
    ));
    for &(order, z_opt) in &arm_stats {
        row_stripes.push((String::new(), format!("r{order}")));
        values.push(MatrixCell::Finite(order as f64));
        if let Some(z) = z_opt {
            let p = statrs::function::erf::erfc(z.abs() / std::f64::consts::SQRT_2);
            values.push(MatrixCell::Finite(z));
            values.push(MatrixCell::Finite(p));
            session.write_output_line(&format!("  {order:>5} | {z:>10.5}  {p:>10.4}"));
        } else {
            values.push(MatrixCell::Missing(StataMissing::Dot));
            values.push(MatrixCell::Missing(StataMissing::Dot));
            session.write_output_line(&format!("  {order:>5} | {:>10}  {:>10}", ".", "."));
        }
    }

    let arm_mat = StataMatrix {
        rows: arm_stats.len(),
        cols: 3,
        row_stripes,
        col_stripes: vec![
            (String::new(), "order".to_string()),
            (String::new(), "arstat".to_string()),
            (String::new(), "p-values".to_string()),
        ],
        values,
        notes: Default::default(),
    };
    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix("arm", arm_mat);
    Ok(())
}

/// `estat sargan` — Sargan test of overidentifying restrictions after `xtabond`.
fn estat_sargan(session: &mut StataSession, _args: &str) -> Result<(), SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or_default()
        .to_string();
    if e_cmd != "xtabond" {
        return Err(SessionError::runtime(321, "invalid subcommand sargan"));
    }
    let e_vce = session
        .e_returns()
        .get_macro("vce")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if e_vce == "robust" {
        session.write_output_line(
            "Sargan test of overidentifying restrictions cannot be calculated after vce(robust)",
        );
        return Ok(());
    }
    let sargan = match session.e_returns().get_scalar("sargan") {
        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
        _ => None,
    };
    let df = match session.e_returns().get_scalar("df_sargan") {
        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
        _ => match (
            session.e_returns().get_scalar("zrank"),
            session.e_returns().get_scalar("rank"),
        ) {
            (Some(StataScalar::Float(zr)), Some(StataScalar::Float(rk)))
                if zr.is_finite() && rk.is_finite() =>
            {
                Some((zr - rk).max(0.0))
            }
            _ => None,
        },
    };
    session.write_output_line("");
    session.write_output_line("Sargan test of overidentifying restrictions");
    session.write_output_line("H0: Overidentifying restrictions are valid");
    if let (Some(chi2), Some(d)) = (sargan, df) {
        let p = if d > 0.0 {
            chi2_tail(d, chi2)
        } else {
            f64::NAN
        };
        session.write_output_line(&format!("chi2({d:.0}) = {chi2:.4}"));
        if p.is_finite() {
            session.write_output_line(&format!("Prob > chi2 = {p:.4}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        AuxColumn, AuxDesign, OLD_LOOPS, aux_ols_basis, aux_ols_fit, aux_ols_fit_products,
        aux_ols_fit_w, dot, few_cells, row_quadratic_forms, vifs_at_once, zeros_add_nothing,
    };
    use crate::session::{CancelToken, StataSession};

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        (0..n).map(|_| draw() + draw() + draw()).collect()
    }

    fn sum(a: &[f64], b: &[f64], factor: f64) -> Vec<f64> {
        a.iter().zip(b).map(|(a, b)| a + factor * b).collect()
    }

    #[test]
    fn quadratic_forms_without_the_zeros_have_the_bits_of_all_terms() {
        // Dummies, few and many columns without zeros, a block that is not full.
        for (n, dense, dummies) in [
            (700, 2, 40),
            (600, 9, 3),
            (257, 12, 0),
            (1, 1, 1),
            (300, 0, 5),
        ] {
            let p = dense + dummies;
            let mut x: Vec<Vec<f64>> = (0..dense).map(|c| noise(n, c as u64 + 1)).collect();
            x.extend((0..dummies).map(|d| {
                let is_here = |i: usize| f64::from(i * 31 % (dummies + 1) == d);
                (0..n).map(is_here).collect()
            }));
            let a = noise(p * p, 77);
            assert!(zeros_add_nothing(&x, &a));
            let all = row_quadratic_forms(&x, &a, false);
            let few = row_quadratic_forms(&x, &a, true);
            for (i, (all, few)) in all.iter().zip(&few).enumerate() {
                let cells = (0..p).flat_map(|l| (0..p).map(move |r| (l, r)));
                let plain = cells.fold(0.0, |sum, (l, r)| sum + x[l][i] * a[l * p + r] * x[r][i]);
                assert_eq!(
                    all.to_bits(),
                    plain.to_bits(),
                    "row {i} of {n}, {p} columns"
                );
                assert_eq!(
                    few.to_bits(),
                    plain.to_bits(),
                    "row {i} of {n}, {p} columns"
                );
            }
        }
    }

    #[test]
    fn zeros_count_where_their_products_are_not_zero() {
        let x = [vec![0.0, 1e200], vec![1.0, 0.0]];
        assert!(zeros_add_nothing(&x, &[1.0, 2.0, 2.0, 1e100]));
        // 1e200 * 1e150 is no number any more.
        assert!(!zeros_add_nothing(&x, &[1.0, 2.0, 2.0, 1e150]));
        assert!(!zeros_add_nothing(&x, &[1.0, 2.0, 2.0, f64::NAN]));
        assert!(!zeros_add_nothing(&x, &[1.0, 2.0, 2.0, f64::INFINITY]));
    }

    #[test]
    fn few_cells_are_at_most_an_eighth() {
        let column = |cells: &[usize]| -> Vec<f64> {
            (0..16).map(|i| f64::from(cells.contains(&i))).collect()
        };
        assert_eq!(few_cells(&column(&[])), Some(Vec::new()));
        assert_eq!(
            few_cells(&column(&[3, 15])),
            Some(vec![(3, 1.0), (15, 1.0)])
        );
        assert_eq!(few_cells(&column(&[3, 8, 15])), None);
    }

    fn at_once(cols: &[Vec<f64>], w: &[f64], sorted: bool) -> Vec<Option<f64>> {
        vifs_at_once(cols, w, true, sorted, 1, &CancelToken::new()).expect("not cancelled")
    }

    #[test]
    fn vifs_from_one_inverse_are_those_of_a_regression_for_each_regressor() {
        let n = 500;
        let w: Vec<f64> = (0..n).map(|i| 1.0 + (i % 4) as f64).collect();
        let wsum: f64 = w.iter().sum();
        let mut cols: Vec<Vec<f64>> = (1..=7).map(|seed| noise(n, seed)).collect();
        cols[1] = sum(&cols[0], &cols[1], 0.3);
        cols[2] = sum(&cols[1], &cols[2], 1e-2);
        cols[3] = cols[3].iter().map(|v| 1e-7 * v).collect();
        cols[4] = cols[4].iter().map(|v| 2000.0 + 1e3 * v).collect();
        for (j, vif) in at_once(&cols, &w, true).into_iter().enumerate() {
            let mut others: Vec<Vec<f64>> = cols.clone();
            others[j] = vec![1.0; n];
            let (fit, rank) = aux_ols_fit_w(&others, &cols[j], &w);
            assert_eq!(rank, cols.len());
            let mean = cols[j].iter().zip(&w).map(|(v, w)| v * w).sum::<f64>() / wsum;
            let squares = |from: &dyn Fn(usize) -> f64| -> f64 {
                (0..n).map(|i| w[i] * (cols[j][i] - from(i)).powi(2)).sum()
            };
            let want = squares(&|_| mean) / squares(&|i| fit[i]);
            let vif = vif.expect("nothing to doubt here");
            assert!((vif / want - 1.0).abs() < 1e-10, "{j}: {vif} {want}");
        }
    }

    /// Where rounding would show, the regressions one by one have to decide.
    #[test]
    fn vifs_from_one_inverse_are_left_out_where_rounding_shows() {
        let n = 400;
        let ones = vec![1.0; n];
        let known = |cols: &[Vec<f64>], sorted: bool| -> Vec<bool> {
            at_once(cols, &ones, sorted)
                .iter()
                .map(Option::is_some)
                .collect()
        };
        let draws: Vec<Vec<f64>> = (1..=5).map(|seed| noise(n, seed)).collect();
        assert_eq!(known(&draws, true), [true; 5]);

        // Two regressors always have the same factor; which one the table names first is rounding.
        let two = [draws[0].clone(), sum(&draws[0], &draws[1], 0.5)];
        assert_eq!(known(&two, true), [false; 2]);
        assert_eq!(known(&two, false), [true; 2]);

        // A factor of about 1e8.
        let mut near = draws.clone();
        near[3] = sum(&draws[0], &draws[3], 1e-4);
        assert_eq!(known(&near, true), [false, true, true, false, true]);

        // Next to 1e7 + noise the old loop leaves out the constant.
        let mut far = draws.clone();
        far[2] = far[2].iter().map(|v| 1e7 + v).collect();
        assert_eq!(known(&far, true), [false; 5]);

        // It ignores a regressor this small.
        let mut tiny = draws.clone();
        tiny[4] = tiny[4].iter().map(|v| 1e-14 * v).collect();
        assert_eq!(known(&tiny, true), [false; 5]);

        // Factors of exactly 1.875: the table can print 1.87 or 1.88.
        let dummies: Vec<Vec<f64>> = (1..16)
            .map(|level| (0..n).map(|i| f64::from(i % 16 == level)).collect())
            .collect();
        assert_eq!(known(&dummies, false), [false; 15]);
        assert_eq!(known(&dummies[..14], false), [true; 14]);
    }

    fn assert_same_fit(new: &(Vec<f64>, usize), old: &(Vec<f64>, usize), y: &[f64], what: &str) {
        assert_eq!(new.1, old.1, "{what}: rank");
        let size = y.iter().map(|y| y * y).sum::<f64>().sqrt();
        let off = new.0.iter().zip(&old.0).map(|(a, b)| (a - b).powi(2));
        let off = off.sum::<f64>().sqrt() / size;
        assert!(off < 1e-11, "{what}: {off:.1e}");
    }

    /// Regressors that are hard for cross products, with a constant at the end.
    fn aux_designs(n: usize) -> Vec<(&'static str, Vec<Vec<f64>>)> {
        let x: Vec<Vec<f64>> = (1..=9).map(|seed| noise(n, seed)).collect();
        let of = |f: &dyn Fn(usize) -> f64| -> Vec<f64> { (0..n).map(f).collect() };
        let dummy = |level: usize| of(&|i| f64::from(i * i % 37 % 5 == level));
        let with = |more: Vec<Vec<f64>>| {
            let ones = std::iter::once(vec![1.0; n]);
            x.iter().cloned().chain(more).chain(ones).collect()
        };
        let year = |power: i32| of(&|i| (1990.0 + (i % 23) as f64).powi(power));
        // Dummies and their products with the year, in turn.
        let trend = |j: usize| -> Vec<f64> {
            let factor = year((j % 2) as i32);
            let dummy = dummy(j / 2);
            dummy.iter().zip(factor).map(|(d, year)| d * year).collect()
        };
        let copy = sum(&x[0], &noise(n, 42), 2.8e-6);
        vec![
            ("noise", with(vec![])),
            (
                "two that repeat",
                with(vec![x[2].clone(), sum(&x[0], &x[1], 3.0)]),
            ),
            (
                "dummies that add up to 1",
                with((0..5).map(dummy).collect()),
            ),
            (
                "a share of 1e-8",
                with(vec![sum(&x[0], &noise(n, 40), 1e-4)]),
            ),
            (
                "a share of 1e-13",
                with(vec![sum(&x[0], &noise(n, 41), 3e-7)]),
            ),
            // It stays, but not if the weights are forgotten on one side of the comparison.
            (
                "a share of 1.6e-11",
                with(vec![sum(&x[0], &noise(n, 44), 4e-6)]),
            ),
            ("years", with(vec![year(1), year(2), year(3)])),
            ("trends of groups", with((0..6).map(trend).collect())),
            // The first copy is left out: its share is 8e-12. What the second one adds to it counts.
            (
                "a copy of a copy",
                with(vec![copy.clone(), sum(&copy, &noise(n, 43), 1e-4)]),
            ),
            (
                "the constant after 1e7 + noise",
                with(vec![of(&|i| 1e7 + x[4][i])]),
            ),
            (
                "nothing",
                with(vec![vec![0.0; n], of(&|i| 1e-14 * x[5][i])]),
            ),
            (
                "sizes",
                with(vec![
                    of(&|i| 1e9 * x[6][i] + x[7][i]),
                    of(&|i| 1e-9 * x[7][i]),
                ]),
            ),
        ]
    }

    #[test]
    fn aux_fits_from_cross_products_are_those_of_the_old_loop() {
        let n = 20_000;
        let session = StataSession::new(".");
        let noise_y = noise(n, 77);
        let weights: Vec<f64> = (0..n).map(|i| 0.3 + (i % 5) as f64).collect();
        for (what, x) in aux_designs(n) {
            let y = sum(&x[0], &noise_y, 2.0);
            let columns: Vec<AuxColumn> = x.iter().map(|x| AuxColumn::Stored(x)).collect();
            for w in [&vec![1.0; n], &weights] {
                let design = AuxDesign::new(&session, &columns, None, &[&y, &x[3]], w)
                    .expect("not cancelled")
                    .expect(what);
                assert_eq!(design.kept, aux_ols_basis(&x, w).1, "{what}");
                for (which, y, size) in [(0, &y, x.len()), (0, &y, 5), (1, &x[3], 3)] {
                    let new = design.fit(which, size).expect(what);
                    assert_same_fit(&new, &aux_ols_fit_w(&x[..size], y, w), y, what);
                }
                // Only rounding is left of a regressor. The old loop decides what it is.
                assert_eq!(design.fit(1, 5), None, "{what}");
            }
        }
    }

    #[test]
    fn aux_fits_on_products_are_those_of_the_old_loop() {
        let n = 20_000;
        let session = StataSession::new(".");
        for (what, x) in aux_designs(n) {
            // Without the constant, and with the columns that make the design hard.
            let x = [&x[..3], &x[9..x.len() - 1]].concat();
            let y = sum(&x[0], &noise(n, 78), 2.0);
            let mut all = vec![vec![1.0; n]];
            all.extend(x.iter().cloned());
            for (a, b) in (0..x.len()).flat_map(|a| (a..x.len()).map(move |b| (a, b))) {
                all.push(x[a].iter().zip(&x[b]).map(|(a, b)| a * b).collect());
            }
            let new = aux_ols_fit_products(&session, &x, &y).expect("not cancelled");
            assert_same_fit(&new, &aux_ols_fit_w(&all, &y, &all[0]), &y, what);
        }
    }

    /// The old loop leaves out a column at a share of 1e-11. Rounding decides next to that.
    #[test]
    fn aux_fits_leave_a_close_decision_to_the_old_loop() {
        let n = 20_000;
        let session = StataSession::new(".");
        let ones = vec![1.0; n];
        let x: Vec<Vec<f64>> = (1..=10).map(|seed| noise(n, seed)).collect();
        let y = noise(n, 79);
        let (basis, _) = aux_ols_basis(&x, &ones);
        let norm = x[0].iter().map(|x| x * x).sum::<f64>().sqrt();
        for (share, known) in [(0.99, true), (0.9999, false), (1.0001, false), (1.01, true)] {
            let mut x = x[..9].to_vec();
            x.push(sum(&x[0], &basis[9], norm * (share * 1e-11_f64).sqrt()));
            let columns: Vec<AuxColumn> = x.iter().map(|x| AuxColumn::Stored(x)).collect();
            let design = AuxDesign::new(&session, &columns, None, &[], &ones);
            let design = design.expect("not cancelled");
            assert_eq!(design.is_some(), known, "{share}");
            let new = aux_ols_fit(&session, &columns, &y, &ones).expect("not cancelled");
            assert_eq!(new.1, 9 + usize::from(share > 1.0));
            assert_same_fit(&new, &aux_ols_fit_w(&x, &y, &ones), &y, "a close decision");
        }
    }

    /// The large coefficients of a chain of near copies move the small residuals of its last column
    /// by more than what is left of a copy of them.
    #[test]
    fn aux_fits_pass_on_what_rounding_moved_before() {
        let n = 8000;
        let session = StataSession::new(".");
        let ones = vec![1.0; n];
        let x: Vec<Vec<f64>> = (0..=20)
            .map(|j| {
                let (a, b) = (0.37 + 0.13 * f64::from(j), 0.71 + 0.29 * f64::from(j));
                let row = |i| (i as f64 * a).sin() + (i as f64 * b).cos();
                (1..=n).map(row).collect()
            })
            .collect();
        for (link, last) in [(0.04, 1e-5), (0.015, 3e-4), (0.1, 1e-5), (0.3, 1e-4)] {
            let mut chain = vec![x[1].clone()];
            chain.extend((1..5).map(|j| sum(&x[j], &x[j + 1], link)));
            chain.push(sum(&x[5], &x[7], last));
            chain.extend(x[7..].iter().cloned());
            chain.push(ones.clone());
            let columns: Vec<AuxColumn> = chain.iter().map(|x| AuxColumn::Stored(x)).collect();
            let (_, kept) = aux_ols_basis(&chain, &ones);
            // The column of x[7] is a sum of the ones before. With weaker links, rounding alone may
            // leave enough of it for the old loop.
            if link > 0.05 {
                assert_eq!(kept.len(), chain.len() - 1, "{link} {last}");
            }
            let y = sum(&x[0], &x[7], 0.5);
            let design = AuxDesign::new(&session, &columns, None, &[&y], &ones);
            if let Some(design) = design.expect("not cancelled") {
                assert_eq!(design.kept, kept, "{link} {last}");
            }
            let new = aux_ols_fit(&session, &columns, &y, &ones).expect("not cancelled");
            let old = aux_ols_fit_w(&chain, &y, &ones);
            assert_eq!(new.1, old.1, "{link} {last}");
            let off = new.0.iter().zip(&old.0).map(|(a, b)| (a - b).powi(2));
            let off = off.sum::<f64>().sqrt() / dot(&y, &y).sqrt();
            assert!(off < 1e-8, "{link} {last}: {off:.1e}");
        }
    }

    /// The old loop needs rows times squared regressors, column by column.
    #[test]
    fn tests_after_regress_do_not_orthogonalize_large_designs() {
        let mut session = StataSession::new(".");
        let run = |session: &mut StataSession, line: &str| {
            OLD_LOOPS.set(0);
            session.eval(line).expect(line);
            OLD_LOOPS.get()
        };
        for line in [
            "set obs 5000",
            "set seed 5",
            "generate t = _n",
            "tsset t",
            "generate g = 1 + mod(_n, 30)",
            "generate year = 1950 + mod(_n, 60)",
            "generate w = 1 + mod(_n, 3)",
            "generate x = 10 + rnormal()",
            "generate y = x + rnormal()",
            "regress y x year i.g",
        ] {
            run(&mut session, line);
        }
        let tests = [
            "estat hettest, rhs",
            "estat imtest, white",
            "estat ovtest",
            "estat bgodfrey, lags(1/2)",
            "avplot x",
        ];
        for test in tests {
            assert_eq!(run(&mut session, test), 0, "{test}");
        }
        run(&mut session, "regress y x year i.g [pweight=w]");
        assert_eq!(run(&mut session, "estat ovtest"), 0);
        // It is what small designs use.
        run(&mut session, "regress y x in 1/50");
        assert_eq!(run(&mut session, "estat ovtest"), 2);
    }
}
