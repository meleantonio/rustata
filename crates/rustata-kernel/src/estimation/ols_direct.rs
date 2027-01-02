//! Direct `faer 0.24` + `statrs 0.19` pure-Rust `regress` solver.
//!
//! Deliberately bypasses `fixreg-core` so plain `regress` handles both standard OLS with
//! `_cons` (solved via shift-invariant centered QR so predictors like `x + 1e12` lose zero
//! precision) AND uncentered through-origin `noconstant` OLS, `[fw|aw|pw]` weights (`[iw]` ->
//! `_rc = 199`), exact base/collinear dropping, and `vce(ols|robust|cluster|hc2|hc3)` with
//! full StataNow/SE 19.5 parity.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use rustata_mata::dense;

use crate::commands::{extract_if_in, parse_options, split_options_relocated};
use crate::dataset::StataDataset;
use crate::dataset::ts_ops::{is_ts_column_name, with_ts_columns};
use crate::estimation::design_column::{ColumnRef, DesignColumn, write_centered};
use crate::estimation::factor::{
    BorrowedDesignMatrix, DesignColumnView, FactorAtom, ParsedTermList, borrow_finite_column,
    expand_design_matrix_borrowed, expand_design_matrix_of_regress,
};
use crate::estimation::gram::{self, RegressScreen, solve_ols_by_class};
use crate::estimation::group_numbers::number_rows;
use crate::estimation::ml_common::{screen_class, sym_invsym_pivoted};
use crate::estimation::product_factor::MIN_LISTED;
use crate::estimation::result::{EstimationResult, PredictionLink, UNSCALED_INVERSE};
use crate::estimation::row_groups::{Design, FewPlaces, RowGroups};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, build_estimation_sample, extract_weight_clause,
};
use crate::estimation::xtreg::eigenvalue_rank;
use crate::session::{
    EstimationSnapshot, MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar,
    StataSession,
};

pub(crate) mod cluster_hc;

use cluster_hc::ClusterHc;

/// Variance-covariance estimator for `regress`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegressVce {
    Ols,
    Robust,
    Hc2,
    Hc3,
    Cluster(String),
    ClusterHc(ClusterHc),
    Jackknife(crate::estimation::ml_common::JackknifeOpts),
}

impl RegressVce {
    /// The cluster variable, except for the one of `vce(jackknife)`.
    fn cluster(&self) -> Option<&String> {
        match self {
            Self::Cluster(var) | Self::ClusterHc(ClusterHc { var, .. }) => Some(var),
            _ => None,
        }
    }
}

/// Pre-parsed `regress` specification cached per `BlockItem` (`OPT-23`), valid while the
/// dataset's `schema` epoch and `varabbrev` setting are unchanged (no time-series columns).
#[derive(Debug, Clone)]
pub(crate) struct ParsedRegressPlan {
    pub(crate) depvar: String,
    pub(crate) depvar_omitted: bool,
    pub(crate) parsed_rhs: crate::estimation::factor::ParsedTermList,
    pub(crate) effective_vce: RegressVce,
    pub(crate) vce_macro_override: Option<String>,
    pub(crate) noconstant: bool,
    pub(crate) hascons: bool,
    pub(crate) tsscons: bool,
    pub(crate) level: Option<f64>,
    pub(crate) display: crate::estimation::result::DisplayOptions,
    table: TableStyle,
    pub(crate) sample_spec: SampleRoleSpec,
    pub(crate) weight: Option<crate::estimation::sample::WeightSpec>,
    pub(crate) cmdline: String,
}

/// Parsed `regress` options shared by [`try_compile_regress_plan`] and [`exec_regress_inner`].
struct ParsedRegressOptions {
    noconstant: bool,
    saw_noconstant: bool,
    hascons: bool,
    tsscons: bool,
    vce: Option<RegressVce>,
    explicit_vce_opt: Option<RegressVce>,
    vce_macro_override: Option<String>,
    bare_hc_only: bool,
    disallow_replay: bool,
    /// Raised only once the variable list is known to be valid.
    deferred_err: Option<SessionError>,
    level: Option<f64>,
    display: crate::estimation::result::DisplayOptions,
    table: TableStyle,
    depname: Option<String>,
}

/// The options that change the coefficient table.
#[derive(Debug, Clone, Default)]
struct TableStyle {
    /// Every option given, by its full name.
    given: Vec<&'static str>,
    /// `cformat()`, `pformat()` and `sformat()`.
    formats: [Option<String>; 3],
    eform: bool,
    eform_title: Option<String>,
}

impl TableStyle {
    fn has(&self, name: &str) -> bool {
        self.given.contains(&name)
    }

    /// Whether [`show_table`] has to write the table.
    fn is_special(&self) -> bool {
        let special = [
            "coeflegend",
            "selegend",
            "noci",
            "nopvalues",
            "nobaselevels",
            "noomitted",
            "noemptycells",
            "plus",
        ];
        special.iter().any(|name| self.has(name)) || self.formats.iter().any(Option::is_some)
    }
}

/// What an r(198) for an option given twice does. Black-box Stata 19.5: it leaves `r()` alone only
/// for the options of the coefficient table.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Twice {
    KeepsR,
    ClearsR,
    Allowed,
}
use Twice::{Allowed, ClearsR, KeepsR};

/// Whether residuals are only rounding. Black-box Stata 19.5: `regress` and `areg` then post zeros and
/// no `e(ll)`; a robust `e(V)` stays as it is. In this form the limit is 9.9365e-15 of `tss`, not 1e-14.
pub(crate) fn is_exact_fit(rss: f64, tss: f64) -> bool {
    rss <= 0.0 || (tss > 0.0 && 1.0 - rss / tss > 1.0 - 1e-14)
}

/// The options without an argument and their shortest forms, lowercase only (black-box Stata 19.5).
const SWITCHES: &[(&str, usize, Twice)] = &[
    ("noconstant", 3, Allowed),
    ("constant", 1, Allowed),
    ("hascons", 1, ClearsR),
    ("tsscons", 7, ClearsR),
    ("hc2", 2, ClearsR),
    ("hc3", 3, ClearsR),
    ("robust", 1, ClearsR),
    ("beta", 1, ClearsR),
    ("nobeta", 3, Allowed),
    ("mse1", 2, ClearsR),
    ("plus", 4, ClearsR),
    ("noplus", 6, Allowed),
    ("noheader", 3, ClearsR),
    ("header", 2, Allowed),
    ("notable", 5, ClearsR),
    ("table", 3, Allowed),
    ("cnsreport", 4, Allowed),
    ("baselevels", 4, KeepsR),
    ("nobaselevels", 6, Allowed),
    ("allbaselevels", 7, KeepsR),
    ("noallbaselevels", 9, Allowed),
    ("omitted", 4, KeepsR),
    ("noomitted", 6, Allowed),
    ("emptycells", 5, KeepsR),
    ("noemptycells", 7, Allowed),
    ("fvlabel", 5, KeepsR),
    ("nofvlabel", 7, Allowed),
    ("noci", 4, KeepsR),
    ("nopvalues", 4, KeepsR),
    ("coeflegend", 5, KeepsR),
    ("nocoeflegend", 7, Allowed),
    ("selegend", 8, KeepsR),
    ("noselegend", 10, Allowed),
    ("vsquish", 7, KeepsR),
    ("novsquish", 9, Allowed),
    ("lstretch", 4, KeepsR),
    ("nolstretch", 6, Allowed),
];

/// The options of the display with an argument.
const SETTINGS: &[(&str, usize, Twice)] = &[
    ("level", 1, KeepsR),
    ("cformat", 2, KeepsR),
    ("pformat", 2, KeepsR),
    ("sformat", 2, KeepsR),
    ("fvwrap", 6, KeepsR),
    ("fvwrapon", 8, KeepsR),
    ("eform", 2, ClearsR),
    ("depname", 3, ClearsR),
];

/// Options that exclude each other, and what that r(198) does to `r()`.
const CONFLICTS: &[(&str, &str, Twice)] = &[
    ("baselevels", "nobaselevels", KeepsR),
    ("allbaselevels", "nobaselevels", KeepsR),
    ("allbaselevels", "noallbaselevels", KeepsR),
    ("omitted", "noomitted", KeepsR),
    ("emptycells", "noemptycells", KeepsR),
    ("fvlabel", "nofvlabel", KeepsR),
    ("noci", "nopvalues", KeepsR),
    ("coeflegend", "selegend", KeepsR),
    ("beta", "nobeta", ClearsR),
    ("plus", "noplus", ClearsR),
    ("lstretch", "nolstretch", ClearsR),
];

/// Parse the options. `clear_r` runs before the errors that clear `r()`; `set_level` is `c(level)`.
fn parse_regress_options(
    opts_raw: &str,
    set_level: f64,
    mut clear_r: impl FnMut(),
) -> Result<ParsedRegressOptions, (SessionError, bool)> {
    use crate::runtime::ado_loader::strip_enclosing_quotes;
    let opts = parse_options(opts_raw).map_err(|e| (e, false))?;

    let mut cluster_opt: Option<String> = None;
    let mut empty_cluster_count = 0usize;
    let mut raw_vces: Vec<String> = Vec::new();
    let mut level: Option<f64> = None;
    let mut table = TableStyle::default();
    let mut depname: Option<String> = None;
    let mut deferred_err: Option<SessionError> = None;
    // An error in an option of the table comes behind one in `vce()`.
    let mut table_err: Option<SessionError> = None;
    let mut level_again = false;

    for opt in opts {
        let raw = opt.raw_name.as_str();
        let arg = opt.arg.as_deref().map(str::trim);
        let not_allowed =
            || SessionError::syntax(format!("option {} not allowed on regress", opt.raw_name));
        let options = if arg.is_none() { SWITCHES } else { SETTINGS };
        if let Some(&(name, _, twice)) = options
            .iter()
            .find(|(name, min, _)| raw.len() >= *min && name.starts_with(raw))
        {
            if name == "level" && table.has(name) {
                // Black-box Stata 19.5: the first `level()` holds, and one more may repeat the
                // level that is set.
                let text = arg.unwrap_or("");
                if level_again {
                    deferred_err.get_or_insert_with(not_allowed);
                } else if !text.is_empty() && text.parse() != Ok(set_level) {
                    table_err.get_or_insert_with(not_allowed);
                }
                level_again = true;
                continue;
            }
            if table.has(name) {
                let err = SessionError::syntax(format!("option {name} specified more than once"));
                match twice {
                    KeepsR => _ = table_err.get_or_insert(err),
                    ClearsR => _ = deferred_err.get_or_insert(err),
                    Allowed => {}
                }
                continue;
            }
            table.given.push(name);
            let text = strip_enclosing_quotes(arg.unwrap_or("")).trim();
            if text.is_empty() && (name != "level" || arg == Some("")) {
                continue;
            }
            let mut check = |is_valid: bool, rc: i32| {
                if !is_valid {
                    let message = format!("option {name}() incorrectly specified");
                    table_err.get_or_insert(SessionError::runtime(rc, message));
                }
            };
            match name {
                "level" => match crate::estimation::result::parse_level_option(arg) {
                    Ok(value) => level = Some(value),
                    Err(err) => _ = table_err.get_or_insert(err),
                },
                "cformat" | "pformat" | "sformat" => {
                    use crate::runtime::expr_ext::{
                        DisplayFormat, NumericKind, parse_display_format,
                    };
                    let is_valid = match parse_display_format(text) {
                        Some(DisplayFormat::Numeric {
                            kind,
                            width,
                            decimals,
                            comma,
                            ..
                        }) => decimals < width && !(comma && kind == NumericKind::Exponential),
                        Some(DisplayFormat::Time { .. }) => !text.contains(char::is_whitespace),
                        _ => false,
                    };
                    check(is_valid, 7);
                    let kind = ["cformat", "pformat", "sformat"]
                        .iter()
                        .position(|n| *n == name);
                    table.formats[kind.unwrap_or(0)] = Some(text.to_string());
                }
                "fvwrap" => {
                    let lines = arg.and_then(|a| a.parse::<f64>().ok()).unwrap_or(-1.0);
                    check(lines.fract() == 0.0 && (0.0..=2e9).contains(&lines), 198);
                }
                "fvwrapon" => {
                    let is_word = "width".starts_with(text) || "word".starts_with(text);
                    check(is_word && text.len() > 1, 198);
                }
                "eform" => {
                    table.eform = true;
                    table.eform_title = Some(text.to_string());
                }
                "depname" if text.contains(char::is_whitespace) => {
                    deferred_err.get_or_insert_with(not_allowed);
                }
                "depname" => depname = Some(text.to_string()),
                _ => {}
            }
        } else if opt.name == "vce" {
            let Some(arg) = arg else {
                clear_r();
                return Err((SessionError::syntax("vce() requires an argument"), false));
            };
            raw_vces.push(arg.to_string());
        } else if let Some(cvar) = arg
            && "cluster".starts_with(&opt.name)
            && raw.len() >= 2
        {
            if cluster_opt.is_some() {
                // Black-box Stata 19.5: empty `cluster()` is a no-op before any non-empty
                // `cluster(cvar)`, but `cluster(cvar) cluster()` is `r(198)`.
                clear_r();
                return Err((
                    SessionError::syntax("multiple vce specifications not allowed"),
                    false,
                ));
            }
            if cvar.is_empty() {
                empty_cluster_count += 1;
            } else {
                cluster_opt = Some(cvar.to_string());
            }
        } else {
            deferred_err.get_or_insert_with(not_allowed);
        }
    }
    for (one, other, what) in CONFLICTS {
        if table.has(one) && table.has(other) {
            let message = format!("options {one} and {other} may not be combined");
            let place = if *what == KeepsR {
                &mut table_err
            } else {
                &mut deferred_err
            };
            place.get_or_insert(SessionError::syntax(message));
        }
    }
    let mut display = crate::estimation::result::DisplayOptions {
        noheader: table.has("noheader"),
        notable: table.has("notable"),
        eform: table.eform,
    };
    let saw_noconstant = table.has("noconstant");
    let saw_constant = table.has("constant");
    let hascons = table.has("hascons");
    let tsscons = table.has("tsscons");
    let saw_hc2 = table.has("hc2");
    let saw_hc3 = table.has("hc3");
    let saw_robust = table.has("robust");

    // A legend replaces the coefficient table, and `eform()` then changes nothing (black-box
    // Stata 19.5). `notable` hides both.
    if table.has("coeflegend") || table.has("selegend") {
        display.eform = false;
        table.eform = false;
        table.eform_title = None;
    }

    let vce_refs: Vec<&str> = raw_vces.iter().map(String::as_str).collect();
    let leading_empty_vce = raw_vces.first().is_some_and(String::is_empty);
    let mut deferred_vce_err: Option<SessionError> = None;
    let peeled = match crate::estimation::ml_common::peel_vce_layers(
        &vce_refs,
        crate::estimation::ml_common::VceCmdKind::Regress,
        "regress",
    ) {
        Ok(v) => v,
        Err(ve) => {
            if leading_empty_vce && !ve.clear_e {
                deferred_vce_err = Some(ve.err);
                crate::estimation::ml_common::ParsedLayerVce::Default
            } else {
                if ve.clear_e || raw_vces.len() == 1 || raw_vces.iter().any(String::is_empty) {
                    clear_r();
                }
                return Err((ve.err, ve.clear_e));
            }
        }
    };

    let mut vce_opt: Option<RegressVce> = match peeled {
        crate::estimation::ml_common::ParsedLayerVce::Default => None,
        crate::estimation::ml_common::ParsedLayerVce::ExplicitModel => Some(RegressVce::Ols),
        crate::estimation::ml_common::ParsedLayerVce::Robust => Some(RegressVce::Robust),
        crate::estimation::ml_common::ParsedLayerVce::Hc2 => Some(RegressVce::Hc2),
        crate::estimation::ml_common::ParsedLayerVce::Hc3 => Some(RegressVce::Hc3),
        crate::estimation::ml_common::ParsedLayerVce::Cluster(cv) => Some(RegressVce::Cluster(cv)),
        crate::estimation::ml_common::ParsedLayerVce::ClusterHc(mut hc) => {
            // Black-box Stata 19.5: the same kind once more as an option changes only `e(V_modelbased)`.
            let is_other = (saw_hc2 || saw_hc3) && (saw_hc2, saw_hc3) != (!hc.hc3, hc.hc3);
            if is_other || table.has("mse1") {
                let text = "vce(hc2|hc3 clustvar) with mse1 or another of the options hc2 and hc3";
                return Err((SessionError::not_implemented(text), false));
            }
            hc.is_repeated = saw_hc2 || saw_hc3;
            Some(RegressVce::ClusterHc(hc))
        }
        crate::estimation::ml_common::ParsedLayerVce::Jackknife(jk) => {
            Some(RegressVce::Jackknife(jk))
        }
        crate::estimation::ml_common::ParsedLayerVce::DeferredBinaryVceConflict(_) => {
            unreachable!("DeferredBinaryVceConflict only returned for binary MLE")
        }
    };
    if saw_robust && vce_opt.is_some() {
        let err = SessionError::syntax("multiple vce specifications not allowed");
        if leading_empty_vce {
            deferred_vce_err.get_or_insert(err);
        } else {
            return Err((err, false));
        }
    }
    if let Some(cv) = &cluster_opt {
        match &mut vce_opt {
            Some(RegressVce::Jackknife(jk)) => {
                if saw_robust {
                    return Err((
                        SessionError::syntax("multiple vce specifications not allowed"),
                        false,
                    ));
                }
                jk.standalone_cluster = Some(cv.clone());
                if empty_cluster_count >= 2 && jk.base_jackknife.is_none() {
                    jk.base_cluster_only = true;
                }
            }
            Some(_) => {
                let err = SessionError::syntax("multiple vce specifications not allowed");
                if leading_empty_vce {
                    deferred_vce_err.get_or_insert(err);
                } else {
                    return Err((err, false));
                }
            }
            None => {}
        }
    }
    let explicit_vce_opt = vce_opt.clone();

    if let Some(RegressVce::Jackknife(jk)) = &mut vce_opt {
        // Black-box Stata 19.5 on `regress ..., vce(jackknife)`: 4+ empty `cluster()` or 3+
        // empty `cluster()` before `cluster(cl)` fail with `r(198)` after outer varlist/sample
        // checks and clear `e()`.
        if empty_cluster_count >= 4 || (empty_cluster_count >= 3 && cluster_opt.is_some()) {
            jk.deferred_base_err
                .get_or_insert((198, "multiple vce specifications not allowed".to_string()));
        }
    } else if empty_cluster_count >= 3 || (empty_cluster_count >= 2 && cluster_opt.is_some()) {
        let err = SessionError::syntax("multiple vce specifications not allowed");
        if leading_empty_vce {
            deferred_vce_err.get_or_insert(err);
        } else {
            return Err((err, false));
        }
    }

    let mut vce = if let Some(v) = vce_opt {
        Some(v)
    } else if let Some(c) = &cluster_opt {
        Some(RegressVce::Cluster(c.clone()))
    } else if saw_robust {
        Some(RegressVce::Robust)
    } else {
        None
    };
    let mut vce_macro_override: Option<String> = if matches!(vce, Some(RegressVce::Jackknife(_))) {
        if empty_cluster_count == 2 && cluster_opt.is_some() {
            // Black-box Stata 19.5: `jackknife` peels one `cluster()` and forwards
            // `cluster() cluster(cl)` to base `regress`, posting `e(vce) = "ols"` on `PreRep`.
            Some("ols".to_string())
        } else {
            None
        }
    } else if empty_cluster_count == 1 && cluster_opt.is_some() {
        // Black-box Stata 19.5: `regress ..., cluster() cluster(cl)` computes clustered VCE and
        // `e(clustvar) = "cl"`, `e(vcetype) = "Robust"`, while leaving `e(vce) = "ols"`.
        Some("ols".to_string())
    } else {
        None
    };
    let mut bare_hc_only = false;

    // Black-box Stata 19.5 standalone `hc2` / `hc3` precedence:
    // - Combining `hc2` with `vce(hc2)`, `hc3` with `vce(hc3)`, or either with `vce(cluster)` is
    //   r(198) (deferred until after outer varlist/sample checks and clearing `e()` when forwarded
    //   inside `vce(jackknife)`).
    // - Bare `cluster()` or `robust` overrides standalone `hc2`/`hc3`.
    // - Otherwise standalone `hc2`/`hc3` takes effect over `vce(ols)`/`vce(robust)`; `hc2 hc3`
    //   (either order) uses HC2 and stores `e(vce) = "hc2 hc3"`; `hc3 vce(hc2)` computes HC2 and
    //   stores `e(vce) = "hc3"`.
    if (saw_hc2 || saw_hc3) && !matches!(vce, Some(RegressVce::ClusterHc(_))) {
        if let Some(RegressVce::Jackknife(jk)) = &mut vce {
            use crate::estimation::ml_common::JackknifeBaseVce;
            let leaf = jk.leaf_mut();
            if (leaf.base_cluster.is_some() && leaf.base_cluster_from_vce)
                || (saw_hc2 && leaf.base_vce == JackknifeBaseVce::Hc2)
                || (saw_hc3 && leaf.base_vce == JackknifeBaseVce::Hc3)
            {
                leaf.deferred_base_err.get_or_insert((
                    198,
                    "options vce() and hc2/hc3 may not be combined".to_string(),
                ));
            } else if leaf.base_cluster.is_none() && cluster_opt.is_none() && !saw_robust {
                let had_explicit = leaf.base_vce != JackknifeBaseVce::Default;
                let prev_base_vce = leaf.base_vce;
                if saw_hc2 && saw_hc3 {
                    vce_macro_override = Some("hc2 hc3".to_string());
                } else if saw_hc3 && prev_base_vce == JackknifeBaseVce::Hc2 {
                    vce_macro_override = Some("hc3".to_string());
                }
                leaf.base_vce = if saw_hc2 || prev_base_vce == JackknifeBaseVce::Hc2 {
                    JackknifeBaseVce::Hc2
                } else {
                    JackknifeBaseVce::Hc3
                };
                leaf.base_bare_hc_only = !had_explicit;
            }
        } else {
            if matches!(explicit_vce_opt, Some(RegressVce::Cluster(_)))
                || (saw_hc2 && matches!(explicit_vce_opt, Some(RegressVce::Hc2)))
                || (saw_hc3 && matches!(explicit_vce_opt, Some(RegressVce::Hc3)))
            {
                let err = SessionError::syntax("options vce() and hc2/hc3 may not be combined");
                if leading_empty_vce {
                    deferred_vce_err.get_or_insert(err);
                } else {
                    return Err((err, false));
                }
            }
            if cluster_opt.is_none() && !saw_robust {
                let eff = if saw_hc2 || matches!(explicit_vce_opt, Some(RegressVce::Hc2)) {
                    RegressVce::Hc2
                } else {
                    RegressVce::Hc3
                };
                if saw_hc2 && saw_hc3 {
                    vce_macro_override = Some("hc2 hc3".to_string());
                } else if saw_hc3 && matches!(explicit_vce_opt, Some(RegressVce::Hc2)) {
                    vce_macro_override = Some("hc3".to_string());
                }
                vce = Some(eff);
                bare_hc_only = explicit_vce_opt.is_none();
            }
        }
    }

    if let Some(err) = table_err {
        return Err((err, false));
    }
    // Black-box Stata 19.5: `hascons` overrides `noconstant`/`constant`, and `constant` overrides
    // `noconstant` regardless of option order; on replay, combining `constant` and `noconstant` is
    // r(198).
    let noconstant = saw_noconstant && !saw_constant && !hascons;
    let disallow_replay = deferred_err.is_some()
        || table.has("mse1")
        || table.has("depname")
        || vce.is_some()
        || !raw_vces.is_empty()
        || empty_cluster_count > 0
        || hascons
        || tsscons
        || saw_hc2
        || saw_hc3
        || (saw_constant && saw_noconstant);

    Ok(ParsedRegressOptions {
        noconstant,
        saw_noconstant,
        hascons,
        tsscons,
        vce,
        explicit_vce_opt,
        vce_macro_override,
        bare_hc_only,
        disallow_replay,
        deferred_err: deferred_vce_err.or(deferred_err),
        level,
        display,
        table,
        depname,
    })
}

/// Finish the display of a fit or a replay: what the options still change after the usual one.
fn finish_display(
    session: &mut StataSession,
    level: f64,
    style: &TableStyle,
    notable: bool,
) -> Result<(), SessionError> {
    if !notable && style.is_special() {
        let is_legend = style.has("coeflegend") || style.has("selegend");
        if style.has("beta") && !is_legend && (style.has("noci") || style.has("nopvalues")) {
            // Black-box Stata 19.5: the table refuses this, so the new fit stays in `e()`.
            session.r_returns_mut().clear();
            session.clear_displayed_etable();
            return Err(SessionError::option_not_allowed("beta"));
        }
        return show_table(session, level, style);
    }
    if style.eform_title.is_some() {
        session.set_displayed_etable_eform_title(style.eform_title.clone());
    }
    if style.has("vsquish") {
        session.set_displayed_etable_vsquish(true);
    }
    if style.has("beta") {
        session.set_displayed_etable_beta(true);
    }
    // `putdocx table name = etable` does not follow these yet.
    if ["baselevels", "allbaselevels", "nofvlabel"]
        .iter()
        .any(|name| style.has(name))
    {
        session.clear_displayed_etable();
    }
    Ok(())
}

/// The coefficient table of [`TableStyle::is_special`]: without some columns or rows, in other
/// formats, or with how to write each coefficient (`_b[x]`) in place of its statistics.
/// Black-box Stata 19.5: `r()` is that of the usual table all the same.
fn show_table(
    session: &mut StataSession,
    level: f64,
    style: &TableStyle,
) -> Result<(), SessionError> {
    let Some(est) = session.active_estimation().cloned() else {
        return Ok(());
    };
    let shown = session.output_enabled();
    session.set_output_enabled(false);
    let display = crate::estimation::result::DisplayOptions {
        eform: style.eform,
        ..Default::default()
    };
    let replayed = est.replay_display_as(session, "regress", level, display);
    session.set_output_enabled(shown);
    replayed?;
    // `putdocx table name = etable` would write the usual table.
    session.clear_displayed_etable();
    let Some(table) = session.r_returns().get_matrix("table").filter(|_| shown) else {
        return Ok(());
    };
    let legend = [("coeflegend", "_b"), ("selegend", "_se")]
        .into_iter()
        .find_map(|(name, how)| style.has(name).then_some(how));
    // Title, row of `r(table)`, format, width, and decimals without a format.
    let title = style.eform_title.as_deref().unwrap_or("Coefficient");
    let mut columns = vec![(title.to_string(), 0, 0, 11, 6)];
    if legend.is_none() {
        columns.push(("Std. err.".to_string(), 1, 0, 11, 6));
        if !style.has("nopvalues") {
            columns.push(("t".to_string(), 2, 2, 7, 2));
            columns.push(("P>|t|".to_string(), 3, 1, 6, 3));
        }
        if !style.has("noci") {
            columns.push((format!("[{level}% conf."), 4, 0, 12, 6));
            columns.push(("interval]".to_string(), 5, 0, 10, 6));
        }
    }
    let cell = |&(_, row, format, width, decimals): &(String, usize, usize, usize, usize), j| {
        let text = match table.values[row * table.cols + j] {
            MatrixCell::Missing(missing) => missing.as_str().to_string(),
            MatrixCell::Finite(value) => style.formats[format]
                .as_deref()
                .and_then(|f| {
                    let value = crate::dataset::StataNum::from_f64(value);
                    crate::runtime::expr_ext::format_display(value, f)
                })
                .unwrap_or_else(|| format!("{value:.decimals$}")),
        };
        format!(" {text:>width$}")
    };
    let mut titles = format!("{:>13} |", est.depvar);
    for (title, _, _, width, _) in &columns {
        titles.push_str(&format!(" {title:>width$}"));
    }
    if legend.is_some() {
        titles.push_str("  Legend");
    }
    let rule = "-".repeat(78);
    let cross = format!("{}+{}", "-".repeat(14), "-".repeat(63));
    let mut lines = vec![String::new(), rule.clone(), titles, cross.clone()];
    for (j, (_, name)) in table.col_stripes.iter().enumerate() {
        let (tag, is_hidden) = match est.design.columns.get(j) {
            Some(column) if column.is_base => ("  (base)", style.has("nobaselevels")),
            Some(column) if column.is_empty => ("  (empty)", style.has("noemptycells")),
            Some(column) if column.is_omitted => ("  (omitted)", style.has("noomitted")),
            _ => ("", false),
        };
        if is_hidden {
            continue;
        }
        let mut line = format!("{name:>13} |{}", cell(&columns[0], j));
        if let Some(how) = legend {
            line.push_str(&format!("  {how}[{name}]{tag}"));
        } else if tag.is_empty() {
            line.extend(columns[1..].iter().map(|column| cell(column, j)));
        } else {
            line.push_str(tag);
        }
        lines.push(line);
    }
    lines.push(if style.has("plus") { cross } else { rule });
    let has_banner = est
        .macros
        .get("vcetype")
        .is_some_and(|text| !text.is_empty());
    let r = session.r_returns_mut();
    for (name, value) in [
        ("has_cnotes", 0.0),
        ("has_legend", f64::from(u8::from(legend.is_some()))),
        (
            "k_ctitles",
            if has_banner && legend.is_none() {
                2.0
            } else {
                1.0
            },
        ),
    ] {
        r.set_scalar(format!("PT_{name}"), StataScalar::from_f64(value));
    }
    for line in lines {
        session.write_output_line(&line);
    }
    Ok(())
}

/// Apply `depname()` to the posted fit. Black-box Stata 19.5: a bad name clears `e()`.
fn set_depname(session: &mut StataSession, name: &str) -> Result<(), SessionError> {
    let Some(mut est) = session.active_estimation().cloned() else {
        return Ok(());
    };
    let (ops, plain) = name.rsplit_once('.').unwrap_or(("", name));
    let is_operator = |op: &str| {
        !op.starts_with(|c: char| c.is_ascii_digit())
            && op
                .chars()
                .all(|c| c.is_ascii_digit() || "LFDSlfds".contains(c))
    };
    if !ops.split('.').all(is_operator) || !crate::commands::is_valid_stata_name_syntax(plain) {
        session.clear_estimation();
        return Err(SessionError::syntax(format!("depname({name}) invalid")));
    }
    est.depvar = name.to_string();
    est.macros.insert("depvar".to_string(), name.to_string());
    session.e_returns_mut().set_macro("depvar", name);
    session.set_active_estimation(Some(est));
    Ok(())
}

/// Intermediate non-jackknife VCE state produced by [`pre_check_regress_vce_before_varlist`]
/// and completed after varlist validation by [`finalize_regress_vce_after_varlist`].
enum PreCheckedRegressVce {
    Resolved(RegressVce),
    /// Tokens from explicit `vce(cluster ...)` already individually resolved via
    /// `resolve_vce_cluster_var` BEFORE varlist validation; arity (`len == 1`) is enforced AFTER.
    FromVceCluster(Vec<String>),
    /// Raw argument from standalone `cluster(...)`; fully expanded & arity-checked AFTER varlist.
    FromStandaloneCluster(String),
}

/// Phase 1 (BEFORE varlist validation) of non-jackknife `regress` weight-vs-VCE and `_vce_parse`
/// checks, matching Stata 19.5 precedence:
/// - `[pw]` + explicit `vce(ols|hc3)` -> `r(198)`,
/// - `[pw]` overrides bare `hc2`/`hc3` or default `ols` -> `vce(robust)`,
/// - explicit `vce(cluster tok1 tok2 ...)` validates EVERY token via `resolve_vce_cluster_var`
///   (`r(111)` / `r(101)` / `r(198)` BEFORE varlist), deferring the `len == 1` check (`r(198)`)
///   and standalone `cluster(...)` resolution until AFTER varlist validation.
fn pre_check_regress_vce_before_varlist(
    session: &StataSession,
    weight: Option<&crate::estimation::sample::WeightSpec>,
    mut vce: Option<RegressVce>,
    explicit_vce_opt: Option<&RegressVce>,
    mut vce_macro_override: Option<String>,
    bare_hc_only: bool,
) -> Result<(PreCheckedRegressVce, Option<String>), SessionError> {
    if let Some(w) = weight {
        match w.kind {
            WeightKind::Importance => {
                if matches!(vce, Some(RegressVce::Jackknife(_))) {
                    return Err(SessionError::not_implemented(
                        "iweight with vce(jackknife) is not implemented for regress",
                    ));
                }
            }
            WeightKind::Probability => {
                // Black-box Stata 19.5: `[pw]` always rejects explicit `vce(ols)` / `vce(hc3)`
                // (even paired with standalone `hc2`), overrides standalone `hc2`/`hc3` to
                // `vce(robust)`, and accepts `hc3 vce(robust)` / `hc2 vce(robust)` / `hc3 vce(hc2)`
                // as well as `vce(jackknife)`.
                if matches!(explicit_vce_opt, Some(RegressVce::Ols | RegressVce::Hc3))
                    || matches!(&explicit_vce_opt, Some(RegressVce::ClusterHc(hc)) if hc.hc3)
                {
                    return Err(SessionError::runtime(
                        198,
                        "pweight not allowed with vce(ols) or vce(hc3)",
                    ));
                }
                if bare_hc_only {
                    vce = Some(RegressVce::Robust);
                    vce_macro_override = None;
                } else if vce.is_none() {
                    vce = Some(RegressVce::Robust);
                }
            }
            WeightKind::Analytic => {
                if matches!(vce, Some(RegressVce::Jackknife(_))) {
                    return Err(SessionError::runtime(101, "aweight not allowed"));
                }
            }
            WeightKind::Frequency => {}
        }
    }
    let cluster_from_vce = matches!(explicit_vce_opt, Some(RegressVce::Cluster(_)));
    let pre = match vce.unwrap_or(RegressVce::Ols) {
        RegressVce::Cluster(raw) => {
            if cluster_from_vce {
                let mut resolved = Vec::new();
                for tok in raw.split_whitespace() {
                    resolved.push(crate::estimation::ml_common::resolve_vce_cluster_var(
                        session.dataset(),
                        tok,
                    )?);
                }
                PreCheckedRegressVce::FromVceCluster(resolved)
            } else {
                PreCheckedRegressVce::FromStandaloneCluster(raw)
            }
        }
        RegressVce::ClusterHc(mut hc) => {
            if session.in_by_group {
                let text = "vce(hc2|hc3 clustvar) may not be combined with by";
                return Err(SessionError::runtime(190, text));
            }
            let dataset = session.dataset();
            hc.var = crate::estimation::ml_common::resolve_vce_cluster_var(dataset, &hc.var)?;
            PreCheckedRegressVce::Resolved(RegressVce::ClusterHc(hc))
        }
        other => PreCheckedRegressVce::Resolved(other),
    };
    Ok((pre, vce_macro_override))
}

/// Phase 2 (AFTER varlist validation) of non-jackknife `regress` cluster VCE resolution.
fn finalize_regress_vce_after_varlist(
    session: &StataSession,
    pre: PreCheckedRegressVce,
) -> Result<RegressVce, SessionError> {
    match pre {
        PreCheckedRegressVce::Resolved(v) => Ok(v),
        PreCheckedRegressVce::FromVceCluster(mut resolved) => {
            if resolved.len() > 1 {
                return Err(SessionError::not_implemented(
                    "multi-way vce(cluster ...) is not implemented for regress",
                ));
            }
            if resolved.is_empty() {
                return Err(SessionError::syntax(
                    "vce(cluster clustvar) expects a cluster variable",
                ));
            }
            Ok(RegressVce::Cluster(resolved.remove(0)))
        }
        PreCheckedRegressVce::FromStandaloneCluster(cvar) => {
            // Black-box Stata 19.5: standalone `regress ..., cluster(<raw>)` joins spaced
            // ranges (e.g. `cluster(cl - cl)`) and expands wildcards (`*`, `?`, `~`),
            // returning `r(198)` for any missing, ambiguous, or multi-variable expansion.
            let tokens: Vec<String> = cvar.split_whitespace().map(str::to_string).collect();
            let expanded =
                crate::estimation::ml_common::expand_jackknife_clusters(session.dataset(), &tokens)
                    .map_err(|_| SessionError::syntax("cluster() invalid"))?;
            if expanded.len() != 1 {
                return Err(SessionError::syntax(
                    "regress cluster() accepts a single cluster variable",
                ));
            }
            Ok(RegressVce::Cluster(
                expanded.into_iter().next().expect("checked len == 1"),
            ))
        }
    }
}

/// Try to parse a macro-free `regress` statement into a reusable [`ParsedRegressPlan`].
/// Returns `Ok(None)` if the statement uses time-series operators (fall back to full `exec_regress`).
pub(crate) fn try_compile_regress_plan(
    session: &StataSession,
    rest: &str,
) -> Result<Option<ParsedRegressPlan>, SessionError> {
    let (main_raw, opts_raw) = split_options_relocated(rest)?;
    let main_raw = main_raw.as_ref();
    // A plan is kept for a later `c(level)`: `NAN` leaves a second `level()` to `exec_regress`.
    let parsed_opts = match parse_regress_options(opts_raw.as_ref(), f64::NAN, || {}) {
        Ok(o) if o.deferred_err.is_none() && o.depname.is_none() && !o.table.has("mse1") => o,
        Ok(_) => return Ok(None),
        Err((_, true)) => return Ok(None),
        Err((e, false)) => return Err(e),
    };

    let (body_no_weight, weight) = extract_weight_clause(main_raw)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_weight)?;
    let varlist_trimmed = varlist_raw.trim();
    if varlist_trimmed.is_empty()
        || parsed_opts.table.is_special()
        || matches!(parsed_opts.vce, Some(RegressVce::Jackknife(_)))
    {
        // Defer replay (`regress`, `regress, level(90)`, etc.), special tables and
        // `vce(jackknife)` (which checks outer sample emptiness before
        // weight/arity/inner-cluster validation) to `exec_regress`.
        return Ok(None);
    }
    crate::estimation::ml_common::validate_syntax_if_in_weight(
        session,
        if_expr.as_deref(),
        in_range.as_ref(),
        weight.as_ref(),
    )?;
    let (pre_vce, vce_macro_override) = pre_check_regress_vce_before_varlist(
        session,
        weight.as_ref(),
        parsed_opts.vce,
        parsed_opts.explicit_vce_opt.as_ref(),
        parsed_opts.vce_macro_override,
        parsed_opts.bare_hc_only,
    )?;

    let Some(parsed_vl) = crate::estimation::ml_common::parse_and_validate_varlist_ltr_no_ts(
        session.dataset(),
        varlist_trimmed,
        false,
    )?
    else {
        return Ok(None);
    };
    let effective_vce = finalize_regress_vce_after_varlist(session, pre_vce)?;
    let parsed_rhs = parsed_vl.rhs;
    let rhs_vars = parsed_rhs.referenced_variables();
    let (depvar, depvar_omitted) =
        crate::estimation::ml_common::extract_depvar_from_term(&parsed_vl.dep_term, false, true)?;
    if parsed_opts.table.has("beta")
        && (matches!(effective_vce, RegressVce::Cluster(_))
            || matches!(&effective_vce, RegressVce::Jackknife(jk) if jk.base_cluster.is_some()))
    {
        return Err(SessionError::runtime(
            184,
            "options beta and vce(cluster) may not be combined",
        ));
    }
    let mut required_numeric_vars = vec![depvar.clone()];
    required_numeric_vars.extend(rhs_vars);
    if required_numeric_vars.iter().any(|name| {
        session
            .dataset()
            .variable(name)
            .is_some_and(|v| !v.storage_type().is_numeric())
    }) {
        // Defer non-categorical string varlists to `exec_regress_inner` (`r(2000)` clearing `e()`).
        return Ok(None);
    }
    let mut required_any_type_vars = Vec::new();
    match &effective_vce {
        RegressVce::Cluster(cvar) | RegressVce::ClusterHc(ClusterHc { var: cvar, .. }) => {
            required_any_type_vars.push(cvar.clone());
        }
        RegressVce::Jackknife(jk) => {
            if jk.cluster.iter().any(|v| is_ts_column_name(v)) {
                return Ok(None);
            }
            if let Some(bc) = &jk.base_cluster {
                required_any_type_vars.push(bc.clone());
            }
        }
        _ => {}
    }
    let sample_spec = SampleRoleSpec {
        if_expr,
        in_range,
        required_numeric_vars,
        required_any_type_vars,
        weight: weight.clone(),
    };
    Ok(Some(ParsedRegressPlan {
        depvar,
        depvar_omitted,
        parsed_rhs,
        effective_vce,
        vce_macro_override,
        noconstant: parsed_opts.noconstant,
        hascons: parsed_opts.hascons,
        tsscons: parsed_opts.tsscons,
        level: parsed_opts.level,
        display: parsed_opts.display,
        table: parsed_opts.table,
        sample_spec,
        weight,
        cmdline: format!("regress {}", rest.trim()),
    }))
}

/// Execute a pre-parsed [`ParsedRegressPlan`] directly without re-parsing options, varlists, or
/// factor specs (`OPT-23`).
pub(crate) fn exec_regress_plan(
    session: &mut StataSession,
    plan: &ParsedRegressPlan,
) -> Result<(), SessionError> {
    let mut prior: Option<EstimationSnapshot> = None;
    let level = plan
        .level
        .unwrap_or_else(|| crate::runtime::ado_spine::confidence_level(session));
    let result = exec_regress_from_parts(
        session,
        &plan.depvar,
        plan.depvar_omitted,
        &plan.parsed_rhs,
        &plan.effective_vce,
        plan.vce_macro_override.as_deref(),
        plan.noconstant,
        false,
        plan.hascons,
        plan.tsscons,
        false,
        level,
        plan.display,
        &plan.sample_spec,
        plan.weight.as_ref(),
        false,
        &mut prior,
        None,
    );
    if result.is_ok() {
        session
            .e_returns_mut()
            .set_macro("cmdline", plan.cmdline.as_str());
        finish_display(session, level, &plan.table, plan.display.notable)?;
    } else {
        session.r_returns_mut().clear();
    }
    if result
        .as_ref()
        .is_err_and(|e| e.rc() == 2001 || e.is_interrupted())
        && let Some(snap) = prior
    {
        session.restore_estimation_snapshot(snap);
    }
    result
}

/// What `regress` computes for a caller that needs no more than this.
pub(crate) struct RegressEstimates {
    /// The equation and the term of each coefficient.
    pub(crate) stripes: Vec<(String, String)>,
    pub(crate) b: Vec<f64>,
    /// Row by row.
    pub(crate) v: Vec<f64>,
    pub(crate) scalars: BTreeMap<String, StataScalar>,
}

/// The data for [`regress_estimates`], and its result.
struct OnlyEstimates<'a> {
    data: &'a StataDataset,
    sample: &'a SampleIndexMap,
    found: Option<RegressEstimates>,
}

/// The estimates of `plan` for the rows `sample` of `data`, which has the variables of the plan. They
/// are those of [`exec_regress_plan`], by the same steps, but nothing of the session changes.
pub(crate) fn regress_estimates(
    session: &mut StataSession,
    plan: &ParsedRegressPlan,
    data: &StataDataset,
    sample: &SampleIndexMap,
) -> Result<RegressEstimates, SessionError> {
    let mut only = OnlyEstimates {
        data,
        sample,
        found: None,
    };
    exec_regress_from_parts(
        session,
        &plan.depvar,
        plan.depvar_omitted,
        &plan.parsed_rhs,
        &plan.effective_vce,
        None,
        plan.noconstant,
        false,
        plan.hascons,
        plan.tsscons,
        false,
        95.0,
        plan.display,
        &plan.sample_spec,
        plan.weight.as_ref(),
        false,
        &mut None,
        Some(&mut only),
    )?;
    super::product_factor::settled()?;
    only.found
        .ok_or_else(|| SessionError::runtime(498, "no estimates"))
}

/// Execute `regress depvar [indepvars] [if] [in] [weight] [, noconstant vce(...) robust cluster(var)]`.
pub fn exec_regress(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let mut prior: Option<EstimationSnapshot> = None;
    let mut clears_r = false;
    session.typed_fit = format!("regress {rest}");
    let result = with_ts_columns(session, true, |session| {
        exec_regress_inner(session, rest, &mut prior, &mut clears_r)
    });
    session.typed_fit.clear();
    if result.is_err() && clears_r {
        session.r_returns_mut().clear();
    }
    // A replay (`regress`, `regress, level(90)`) keeps the command of the fit.
    let line = rest.trim();
    if result.is_ok() && !line.is_empty() && !line.starts_with(',') {
        let e = session.e_returns_mut();
        e.set_macro("cmdline", format!("regress {line}"));
    }
    // Black-box Stata 19.5: a fit that fails with r(2001) (too few observations) leaves the
    // previous estimates in place, unlike r(2000) or other sample failures.
    if result
        .as_ref()
        .is_err_and(|e| e.rc() == 2001 || e.is_interrupted())
        && let Some(snap) = prior
    {
        session.restore_estimation_snapshot(snap);
    }
    result
}

fn is_regress_replayable(est: &EstimationResult) -> bool {
    // Black-box Stata 19.5: `areg` and `xtreg, fe` replay through `regress` only when unclustered
    // or when the cluster variable matches the absorbed/panel variable by name.
    let cluster_matches_group = |group_key: &str| {
        let Some(clust) = est
            .macros
            .get("clustvar")
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return true;
        };
        est.macros
            .get(group_key)
            .map(String::as_str)
            .map(str::trim)
            .is_some_and(|g| g == clust)
    };
    match est.cmd.as_str() {
        "regress" | "anova" | "rreg" | "prais" => true,
        "xtreg" => {
            est.macros.get("model").map(String::as_str) == Some("fe")
                && cluster_matches_group("ivar")
        }
        "areg" => cluster_matches_group("absvar"),
        _ => false,
    }
}

fn exec_regress_inner(
    session: &mut StataSession,
    rest: &str,
    prior: &mut Option<EstimationSnapshot>,
    // Whether an error from here on clears `r()` (black-box Stata 19.5).
    clears_r: &mut bool,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options_relocated(rest)?;
    let main_raw = main_raw.as_ref();
    let set_level = crate::runtime::ado_spine::confidence_level(session);
    let parsed_opts = match parse_regress_options(opts_raw.as_ref(), set_level, || {
        *clears_r = true;
        session.clear_displayed_etable();
    }) {
        Ok(o) => o,
        Err((e, clear_e)) => {
            if clear_e {
                session.clear_estimation();
            }
            return Err(e);
        }
    };
    let level = parsed_opts.level.unwrap_or(set_level);
    let table = parsed_opts.table;
    let beta_opt = table.has("beta");
    let notable = parsed_opts.display.notable;
    let mut display = parsed_opts.display;
    display.notable |= table.is_special();

    // Extract `[wtype = exp]` and `if`/`in` qualifiers.
    *clears_r = true;
    let (body_no_weight, weight) = extract_weight_clause(main_raw)?;
    *clears_r = false;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_weight)?;
    let varlist_trimmed = varlist_raw.trim();
    if varlist_trimmed.is_empty() {
        *clears_r = true;
        // Black-box Stata 19.5: `regress` with no varlist replays active linear-regression
        // estimates (`regress`, `anova`, `rreg`, `prais`, `xtreg, fe`, and non-clustered `areg`)
        // using the live `e(b)`/`e(V)`/`e(df_r)` (reflecting `ereturn repost` and tolerating a
        // wrapper's rewritten `e(cmd)` or changed dataset); estimation-only options (`vce`,
        // `robust`, `cluster`, `hc2`, `hc3`, `hascons`, `tsscons`) are `r(198)` even when no
        // prior estimation exists, while `constant`/`noconstant` are allowed; absent/incompatible
        // estimates return `r(301)`.
        if parsed_opts.disallow_replay {
            return Err(parsed_opts.deferred_err.unwrap_or_else(|| {
                SessionError::syntax("estimation-only option not allowed on replay")
            }));
        }
        if let Some(est) = session.active_estimation().cloned()
            && session.e_returns().get_matrix("b").is_some()
            && session.e_returns().get_matrix("V").is_some()
            && is_regress_replayable(&est)
        {
            if beta_opt && est.cmd != "regress" {
                return Err(SessionError::option_not_allowed("beta"));
            }
            est.replay_display_as(session, "regress", level, display)?;
            return finish_display(session, level, &table, notable);
        }
        session.clear_displayed_etable();
        return Err(SessionError::runtime(301, "last estimates not found"));
    }

    let is_jackknife = matches!(parsed_opts.vce, Some(RegressVce::Jackknife(_)));

    if let Some(err) = parsed_opts.deferred_err {
        crate::estimation::ml_common::validate_syntax_if_in_weight(
            session,
            if_expr.as_deref(),
            in_range.as_ref(),
            weight.as_ref(),
        )?;
        *clears_r = true;
        let _ = crate::estimation::ml_common::parse_and_validate_varlist_ltr(
            session,
            varlist_trimmed,
            false,
        )?;
        session.clear_displayed_etable();
        if is_jackknife {
            session.clear_estimation();
        }
        return Err(err);
    }

    // Black-box Stata 19.5 pre-varlist `syntax` + `_vce_parse` order for non-jackknife `regress`:
    // validate `if`/`in`/`[weight=exp]`, `[pw]+vce(ols|hc3)` (`r(198)`), and each token of
    // explicit `vce(cluster ...)` (`r(111)`/`r(101)`/`r(198)`) BEFORE full left-to-right varlist
    // expansion & validation; defer multi-token `vce(cluster cl1 cl2)` arity (`r(198)`) and
    // standalone `cluster(...)` resolution until AFTER varlist validation.
    let pre_resolved_non_jk = if !is_jackknife {
        crate::estimation::ml_common::validate_syntax_if_in_weight(
            session,
            if_expr.as_deref(),
            in_range.as_ref(),
            weight.as_ref(),
        )?;
        *clears_r = true;
        Some(pre_check_regress_vce_before_varlist(
            session,
            weight.as_ref(),
            parsed_opts.vce.clone(),
            parsed_opts.explicit_vce_opt.as_ref(),
            parsed_opts.vce_macro_override.clone(),
            parsed_opts.bare_hc_only,
        )?)
    } else {
        crate::estimation::ml_common::validate_syntax_if_in_weight(
            session,
            if_expr.as_deref(),
            in_range.as_ref(),
            weight.as_ref(),
        )?;
        *clears_r = true;
        None
    };

    let parsed_vl = crate::estimation::ml_common::parse_and_validate_varlist_ltr(
        session,
        varlist_trimmed,
        is_jackknife,
    )?;
    let resolved_non_jk = if let Some((pre_vce, vce_macro_override)) = pre_resolved_non_jk {
        let effective_vce = finalize_regress_vce_after_varlist(session, pre_vce)?;
        Some((effective_vce, vce_macro_override))
    } else {
        None
    };
    let parsed_rhs = parsed_vl.rhs;
    let (depvar, depvar_omitted) = crate::estimation::ml_common::extract_depvar_from_term(
        &parsed_vl.dep_term,
        is_jackknife,
        true,
    )?;

    let mut required_numeric_vars = vec![depvar.clone()];
    required_numeric_vars.extend(parsed_rhs.referenced_variables());
    let varlist_has_string = required_numeric_vars.iter().any(|name| {
        session
            .dataset()
            .variable(name)
            .is_some_and(|v| !v.storage_type().is_numeric())
    });
    let sample_numeric_vars: Vec<String> = if varlist_has_string {
        required_numeric_vars
            .iter()
            .filter(|name| {
                session
                    .dataset()
                    .variable(name)
                    .is_some_and(|v| v.storage_type().is_numeric())
            })
            .cloned()
            .collect()
    } else {
        required_numeric_vars.clone()
    };

    let (effective_vce, vce_macro_override, required_any_type_vars) = if is_jackknife {
        let Some(RegressVce::Jackknife(jk)) = parsed_opts.vce else {
            unreachable!("checked is_jackknife");
        };
        let mut jk_vce_macro_override = parsed_opts.vce_macro_override;
        let mut chain = jk.into_chain();
        // Expand standalone `cluster(...)` BEFORE `outer_sample` so missing variable names
        // (`r(111)`) and all-missing outer cluster rows (`r(2000)`) preserve prior `e()`, while
        // `vce(cluster ...)` stays deferred until after `outer_sample` and `jk.cluster` checks.
        let mut forwarded_sc: Option<Vec<String>> =
            if let Some(raw_sc) = chain[0].standalone_cluster.take() {
                let tokens: Vec<String> = raw_sc.split_whitespace().map(str::to_string).collect();
                Some(crate::estimation::ml_common::expand_jackknife_clusters(
                    session.dataset(),
                    &tokens,
                )?)
            } else {
                None
            };
        let outer_vars = forwarded_sc.clone().unwrap_or_default();
        let outer_sample = build_estimation_sample(
            session,
            &SampleRoleSpec {
                if_expr: if_expr.clone(),
                in_range: in_range.clone(),
                required_numeric_vars: sample_numeric_vars.clone(),
                required_any_type_vars: outer_vars,
                weight: weight.clone(),
            },
        )?;
        if outer_sample.n_kept() == 0 || varlist_has_string {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        if matches!(
            weight.as_ref().map(|w| w.kind),
            Some(WeightKind::Importance)
        ) {
            return Err(SessionError::not_implemented(
                "iweight with vce(jackknife) is not implemented for regress",
            ));
        }
        if table.has("mse1") {
            // Stata computes `e(V_modelbased)` and the fit it falls back to with `mse1` as well.
            return Err(SessionError::not_implemented(
                "mse1 with vce(jackknife) is not implemented for regress",
            ));
        }
        let mut req_any: Vec<String> = Vec::new();
        let leaf_idx = chain.len() - 1;
        for (idx, layer) in chain.iter_mut().enumerate() {
            let is_leaf = idx == leaf_idx;
            let layer_sc = if is_leaf {
                if layer.vce_cluster.is_none() && layer.base_cluster.is_none() {
                    if let Some(sc_vars) = forwarded_sc.take() {
                        if layer.base_vce != crate::estimation::ml_common::JackknifeBaseVce::Default
                        {
                            layer.deferred_base_err.get_or_insert((
                                198,
                                "multiple vce specifications not allowed".to_string(),
                            ));
                            None
                        } else {
                            layer.base_cluster = Some(String::new());
                            layer.base_cluster_from_vce = false;
                            Some(sc_vars)
                        }
                    } else {
                        None
                    }
                } else {
                    forwarded_sc.take()
                }
            } else if layer.vce_cluster.is_some() || layer.base_cluster.is_some() {
                forwarded_sc.clone()
            } else {
                None
            };
            if let Err((e, clear_e)) = crate::estimation::ml_common::finalize_jackknife_clusters(
                session.dataset(),
                layer,
                layer_sc,
                103,
                198,
            ) {
                if clear_e || idx > 0 {
                    session.clear_estimation();
                }
                return Err(e);
            }
            if !is_leaf {
                // Non-leaf layer's base command is the next jackknife layer, not base `regress`.
                layer.base_cluster = None;
            }
            if let Some((rc, msg)) = layer.deferred_base_err.take() {
                session.clear_estimation();
                return Err(SessionError::runtime(rc, msg));
            }
            if matches!(
                weight.as_ref().map(|w| w.kind),
                Some(WeightKind::Probability)
            ) {
                use crate::estimation::ml_common::JackknifeBaseVce;
                if layer.base_explicit_pw_forbid {
                    session.clear_estimation();
                    return Err(SessionError::runtime(
                        198,
                        "pweight not allowed with vce(ols) or vce(hc3)",
                    ));
                }
                if layer.base_bare_hc_only {
                    layer.base_vce = JackknifeBaseVce::Robust;
                    jk_vce_macro_override = None;
                }
            }
            if beta_opt && layer.base_cluster.is_some() {
                session.clear_estimation();
                return Err(SessionError::runtime(
                    184,
                    "options beta and vce(cluster) may not be combined",
                ));
            }
            if is_leaf
                && let Some(bc) = &layer.base_cluster
                && !req_any.contains(bc)
            {
                req_any.push(bc.clone());
            }
        }
        let jk = crate::estimation::ml_common::JackknifeOpts::from_chain(chain);
        (RegressVce::Jackknife(jk), jk_vce_macro_override, req_any)
    } else {
        let (effective_vce, vce_macro_override) =
            resolved_non_jk.expect("resolved for non-jackknife");
        if beta_opt && matches!(effective_vce, RegressVce::Cluster(_)) {
            return Err(SessionError::runtime(
                184,
                "options beta and vce(cluster) may not be combined",
            ));
        }
        let req_any = effective_vce.cluster().cloned().into_iter().collect();
        (effective_vce, vce_macro_override, req_any)
    };
    let sample_spec = SampleRoleSpec {
        if_expr,
        in_range,
        required_numeric_vars: sample_numeric_vars,
        required_any_type_vars,
        weight: weight.clone(),
    };
    let depname = parsed_opts.depname;
    let fit_display = if depname.is_some() {
        crate::estimation::result::DisplayOptions {
            noheader: true,
            notable: true,
            eform: false,
        }
    } else {
        display
    };
    exec_regress_from_parts(
        session,
        &depvar,
        depvar_omitted,
        &parsed_rhs,
        &effective_vce,
        vce_macro_override.as_deref(),
        parsed_opts.noconstant,
        parsed_opts.saw_noconstant,
        parsed_opts.hascons,
        parsed_opts.tsscons,
        table.has("mse1"),
        level,
        fit_display,
        &sample_spec,
        weight.as_ref(),
        varlist_has_string,
        prior,
        None,
    )?;
    if let Some(name) = depname {
        set_depname(session, &name)?;
        if let Some(est) = session.active_estimation().cloned() {
            est.replay_display_as(session, "regress", level, display)?;
        }
    }
    finish_display(session, level, &table, notable)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn exec_regress_from_parts(
    session: &mut StataSession,
    depvar: &str,
    depvar_omitted: bool,
    parsed_rhs: &crate::estimation::factor::ParsedTermList,
    effective_vce: &RegressVce,
    vce_macro_override: Option<&str>,
    noconstant: bool,
    saw_noconstant: bool,
    hascons: bool,
    tsscons: bool,
    // The error variance is 1 (black-box Stata 19.5): `e(rmse)` is 1, and with `vce(ols)`
    // `e(V)` is `(X'WX)^-1`, `e(F)` is `mss / df_m` and `e(df_r)` is `e(N)`.
    mse1: bool,
    level: f64,
    display: crate::estimation::result::DisplayOptions,
    sample_spec: &SampleRoleSpec,
    weight: Option<&crate::estimation::sample::WeightSpec>,
    varlist_has_string: bool,
    prior: &mut Option<EstimationSnapshot>,
    // Only the estimates, which are not published.
    mut only: Option<&mut OnlyEstimates<'_>>,
) -> Result<(), SessionError> {
    // Evaluate `if`/`in` and build the sample BEFORE clearing prior estimation state so
    // `regress y x if e(sample)` sees the previous model's `e(sample)` and `e()` scalars,
    // then immediately take/clear the prior snapshot so a failed fit (e.g. `if 0` -> 2000,
    // negative weights -> 402) never leaves stale estimates active (`exec_regress` restores
    // `prior` on 2001).
    let built;
    let sample = if let Some(only) = &only {
        only.sample
    } else {
        let sample_res = build_estimation_sample(session, sample_spec);
        if matches!(effective_vce, RegressVce::Jackknife(_)) {
            // Black-box Stata 19.5: under `vce(jackknife)`, post-sample failures (`r(2001)`,
            // `r(2000)`) clear `e()` rather than restoring the prior snapshot.
            session.clear_estimation();
        } else {
            *prior = Some(session.take_estimation_snapshot());
        }
        built = sample_res?;
        &built
    };

    let n_rows = sample.n_kept();
    if n_rows == 0 || varlist_has_string {
        if only.is_none() {
            session.forget_other_samples();
        }
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let data = only.as_ref().map_or(session.dataset(), |only| only.data);
    let include_constant = !noconstant;
    // Black-box Stata 19.5: `2b.g##i.h` keeps its cells, as with other commands, under `by` from
    // version 15 of the user, and in the option forms of `jackknife` and `bootstrap`.
    let is_by = session.in_by_group && session.user_version_num() >= 15.0;
    let is_jackknife = matches!(effective_vce, RegressVce::Jackknife(_));
    let mut expanded = if is_by || is_jackknife || session.in_vce_bootstrap {
        expand_design_matrix_borrowed(data, sample, parsed_rhs, "", include_constant)?
    } else {
        expand_design_matrix_of_regress(data, sample, parsed_rhs, include_constant)?
    };

    // Borrow dependent variable zero-copy for missing-free `Double` when `all_rows == true`.
    let dep_col = data.variable(depvar).expect("validated depvar").data();
    let all_rows = n_rows == data.n_obs();
    let y_vals = borrow_finite_column(dep_col, sample.kept_rows(), all_rows, depvar)?;

    // Compute Stata effective weights `w_eff`, effective sample size `n_eff`, and `ll` adjustment.
    // - Unweighted: w_eff = None (implicit 1.0), n_eff = n_rows
    // - [fw]:       w_eff = fw_i, n_eff = sum(fw_i)
    // - [aw]/[pw]:  w_eff = w_i * (n_rows / sum(w_i)) so sum(w_eff) == n_rows, n_eff = n_rows
    let (w_eff, n_eff, aw_ll_adj): (Option<Vec<f64>>, f64, f64) =
        match (sample.weight_kind(), sample.weights()) {
            (None, _) | (_, None) => (None, n_rows as f64, 0.0),
            (Some(WeightKind::Frequency), Some(ws)) => {
                let sum_w: f64 = ws.iter().sum();
                (Some(ws.to_vec()), sum_w, 0.0)
            }
            (Some(WeightKind::Analytic), Some(ws)) => {
                let sum_w: f64 = ws.iter().sum();
                let scale = (n_rows as f64) / sum_w;
                let norm: Vec<f64> = ws.iter().map(|&w| w * scale).collect();
                let ll_adj = 0.5 * norm.iter().map(|&w| w.ln()).sum::<f64>();
                (Some(norm), n_rows as f64, ll_adj)
            }
            (Some(WeightKind::Probability), Some(ws)) => {
                let sum_w: f64 = ws.iter().sum();
                let scale = (n_rows as f64) / sum_w;
                let norm: Vec<f64> = ws.iter().map(|&w| w * scale).collect();
                (Some(norm), n_rows as f64, 0.0)
            }
            (Some(WeightKind::Importance), Some(ws)) => {
                let sum_w: f64 = ws.iter().sum();
                if matches!(effective_vce, RegressVce::Ols) {
                    (Some(ws.to_vec()), sum_w, 0.0)
                } else {
                    // Black-box Stata 19.5: `regress [iw=w], vce(robust|cluster|hc2|hc3)` matches
                    // `[pw=w]` on normalized weights, `N = n_rows`, `ll`, `V`, and `V_modelbased`.
                    let scale = (n_rows as f64) / sum_w;
                    let norm: Vec<f64> = ws.iter().map(|&w| w * scale).collect();
                    (Some(norm), n_rows as f64, 0.0)
                }
            }
        };

    // With `mse1` a small sum of `[iw]` weights is no obstacle, only too few rows are.
    let n_enough = if mse1 {
        n_eff.max(n_rows as f64)
    } else {
        n_eff
    };
    if n_enough < 2.0 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    let threads = session.processors();
    let cancel = session.cancel_token().clone();
    if cancel.is_cancelled() {
        return Err(SessionError::interrupted());
    }
    let is_fweight = sample.weight_kind() == Some(WeightKind::Frequency);
    let need_residuals = !matches!(effective_vce, RegressVce::Ols);

    // Black-box Stata 19.5: `vce(jackknife)` hands the list to `_rmcoll` first, which compares what is
    // left of a regressor with its sum of squares around zero, so that `year` costs `year2`. What
    // that omits comes back as `o.year2`, a term with a factor-variable operator.
    let operator_added = matches!(effective_vce, RegressVce::Jackknife(_))
        && omit_like_rmcoll(
            &mut expanded,
            !saw_noconstant,
            w_eff.as_deref(),
            threads,
            &cancel,
        )?;
    let active_before = expanded.spec.active_col_indices();
    let cons_full_idx = if include_constant {
        Some(expanded.spec.n_cols() - 1)
    } else {
        None
    };

    enum InfluenceSource {
        Centered {
            kept_full_slopes: Vec<usize>,
            x_pivots_kept: Vec<f64>,
            x_shifted_kept: Vec<f64>,
            x_bar_kept: Vec<f64>,
            s_inv: Mat<f64>,
            inv_n_eff: f64,
        },
        Uncentered,
    }

    // Track centered weighted squared norms from the single-pass Gram so `e(beta)` SDs are O(1)
    // without rescanning the dataset on well-scaled designs.
    let mut cached_slope_sq_norms: HashMap<usize, f64> = HashMap::new();
    let mut cached_y_centered_sq_norm: Option<f64> = None;

    // Black-box Stata 19.5: `regress` omits by size, but goes in the order of `screen_class` if any
    // term has a factor-variable operator.
    let screen = if has_factor_terms(parsed_rhs) || operator_added {
        RegressScreen::ByClass
    } else {
        RegressScreen::BySize
    };

    let effective_tsscons = noconstant && tsscons;
    // Under `hascons`, `_cons` is included in the design matrix but screened LAST so if the
    // active RHS columns already span the constant vector (`d1 d2 d3`, `ibn.g`, a constant
    // predictor), `_cons` is omitted as `o._cons` while retaining centered TSS/MSS/R²/ll_0.
    // Black-box Stata 19.5: the limit is that of the other terms, so `yr yr2` go without `_cons`, and
    // the terms themselves are compared with sums of squares around zero, as under `noconstant`.
    // `omit_like_rmcoll` has already broken a span under `vce(jackknife)` without `noconstant`.
    let mut omitted_beside_cons = Vec::new();
    let hascons_spanned_sol = if hascons {
        let slope_candidates: Vec<usize> = active_before
            .iter()
            .copied()
            .filter(|&idx| Some(idx) != cons_full_idx)
            .collect();
        if slope_candidates.is_empty() {
            None
        } else {
            let slope_slices: Vec<&[f64]> = slope_candidates
                .iter()
                .map(|&idx| {
                    expanded.full_columns[idx]
                        .as_slice()
                        .expect("active slope column has slice backing")
                })
                .collect();
            let sol = solve_ols_by_class(
                &slope_candidates,
                &slope_slices,
                &y_vals,
                w_eff.as_deref(),
                false,
                screen,
                |c| screen_class(&expanded.spec.columns[c]),
                threads,
                &cancel,
            )?;
            let kept_slices: Vec<&[f64]> = sol
                .kept_slots
                .iter()
                .map(|&slot| slope_slices[slot])
                .collect();
            let spanned = constant_in_column_span(
                &kept_slices,
                &sol.xtx_inv,
                w_eff.as_deref(),
                n_eff,
                screen.tol(),
            );
            if spanned.is_none() {
                omitted_beside_cons.clone_from(&sol.dropped_full_indices);
            }
            spanned.map(|c0| (slope_candidates, sol, c0))
        }
    } else {
        None
    };
    let cons_dropped_by_hascons = hascons_spanned_sol.is_some();

    let (
        kept_full_indices,
        b_kept,
        xtx_inv,
        mut residuals,
        tss,
        mut rss,
        dropped_collinear,
        influence_src,
    ) = if include_constant && !cons_dropped_by_hascons {
        let slope_candidates: Vec<usize> = active_before
            .iter()
            .copied()
            .filter(|&idx| Some(idx) != cons_full_idx && !omitted_beside_cons.contains(&idx))
            .collect();
        let slope_columns: Vec<ColumnRef<'_>> = slope_candidates
            .iter()
            .map(|&idx| {
                expanded.full_columns[idx]
                    .as_column()
                    .expect("active slope column has values")
            })
            .collect();

        let sol = solve_ols_by_class(
            &slope_candidates,
            &slope_columns,
            &y_vals,
            w_eff.as_deref(),
            true,
            if hascons {
                RegressScreen::Passed
            } else {
                screen
            },
            |c| screen_class(&expanded.spec.columns[c]),
            threads,
            &cancel,
        )?;
        let dropped = [omitted_beside_cons, sol.dropped_full_indices].concat();

        for (&full_idx, &sq) in slope_candidates.iter().zip(&sol.x_centered_sq_norms) {
            cached_slope_sq_norms.insert(full_idx, sq);
        }
        cached_y_centered_sq_norm = Some(sol.tss);

        let r_s = sol.kept_slots.len();
        let design_rank = r_s + 1;
        if n_enough < design_rank as f64 {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }

        let b_slopes = sol.b;
        let s_inv = sol.xtx_inv;
        let y_mean = sol.y_mean;
        let y_pivot = sol.y_pivot;
        let y_shifted = sol.y_shifted_mean;

        let x_bar_kept: Vec<f64> = sol.kept_slots.iter().map(|&s| sol.x_means[s]).collect();
        let x_pivots_kept: Vec<f64> = sol.kept_slots.iter().map(|&s| sol.x_pivots[s]).collect();
        let x_shifted_kept: Vec<f64> = sol
            .kept_slots
            .iter()
            .map(|&s| sol.x_shifted_means[s])
            .collect();
        let kept_full_slopes: Vec<usize> = sol
            .kept_slots
            .iter()
            .map(|&s| slope_candidates[s])
            .collect();

        let b_cons = y_mean
            - x_bar_kept
                .iter()
                .zip(b_slopes.iter())
                .map(|(&m, &b)| m * b)
                .sum::<f64>();

        let mut kept_indices = kept_full_slopes.clone();
        kept_indices.push(cons_full_idx.expect("constant column exists"));
        let mut b_vec = Vec::with_capacity(design_rank);
        b_vec.extend_from_slice(&b_slopes);
        b_vec.push(b_cons);

        // Exact block inverse (X' W X)^{-1} from centered S = (X_c' W X_c)^{-1}:
        //   [  S,         -S x_bar        ]
        //   [ -x_bar' S,  1/N + x_bar' S x_bar ]
        let mut s_xbar = vec![0.0f64; r_s];
        for (b, mean) in x_bar_kept.iter().enumerate() {
            for (sum, s) in s_xbar.iter_mut().zip(s_inv.col_as_slice(b)) {
                *sum += s * mean;
            }
        }
        let xbar_s_xbar: f64 = x_bar_kept
            .iter()
            .zip(s_xbar.iter())
            .map(|(&m, &v)| m * v)
            .sum();
        let inv_n_eff = 1.0 / n_eff;
        let mut xtx_inv = Mat::<f64>::zeros(design_rank, design_rank);
        for a in 0..r_s {
            xtx_inv.col_as_slice_mut(a)[..r_s].copy_from_slice(s_inv.col_as_slice(a));
            xtx_inv[(a, r_s)] = -s_xbar[a];
            xtx_inv[(r_s, a)] = -s_xbar[a];
        }
        xtx_inv[(r_s, r_s)] = inv_n_eff + xbar_s_xbar;

        let tss = sol.tss;
        let (residuals, rss) = if !need_residuals && let Some(rss_fast) = sol.rss_gram {
            // Gram fast path on `vce(ols)` with well-conditioned `R^2 <= 0.95`: skip Pass 5!
            (Vec::new(), rss_fast)
        } else {
            // Zero-alloc shift-invariant residual / RSS pass directly from borrowed slices.
            let mut residuals = if need_residuals {
                vec![0.0f64; n_rows]
            } else {
                Vec::new()
            };
            let kept_raw_cols: Vec<ColumnRef<'_>> = kept_full_slopes
                .iter()
                .map(|&idx| {
                    expanded.full_columns[idx]
                        .as_column()
                        .expect("kept slope column")
                })
                .collect();
            let mut rss_acc = 0.0f64;
            if r_s == 0 {
                match &w_eff {
                    None => {
                        for (i, &yi) in y_vals.iter().enumerate() {
                            let dy = (yi - y_pivot) - y_shifted;
                            rss_acc += dy * dy;
                            if need_residuals {
                                residuals[i] = dy;
                            }
                        }
                    }
                    Some(ws) => {
                        for (i, (&yi, &wi)) in y_vals.iter().zip(ws.iter()).enumerate() {
                            let dy = (yi - y_pivot) - y_shifted;
                            rss_acc += wi * dy * dy;
                            if need_residuals {
                                residuals[i] = dy;
                            }
                        }
                    }
                }
            } else {
                const RESID_TILE_ROWS: usize = 512;
                let compute_chunk_rss =
                    |lo: usize, hi: usize, mut res_out: Option<&mut [f64]>| -> f64 {
                        let w_ref = w_eff.as_deref();
                        let mut c_rss = 0.0f64;
                        let mut yhat_tile = [0.0f64; RESID_TILE_ROWS];
                        let mut buffer = Vec::new();
                        let kept_raw_cols: Vec<ColumnRef<'_>> =
                            kept_raw_cols.iter().map(|c| c.within(lo, hi)).collect();
                        let mut cursor = lo;
                        while cursor < hi {
                            let tlen = (hi - cursor).min(RESID_TILE_ROWS);
                            let t_hi = cursor + tlen;
                            yhat_tile[..tlen].fill(0.0);
                            for j in 0..r_s {
                                let src = kept_raw_cols[j].part(cursor, t_hi, &mut buffer);
                                let pj = x_pivots_kept[j];
                                let sj = x_shifted_kept[j];
                                let bj = b_slopes[j];
                                for t in 0..tlen {
                                    yhat_tile[t] += ((src[t] - pj) - sj) * bj;
                                }
                            }
                            let y_sub = &y_vals[cursor..t_hi];
                            if let Some(res_buf) = res_out.as_deref_mut() {
                                let out_sub = &mut res_buf[(cursor - lo)..(t_hi - lo)];
                                match w_ref {
                                    None => {
                                        for t in 0..tlen {
                                            let dy = (y_sub[t] - y_pivot) - y_shifted;
                                            let e = dy - yhat_tile[t];
                                            out_sub[t] = e;
                                            c_rss += e * e;
                                        }
                                    }
                                    Some(ws) => {
                                        let w_sub = &ws[cursor..t_hi];
                                        for t in 0..tlen {
                                            let dy = (y_sub[t] - y_pivot) - y_shifted;
                                            let e = dy - yhat_tile[t];
                                            out_sub[t] = e;
                                            c_rss += w_sub[t] * e * e;
                                        }
                                    }
                                }
                            } else {
                                match w_ref {
                                    None => {
                                        for t in 0..tlen {
                                            let dy = (y_sub[t] - y_pivot) - y_shifted;
                                            let e = dy - yhat_tile[t];
                                            c_rss += e * e;
                                        }
                                    }
                                    Some(ws) => {
                                        let w_sub = &ws[cursor..t_hi];
                                        for t in 0..tlen {
                                            let dy = (y_sub[t] - y_pivot) - y_shifted;
                                            let e = dy - yhat_tile[t];
                                            c_rss += w_sub[t] * e * e;
                                        }
                                    }
                                }
                            }
                            cursor = t_hi;
                        }
                        c_rss
                    };
                #[cfg(not(target_arch = "wasm32"))]
                let ran_parallel =
                    if threads > 1 && n_rows >= crate::parallel::PARALLEL_OLS_ROW_THRESHOLD {
                        use rayon::prelude::*;
                        let chunk_size = crate::parallel::CHUNK_SIZE;
                        let partials_opt: Option<Vec<f64>> = if need_residuals {
                            crate::parallel::try_run_in_pool(threads, || {
                                residuals
                                    .par_chunks_mut(chunk_size)
                                    .enumerate()
                                    .map(|(chunk_idx, res_chunk)| {
                                        let lo = chunk_idx * chunk_size;
                                        let hi = lo + res_chunk.len();
                                        compute_chunk_rss(lo, hi, Some(res_chunk))
                                    })
                                    .collect()
                            })
                        } else {
                            let n_chunks = n_rows.div_ceil(chunk_size);
                            crate::parallel::try_run_in_pool(threads, || {
                                (0..n_chunks)
                                    .into_par_iter()
                                    .map(|chunk_idx| {
                                        let lo = chunk_idx * chunk_size;
                                        let hi = (lo + chunk_size).min(n_rows);
                                        compute_chunk_rss(lo, hi, None)
                                    })
                                    .collect()
                            })
                        };
                        if let Some(partials) = partials_opt {
                            for c_rss in partials {
                                rss_acc += c_rss;
                            }
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                #[cfg(target_arch = "wasm32")]
                let ran_parallel = false;
                if !ran_parallel {
                    let chunk_size = crate::parallel::CHUNK_SIZE;
                    let n_chunks = n_rows.div_ceil(chunk_size);
                    if need_residuals {
                        for (chunk_idx, res_chunk) in residuals.chunks_mut(chunk_size).enumerate() {
                            let lo = chunk_idx * chunk_size;
                            let hi = lo + res_chunk.len();
                            rss_acc += compute_chunk_rss(lo, hi, Some(res_chunk));
                        }
                    } else {
                        for chunk_idx in 0..n_chunks {
                            let lo = chunk_idx * chunk_size;
                            let hi = (lo + chunk_size).min(n_rows);
                            rss_acc += compute_chunk_rss(lo, hi, None);
                        }
                    }
                }
            }
            (residuals, rss_acc)
        };

        (
            kept_indices,
            b_vec,
            xtx_inv,
            residuals,
            tss,
            rss,
            dropped,
            InfluenceSource::Centered {
                kept_full_slopes,
                x_pivots_kept,
                x_shifted_kept,
                x_bar_kept,
                s_inv,
                inv_n_eff,
            },
        )
    } else {
        // Through-origin (`noconstant`) OR `hascons` where RHS spans `_cons`: uncentered solve.
        let (cand_indices, sol, extra_dropped) =
            if let Some((slope_candidates, pre_sol, _)) = hascons_spanned_sol {
                (slope_candidates, pre_sol, cons_full_idx)
            } else {
                let active_columns: Vec<ColumnRef<'_>> = active_before
                    .iter()
                    .map(|&idx| {
                        expanded.full_columns[idx]
                            .as_column()
                            .expect("active column has values")
                    })
                    .collect();
                let sol = solve_ols_by_class(
                    &active_before,
                    &active_columns,
                    &y_vals,
                    w_eff.as_deref(),
                    false,
                    screen,
                    |c| screen_class(&expanded.spec.columns[c]),
                    threads,
                    &cancel,
                )?;
                (active_before.clone(), sol, None)
            };

        let kept_indices: Vec<usize> = sol
            .kept_slots
            .iter()
            .map(|&slot| cand_indices[slot])
            .collect();
        let design_rank = kept_indices.len();
        if n_enough < design_rank as f64 {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }

        let b_vec = sol.b;
        let xtx_inv = sol.xtx_inv;
        let tss = if cons_dropped_by_hascons || effective_tsscons {
            let c_tss = weighted_centered_ss(&y_vals, w_eff.as_deref(), n_eff);
            cached_y_centered_sq_norm = Some(c_tss);
            c_tss
        } else {
            sol.tss
        };
        let mut dropped = sol.dropped_full_indices;
        if let Some(ci) = extra_dropped {
            dropped.push(ci);
        }

        let (residuals, rss) = if !need_residuals && let Some(rss_fast) = sol.rss_gram {
            (Vec::new(), rss_fast)
        } else {
            let mut residuals = if need_residuals {
                vec![0.0f64; n_rows]
            } else {
                Vec::new()
            };
            let mut rss_acc = 0.0f64;
            let kept_cols: Vec<ColumnRef<'_>> = kept_indices
                .iter()
                .map(|&idx| {
                    expanded.full_columns[idx]
                        .as_column()
                        .expect("kept uncentered column")
                })
                .collect();
            const RESID_TILE_ROWS: usize = 512;
            let compute_chunk_rss_uncentered =
                |lo: usize, hi: usize, mut res_out: Option<&mut [f64]>| -> f64 {
                    let w_ref = w_eff.as_deref();
                    let mut c_rss = 0.0f64;
                    let mut yhat_tile = [0.0f64; RESID_TILE_ROWS];
                    let mut buffer = Vec::new();
                    let kept_cols: Vec<ColumnRef<'_>> =
                        kept_cols.iter().map(|c| c.within(lo, hi)).collect();
                    let mut cursor = lo;
                    while cursor < hi {
                        let tlen = (hi - cursor).min(RESID_TILE_ROWS);
                        let t_hi = cursor + tlen;
                        yhat_tile[..tlen].fill(0.0);
                        for j in 0..design_rank {
                            let src = kept_cols[j].part(cursor, t_hi, &mut buffer);
                            let bj = b_vec[j];
                            for t in 0..tlen {
                                yhat_tile[t] += src[t] * bj;
                            }
                        }
                        let y_sub = &y_vals[cursor..t_hi];
                        if let Some(res_buf) = res_out.as_deref_mut() {
                            let out_sub = &mut res_buf[(cursor - lo)..(t_hi - lo)];
                            match w_ref {
                                None => {
                                    for t in 0..tlen {
                                        let e = y_sub[t] - yhat_tile[t];
                                        out_sub[t] = e;
                                        c_rss += e * e;
                                    }
                                }
                                Some(ws) => {
                                    let w_sub = &ws[cursor..t_hi];
                                    for t in 0..tlen {
                                        let e = y_sub[t] - yhat_tile[t];
                                        out_sub[t] = e;
                                        c_rss += w_sub[t] * e * e;
                                    }
                                }
                            }
                        } else {
                            match w_ref {
                                None => {
                                    for t in 0..tlen {
                                        let e = y_sub[t] - yhat_tile[t];
                                        c_rss += e * e;
                                    }
                                }
                                Some(ws) => {
                                    let w_sub = &ws[cursor..t_hi];
                                    for t in 0..tlen {
                                        let e = y_sub[t] - yhat_tile[t];
                                        c_rss += w_sub[t] * e * e;
                                    }
                                }
                            }
                        }
                        cursor = t_hi;
                    }
                    c_rss
                };
            #[cfg(not(target_arch = "wasm32"))]
            let ran_parallel =
                if threads > 1 && n_rows >= crate::parallel::PARALLEL_OLS_ROW_THRESHOLD {
                    use rayon::prelude::*;
                    let chunk_size = crate::parallel::CHUNK_SIZE;
                    let partials_opt: Option<Vec<f64>> = if need_residuals {
                        crate::parallel::try_run_in_pool(threads, || {
                            residuals
                                .par_chunks_mut(chunk_size)
                                .enumerate()
                                .map(|(chunk_idx, res_chunk)| {
                                    let lo = chunk_idx * chunk_size;
                                    let hi = lo + res_chunk.len();
                                    compute_chunk_rss_uncentered(lo, hi, Some(res_chunk))
                                })
                                .collect()
                        })
                    } else {
                        let n_chunks = n_rows.div_ceil(chunk_size);
                        crate::parallel::try_run_in_pool(threads, || {
                            (0..n_chunks)
                                .into_par_iter()
                                .map(|chunk_idx| {
                                    let lo = chunk_idx * chunk_size;
                                    let hi = (lo + chunk_size).min(n_rows);
                                    compute_chunk_rss_uncentered(lo, hi, None)
                                })
                                .collect()
                        })
                    };
                    if let Some(partials) = partials_opt {
                        for c_rss in partials {
                            rss_acc += c_rss;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
            #[cfg(target_arch = "wasm32")]
            let ran_parallel = false;
            if !ran_parallel {
                let chunk_size = crate::parallel::CHUNK_SIZE;
                let n_chunks = n_rows.div_ceil(chunk_size);
                if need_residuals {
                    for (chunk_idx, res_chunk) in residuals.chunks_mut(chunk_size).enumerate() {
                        let lo = chunk_idx * chunk_size;
                        let hi = lo + res_chunk.len();
                        rss_acc += compute_chunk_rss_uncentered(lo, hi, Some(res_chunk));
                    }
                } else {
                    for chunk_idx in 0..n_chunks {
                        let lo = chunk_idx * chunk_size;
                        let hi = (lo + chunk_size).min(n_rows);
                        rss_acc += compute_chunk_rss_uncentered(lo, hi, None);
                    }
                }
            }
            (residuals, rss_acc)
        };

        (
            kept_indices,
            b_vec,
            xtx_inv,
            residuals,
            tss,
            rss,
            dropped,
            InfluenceSource::Uncentered,
        )
    };

    // Reuse Gram centered squared norms (`sqrt(G_c[(j, j)])`) in O(1) when finite & positive;
    // fall back to overflow/underflow-safe `weighted_centered_norm` for extreme-scale (`1e±160`),
    // `noconstant`, or pre-omitted columns.
    let beta_sd_y_and_x = if !matches!(effective_vce, RegressVce::Cluster(_))
        && !matches!(effective_vce, RegressVce::Jackknife(jk) if jk.leaf().base_cluster.is_some())
    {
        let sd_y = match cached_y_centered_sq_norm {
            Some(sq) if sq.is_finite() && sq > 0.0 => Some(sq.sqrt()),
            _ => weighted_centered_norm((&*y_vals).into(), w_eff.as_deref(), n_eff),
        };
        let mut sd_x = Vec::new();
        let kept_rows = sample.kept_rows();
        let mut tame_weights = None;
        for (j, col_spec) in expanded.spec.columns.iter().enumerate() {
            if Some(j) == cons_full_idx {
                continue;
            }
            let sx = if !col_spec.is_omitted {
                match cached_slope_sq_norms.get(&j).copied() {
                    Some(sq) if sq.is_finite() && sq > 0.0 => Some(sq.sqrt()),
                    _ => expanded.full_columns[j]
                        .as_column()
                        .and_then(|c| weighted_centered_norm(c, w_eff.as_deref(), n_eff)),
                }
            } else {
                let w_eff = w_eff.as_deref();
                let tame = *tame_weights.get_or_insert_with(|| {
                    w_eff.is_none_or(|ws| ws.iter().chain([&n_eff]).all(|w| TAME.contains(w)))
                });
                omitted_column_norm(data, col_spec, kept_rows, w_eff, n_eff, tame)
            };
            sd_x.push((j, sx));
        }
        (!sd_x.is_empty()).then_some((sd_y, sd_x))
    } else {
        None
    };

    for col_idx in dropped_collinear {
        expanded.spec.mark_collinear_omitted(col_idx);
        expanded.full_columns[col_idx] = DesignColumnView::Zero;
    }

    let design_rank = kept_full_indices.len();
    let k_total = expanded.spec.n_cols();
    let has_active_cons = cons_full_idx.is_some_and(|ci| kept_full_indices.contains(&ci));
    let n_slopes = if has_active_cons {
        design_rank.saturating_sub(1)
    } else {
        design_rank
    };
    // Black-box Stata 19.5: bare `o.`/`co.`/`o.L.` on `depvar` in non-jackknife `regress` keeps
    // `b`, `xtx_inv`, `tss`, `ll_0`, and `e(depvar)` unchanged, while evaluating residuals as
    // `-yhat_i` directly for sandwich VCEs and accumulating `rss_yhat = sum_i w_eff_i * yhat_i^2`
    // directly (avoiding `tss - rss` cancellation on weighted orthogonal fits):
    // - with a constant (`has_active_cons || cons_dropped_by_hascons`): `rss = min(tss, rss_yhat)`
    //   when `design_rank >= 2` (at least one non-constant model df), else `rss = tss`;
    // - under plain `noconstant` (`!effective_tsscons && design_rank > 0`): `rss = rss_yhat`;
    // - under `noconstant tsscons` or rank-0 `noconstant`: `rss` stays unchanged.
    if depvar_omitted {
        let has_const_model = has_active_cons || cons_dropped_by_hascons;
        let need_rss_yhat = (has_const_model && design_rank >= 2)
            || (!has_const_model && !effective_tsscons && design_rank > 0);
        let need_neg_yhat_res = !matches!(effective_vce, RegressVce::Ols);
        let mut rss_yhat = 0.0_f64;
        if need_rss_yhat || need_neg_yhat_res {
            let w_ref = w_eff.as_deref();
            for i in 0..n_rows {
                let mut yh = 0.0_f64;
                for (j, &full_idx) in kept_full_indices.iter().enumerate() {
                    let xij = match &expanded.full_columns[full_idx] {
                        DesignColumnView::Borrowed(s) => s[i],
                        DesignColumnView::Owned(v) => v[i],
                        DesignColumnView::Cell(cell) => cell.whole()[i],
                        DesignColumnView::Constant => 1.0,
                        DesignColumnView::Zero => 0.0,
                    };
                    yh += b_kept[j] * xij;
                }
                if need_neg_yhat_res && let Some(res) = residuals.get_mut(i) {
                    *res = -yh;
                }
                if need_rss_yhat {
                    let wi = w_ref.map_or(1.0, |w| w[i]);
                    rss_yhat += wi * yh * yh;
                }
            }
        }
        if has_const_model {
            rss = if design_rank >= 2 {
                rss_yhat.min(tss)
            } else {
                tss
            };
        } else if !effective_tsscons && design_rank > 0 {
            rss = rss_yhat;
        }
    }
    let df_resid = n_eff - (design_rank as f64);
    // `[iw]` with `vce(ols)` (black-box Stata 19.5): `e(N)` is the truncated weight sum and
    // `e(df_r)` is `e(N) - k`, which also scale `ll`, `ll_0` and the `r2_a` total; `rmse`, `V`
    // and `F` use the untruncated `sum(w) - k`. With `vce(robust|cluster|hc2|hc3)`, `[iw]`
    // uses `n_rows`-normalized weights identically to `[pw]`.
    let is_iweight_ols = sample.weight_kind() == Some(WeightKind::Importance)
        && matches!(effective_vce, RegressVce::Ols);
    let n_report = if is_iweight_ols {
        crate::estimation::estat::trunc_iweight_sum(n_eff)
    } else {
        n_eff
    };

    // Exact-fit (`regress x x`), zero-variance-y (`regress one x`), and saturated (`df_r == 0`) handling.
    let centered_tss = has_active_cons || cons_dropped_by_hascons || effective_tsscons;
    // Around the mean of a constant `y`, rounding can leave something.
    let raw_ss = || {
        let w = |i: usize| w_eff.as_deref().map_or(1.0, |w| w[i]);
        let squares = y_vals.iter().enumerate().map(|(i, y)| w(i) * y * y);
        squares.sum::<f64>()
    };
    let is_zero_tss = tss <= 0.0 || (tss <= 1e-24 && tss <= 1e-27 * raw_ss());
    // Of residuals this small no covariance is estimated.
    let rounding = if is_zero_tss { 1e-24 } else { 1e-24 * tss };
    let no_residuals = rss <= rounding || n_enough <= design_rank as f64;
    let is_zero_rss = no_residuals || is_exact_fit(rss, tss);
    let rss_clean = if is_zero_rss { 0.0 } else { rss };
    let tsscons_exceeds_tss = effective_tsscons && rss_clean > tss + 1e-12 * tss.max(1.0);
    let mss_clean = if is_zero_tss || tsscons_exceeds_tss {
        0.0
    } else if is_zero_rss {
        tss
    } else {
        (tss - rss_clean).max(0.0)
    };

    let r2: Option<f64> = if is_zero_tss || tsscons_exceeds_tss {
        None
    } else if is_zero_rss {
        Some(1.0)
    } else {
        Some(mss_clean / tss)
    };
    let is_cluster_hc = matches!(effective_vce, RegressVce::ClusterHc(_));
    if depvar_omitted && is_cluster_hc {
        let text = "an omitted outcome with clustered HC2 or HC3 errors";
        return Err(SessionError::not_implemented(text));
    }
    let r2_a: Option<f64> = match r2 {
        Some(r2_v) if mse1 => {
            let total = n_report - f64::from(u8::from(centered_tss));
            Some(1.0 - (1.0 - r2_v) * total / n_eff)
        }
        Some(r2_v) if df_resid > 0.0 => {
            // Black-box Stata 19.5: with clustered HC2 and HC3, `tsscons` does not count here.
            if centered_tss && !(is_cluster_hc && effective_tsscons) {
                if n_report > 1.0 {
                    Some(1.0 - (1.0 - r2_v) * (n_report - 1.0) / df_resid)
                } else {
                    None
                }
            } else {
                Some(1.0 - (1.0 - r2_v) * n_report / df_resid)
            }
        }
        _ => None,
    };
    let rmse = if mse1 {
        1.0
    } else if !is_zero_rss && df_resid > 0.0 {
        (rss_clean / df_resid).sqrt()
    } else if is_cluster_hc && df_resid <= 0.0 {
        f64::NAN
    } else {
        0.0
    };
    let ll = if !is_zero_rss {
        Some(-0.5 * n_report * ((2.0 * PI).ln() + 1.0 + (rss_clean / n_report).ln()) + aw_ll_adj)
    } else {
        None
    };
    let ll_0 = if (has_active_cons || cons_dropped_by_hascons) && !is_zero_tss {
        Some(-0.5 * n_report * ((2.0 * PI).ln() + 1.0 + (tss / n_report).ln()) + aw_ll_adj)
    } else {
        None
    };

    // Compute active covariance matrix `v_kept` (`design_rank × design_rank`), `df_r`, and `n_clust`.
    let mut effective_vce = effective_vce.clone();
    let mut display = display;
    let mut deferred_pre_rep_err: Option<SessionError> = None;
    let mut n_clust: Option<usize> = None;
    let mut adj_df: Option<Vec<f64>> = None;
    let mse1_ols = mse1 && matches!(effective_vce, RegressVce::Ols);
    let exact_ols = is_zero_rss && !mse1 && matches!(effective_vce, RegressVce::Ols);
    let mut df_r = if mse1_ols {
        n_report
    } else if is_iweight_ols {
        n_report - design_rank as f64
    } else {
        df_resid
    };
    let mut jk_extra: Option<(crate::estimation::ml_common::JackknifeSummary, Mat<f64>)> = None;

    // `[iw]` with a truncated `df_r` of 0 reports a zero `V` and a missing `F` (black-box).
    let iweight_saturated = is_iweight_ols && !mse1 && df_r <= 0.0;
    let mut model_based = None;
    let v_kept: Mat<f64> = if let RegressVce::Jackknife(jk) = effective_vce.clone() {
        let kept_raw_for_vce: Vec<ColumnRef<'_>> = match &influence_src {
            InfluenceSource::Centered {
                kept_full_slopes, ..
            } => kept_full_slopes
                .iter()
                .map(|&idx| {
                    expanded.full_columns[idx]
                        .as_slice()
                        .map(ColumnRef::Stored)
                        .expect("kept slope slice for VCE")
                })
                .collect(),
            InfluenceSource::Uncentered => kept_full_indices
                .iter()
                .map(|&idx| {
                    expanded.full_columns[idx]
                        .as_slice()
                        .map(ColumnRef::Stored)
                        .expect("kept uncentered slice for VCE")
                })
                .collect(),
        };
        let vce_design = match &influence_src {
            InfluenceSource::Centered {
                x_pivots_kept,
                x_shifted_kept,
                x_bar_kept,
                s_inv,
                inv_n_eff,
                ..
            } => VceDesign::Centered {
                slope_cols: &kept_raw_for_vce,
                x_pivots: x_pivots_kept,
                x_shifted: x_shifted_kept,
                x_bar: x_bar_kept,
                s_inv,
                inv_n_eff: *inv_n_eff,
            },
            InfluenceSource::Uncentered => VceDesign::Uncentered {
                cols: &kept_raw_for_vce,
                xtx_inv: &xtx_inv,
            },
        };
        let chain = jk.into_chain();
        let leaf_jk = chain.last().expect("non-empty jackknife chain");
        let base_vce = if let Some(bc) = &leaf_jk.base_cluster {
            RegressVce::Cluster(bc.clone())
        } else {
            use crate::estimation::ml_common::JackknifeBaseVce;
            match leaf_jk.base_vce {
                JackknifeBaseVce::Hc2 => RegressVce::Hc2,
                JackknifeBaseVce::Hc3 => RegressVce::Hc3,
                JackknifeBaseVce::Robust => RegressVce::Robust,
                JackknifeBaseVce::Default
                    if sample.weight_kind() == Some(WeightKind::Probability) =>
                {
                    RegressVce::Robust
                }
                JackknifeBaseVce::Default | JackknifeBaseVce::ExplicitModel => RegressVce::Ols,
            }
        };
        let mut base_n_clust: Option<usize> = None;
        let without_v = match &base_vce {
            RegressVce::Ols => is_zero_rss,
            _ => no_residuals,
        };
        let v_mb_kept = if design_rank == 0 || without_v || df_resid <= 0.0 {
            if let RegressVce::Cluster(bc) = &base_vce {
                base_n_clust = Some(count_clusters(session, bc, sample.kept_rows()));
            }
            Mat::<f64>::zeros(design_rank, design_rank)
        } else {
            match &base_vce {
                RegressVce::Cluster(bc) => {
                    let c_col = session
                        .dataset()
                        .variable(bc)
                        .expect("validated outer cluster var")
                        .data();
                    let (v_cl, g_cl) = compute_cluster_vce(
                        &vce_design,
                        &xtx_inv,
                        &residuals,
                        w_eff.as_deref(),
                        c_col,
                        sample.kept_rows(),
                        n_eff,
                        df_resid,
                        threads,
                        &cancel,
                    )?;
                    base_n_clust = Some(g_cl);
                    v_cl
                }
                RegressVce::Robust => {
                    let q = n_eff / df_resid;
                    compute_robust_vce(
                        &vce_design,
                        &xtx_inv,
                        &residuals,
                        w_eff.as_deref(),
                        is_fweight,
                        q,
                        threads,
                        &cancel,
                    )?
                }
                RegressVce::Hc2 | RegressVce::Hc3 => {
                    let is_hc3 = matches!(base_vce, RegressVce::Hc3);
                    let y_scale = y_vals
                        .iter()
                        .map(|y| y.abs())
                        .fold(0.0_f64, f64::max)
                        .max(1e-300);
                    compute_hc23_vce(
                        &vce_design,
                        &xtx_inv,
                        &residuals,
                        w_eff.as_deref(),
                        is_fweight,
                        is_hc3,
                        y_scale,
                        threads,
                        &cancel,
                    )?
                }
                RegressVce::Ols => {
                    let s2 = rss_clean / df_resid;
                    Mat::<f64>::from_fn(design_rank, design_rank, |r, c| s2 * xtx_inv[(r, c)])
                }
                RegressVce::ClusterHc(_) | RegressVce::Jackknife(_) => {
                    unreachable!("the parser refuses these inside vce(jackknife)")
                }
            }
        };
        let mut cur_v = v_mb_kept;
        let mut cur_v_mb: Option<Mat<f64>> = None;
        let mut cur_sum: Option<crate::estimation::ml_common::JackknifeSummary> = None;
        let mut cur_nc = base_n_clust;
        let mut prev_idx: Option<usize> = None;
        for idx in (0..chain.len()).rev() {
            let layer = &chain[idx];
            let inner_chain = &chain[idx + 1..];
            let layer_res = if sample.weight_kind() == Some(WeightKind::Analytic) {
                Err(crate::estimation::ml_common::JackknifeError::PreRep(
                    SessionError::runtime(101, "aweight not allowed"),
                ))
            } else {
                compute_regress_jackknife(
                    session,
                    layer,
                    inner_chain,
                    &vce_design,
                    &y_vals,
                    &b_kept,
                    &residuals,
                    w_eff.as_deref(),
                    sample.weight_kind(),
                    n_rows,
                    n_eff,
                    sample.kept_rows(),
                    &cancel,
                )
            };
            match layer_res {
                Ok((v_new, sum_new, nc_new)) => {
                    cur_v_mb = Some(cur_v);
                    cur_v = v_new;
                    cur_sum = Some(sum_new);
                    cur_nc = nc_new.or(cur_nc);
                    prev_idx = Some(idx);
                }
                Err(crate::estimation::ml_common::JackknifeError::PreRep(e)) => {
                    display.notable = true;
                    display.noheader = true;
                    deferred_pre_rep_err = Some(e);
                    break;
                }
                Err(crate::estimation::ml_common::JackknifeError::PostRep(e)) => return Err(e),
            }
        }
        if deferred_pre_rep_err.is_some() {
            if let (Some(pidx), Some(prev_sum), Some(prev_v_mb)) = (prev_idx, cur_sum, cur_v_mb) {
                effective_vce = RegressVce::Jackknife(
                    crate::estimation::ml_common::JackknifeOpts::from_chain(chain[pidx..].to_vec()),
                );
                n_clust = cur_nc;
                df_r = prev_sum.df_r;
                jk_extra = Some((prev_sum, prev_v_mb));
            } else {
                effective_vce = base_vce;
                n_clust = base_n_clust;
                if let Some(g) = base_n_clust {
                    df_r = g.saturating_sub(1) as f64;
                }
            }
            cur_v
        } else {
            let final_sum = cur_sum.expect("non-empty jackknife chain succeeded");
            let final_v_mb = cur_v_mb.expect("non-empty jackknife chain has base V");
            n_clust = cur_nc;
            df_r = final_sum.df_r;
            jk_extra = Some((final_sum, final_v_mb));
            cur_v
        }
    } else if design_rank == 0
        || exact_ols
        || (no_residuals && !mse1_ols && !depvar_omitted)
        || iweight_saturated
    {
        if is_cluster_hc && design_rank == 0 {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        if matches!(&effective_vce, RegressVce::ClusterHc(hc) if hc.dfadjust) {
            let text = "vce(hc2|hc3 clustvar, dfadjust) of a fit without residuals";
            return Err(SessionError::not_implemented(text));
        }
        if let Some(cvar) = effective_vce.cluster() {
            let g_count = count_clusters(session, cvar, sample.kept_rows());
            n_clust = Some(g_count);
            df_r = g_count.saturating_sub(1) as f64;
        }
        Mat::<f64>::zeros(design_rank, design_rank)
    } else {
        let kept_raw_for_vce: Vec<ColumnRef<'_>> = match &influence_src {
            InfluenceSource::Centered {
                kept_full_slopes, ..
            } => kept_full_slopes
                .iter()
                .map(|&idx| {
                    expanded.full_columns[idx]
                        .as_column()
                        .expect("kept slope column for VCE")
                })
                .collect(),
            InfluenceSource::Uncentered => kept_full_indices
                .iter()
                .map(|&idx| {
                    expanded.full_columns[idx]
                        .as_column()
                        .expect("kept uncentered column for VCE")
                })
                .collect(),
        };
        let vce_design = match &influence_src {
            InfluenceSource::Centered {
                x_pivots_kept,
                x_shifted_kept,
                x_bar_kept,
                s_inv,
                inv_n_eff,
                ..
            } => VceDesign::Centered {
                slope_cols: &kept_raw_for_vce,
                x_pivots: x_pivots_kept,
                x_shifted: x_shifted_kept,
                x_bar: x_bar_kept,
                s_inv,
                inv_n_eff: *inv_n_eff,
            },
            InfluenceSource::Uncentered => VceDesign::Uncentered {
                cols: &kept_raw_for_vce,
                xtx_inv: &xtx_inv,
            },
        };
        // HC2, HC3 (`Some(true)`) or the robust variance, without clusters.
        let unclustered = |kind: Option<bool>| {
            if kind.is_none() {
                let q = n_eff / df_resid;
                return compute_robust_vce(
                    &vce_design,
                    &xtx_inv,
                    &residuals,
                    w_eff.as_deref(),
                    is_fweight,
                    q,
                    threads,
                    &cancel,
                );
            }
            let is_hc3 = kind == Some(true);
            let y_scale = y_vals
                .iter()
                .map(|y| y.abs())
                .fold(0.0_f64, f64::max)
                .max(1e-300);
            compute_hc23_vce(
                &vce_design,
                &xtx_inv,
                &residuals,
                w_eff.as_deref(),
                is_fweight,
                is_hc3,
                y_scale,
                threads,
                &cancel,
            )
        };
        match &effective_vce {
            RegressVce::Ols => {
                let s2 = if mse1 { 1.0 } else { rss_clean / df_resid };
                Mat::<f64>::from_fn(design_rank, design_rank, |r, c| s2 * xtx_inv[(r, c)])
            }
            RegressVce::Robust => unclustered(None)?,
            RegressVce::Hc2 => unclustered(Some(false))?,
            RegressVce::Hc3 => unclustered(Some(true))?,
            RegressVce::Cluster(cvar) => {
                let c_col = session
                    .dataset()
                    .variable(cvar)
                    .expect("validated cluster var")
                    .data();
                let (v_mat, g_count) = compute_cluster_vce(
                    &vce_design,
                    &xtx_inv,
                    &residuals,
                    w_eff.as_deref(),
                    c_col,
                    sample.kept_rows(),
                    n_eff,
                    df_resid,
                    threads,
                    &cancel,
                )?;
                n_clust = Some(g_count);
                df_r = g_count.saturating_sub(1) as f64;
                v_mat
            }
            RegressVce::ClusterHc(spec) => {
                let clusters = session.dataset().variable(&spec.var);
                let clusters = clusters.expect("validated cluster var").data();
                let fit = cluster_hc::compute(
                    &vce_design,
                    &residuals,
                    w_eff.as_deref(),
                    spec,
                    (clusters, sample.kept_rows()),
                    &cancel,
                )?;
                n_clust = Some(fit.n_clust);
                df_r = fit.n_clust.saturating_sub(1) as f64;
                adj_df = spec.dfadjust.then_some(fit.adj_df);
                if spec.is_repeated || sample.weight_kind() == Some(WeightKind::Probability) {
                    model_based = Some(unclustered(spec.is_repeated.then_some(spec.hc3))?);
                }
                fit.v
            }
            RegressVce::Jackknife(_) => unreachable!("handled above"),
        }
    };

    // `e(rank)`, `e(df_m)` and `e(F)`, which is missing if the rank is short.
    let slope_positions: Vec<usize> = (0..design_rank)
        .filter(|&j| Some(kept_full_indices[j]) != cons_full_idx)
        .collect();
    let squares: Vec<f64> = match &influence_src {
        // Around zero: `e(V)` has a row for the constant.
        InfluenceSource::Centered {
            kept_full_slopes,
            x_bar_kept,
            ..
        } => (kept_full_slopes.iter().zip(x_bar_kept))
            .map(|(slope, mean)| cached_slope_sq_norms[slope] + n_eff * mean * mean)
            .chain([n_eff])
            .collect(),
        InfluenceSource::Uncentered => Vec::new(),
    };
    let (v_rank, tested_rank) = match effective_vce {
        RegressVce::Ols if variances_show_full_rank(&v_kept, &xtx_inv, &squares) => {
            (design_rank, 0)
        }
        RegressVce::Ols | RegressVce::Jackknife(_) => (covariance_rank(&v_kept), 0),
        RegressVce::ClusterHc(_) => (covariance_rank(&v_kept), 0),
        _ => sandwich_ranks(&v_kept, &slope_positions),
    };
    let (df_m, f_stat): (f64, Option<f64>) = if matches!(effective_vce, RegressVce::Jackknife(_)) {
        // Black-box Stata 19.5: `vce(jackknife)` runs the model Wald F test over all active
        // non-constant coefficients using the submatrix `V_SS`: `e(df_m) = rank(V_SS)`, `e(F)` is
        // computed whenever `rank(V_SS) == test_indices.len()` and `df_r > 0` (even when
        // `rank(V_full) < design_rank`, e.g. 3 clusters with 2 slopes + `_cons`), and missing
        // for constant-only models or rank-deficient `V_SS`.
        let test_indices = &slope_positions;
        if test_indices.is_empty() {
            (0.0, None)
        } else {
            let m = test_indices.len();
            let v_sub =
                Mat::<f64>::from_fn(m, m, |r, c| v_kept[(test_indices[r], test_indices[c])]);
            let sub_rank = covariance_rank(&v_sub);
            let f = if sub_rank < m || df_r <= 0.0 {
                None
            } else {
                compute_unit_invariant_wald_f(&b_kept, &v_kept, test_indices)
            };
            (sub_rank as f64, f)
        }
    } else if matches!(effective_vce, RegressVce::ClusterHc(_)) {
        if cons_dropped_by_hascons {
            let text = "vce(hc2|hc3 clustvar) with a constant that hascons found";
            return Err(SessionError::not_implemented(text));
        }
        let n_clust = n_clust.unwrap_or(0);
        cluster_hc::model_test(&b_kept, &v_kept, &slope_positions, n_clust)
    } else if matches!(effective_vce, RegressVce::Ols) {
        let dm = if has_active_cons || cons_dropped_by_hascons {
            design_rank.saturating_sub(1) as f64
        } else if effective_tsscons {
            (design_rank as f64) - 1.0
        } else {
            n_slopes as f64
        };
        let f = if dm < 0.0 {
            None
        } else if dm == 0.0 {
            Some(0.0)
        } else if mse1 {
            Some(mss_clean / dm)
        } else if !is_zero_rss && df_resid > 0.0 && !iweight_saturated {
            Some((mss_clean / dm) / (rss_clean / df_resid))
        } else {
            None
        };
        (dm, f)
    } else if effective_tsscons {
        // Black-box Stata 19.5: `noconstant tsscons` with non-OLS VCE tests every active
        // predictor except the final column (`k_total - 1`, where `_cons` would live); with zero
        // active predictors (`regress y, noconstant tsscons vce(robust)`), `df_m = 0` and `F = .`.
        if design_rank == 0 {
            (0.0, None)
        } else {
            let last_col_active = k_total > 0 && kept_full_indices.last() == Some(&(k_total - 1));
            let test_indices: Vec<usize> = (0..design_rank)
                .filter(|&j| kept_full_indices[j] + 1 != k_total)
                .collect();
            let eff_df_m = if last_col_active {
                v_rank.saturating_sub(1)
            } else {
                v_rank
            };
            let f = if test_indices.is_empty() {
                Some(0.0)
            } else if v_rank < design_rank || (no_residuals && !depvar_omitted) || df_r <= 0.0 {
                None
            } else {
                compute_unit_invariant_wald_f(&b_kept, &v_kept, &test_indices)
            };
            (eff_df_m as f64, f)
        }
    } else if cons_dropped_by_hascons && design_rank <= 1 {
        // Black-box Stata 19.5: intercept-only `hascons` (`regress y one, hascons vce(robust|hc*|cluster)`)
        // reports `df_m = 0` and `F = 0`.
        (0.0, Some(0.0))
    } else {
        let f = if n_slopes == 0 {
            Some(0.0)
        } else if tested_rank < slope_positions.len()
            || (no_residuals && !depvar_omitted)
            || df_r <= 0.0
        {
            // Rank-deficient V relative to full active parameter vector (e.g. G=2 cluster or
            // HC2 singleton): Stata reports missing F and reduced df_m.
            None
        } else {
            let of_few_rows = |&&j: &&usize| {
                let column = expanded.full_columns[j].as_column();
                column.is_some_and(|column| column.listed(0, 0).is_some())
            };
            let n_dummies = kept_full_indices.iter().filter(of_few_rows).count();
            let solver = match n_dummies >= MIN_LISTED {
                true => WaldSolver::Cholesky,
                false => WaldSolver::FullPivots,
            };
            wald_f(&b_kept, &v_kept, &slope_positions, solver)
        };
        (tested_rank as f64, f)
    };

    // Embed `b_kept` and `v_kept` into full `k_total` arrays (with 0.0 on base/omitted/collinear cols).
    let mut b_full = vec![0.0f64; k_total];
    for (&full_j, &b) in kept_full_indices.iter().zip(&b_kept) {
        b_full[full_j] = b;
    }
    let v_full = embed_symmetric(&v_kept, 1.0, &kept_full_indices, k_total);

    // Assemble canonical Stata `e()` scalars and macros.
    let mut scalars = BTreeMap::new();
    scalars.insert("N".to_string(), StataScalar::from_f64(n_report));
    // `e(sum_w)`: the sum of the raw weights (`N` when unweighted).
    let sum_w = sample.weights().map_or(n_eff, |ws| ws.iter().sum::<f64>());
    scalars.insert("sum_w".to_string(), StataScalar::from_f64(sum_w));
    scalars.insert("df_m".to_string(), StataScalar::from_f64(df_m));
    scalars.insert("df_r".to_string(), StataScalar::from_f64(df_r));
    scalars.insert(
        "rank".to_string(),
        if k_total == 0 {
            StataScalar::Missing(StataMissing::Dot)
        } else {
            StataScalar::from_f64(v_rank as f64)
        },
    );
    scalars.insert(
        "F".to_string(),
        f_stat.map_or(
            StataScalar::Missing(StataMissing::Dot),
            StataScalar::from_f64,
        ),
    );
    scalars.insert(
        "r2".to_string(),
        r2.map_or(
            StataScalar::Missing(StataMissing::Dot),
            StataScalar::from_f64,
        ),
    );
    if let Some(v) = r2_a {
        scalars.insert("r2_a".to_string(), StataScalar::from_f64(v));
    } else if r2.is_none() || df_resid <= 0.0 {
        scalars.insert("r2_a".to_string(), StataScalar::Missing(StataMissing::Dot));
    }
    scalars.insert("rmse".to_string(), StataScalar::from_f64(rmse));
    scalars.insert("rss".to_string(), StataScalar::from_f64(rss_clean));
    scalars.insert("mss".to_string(), StataScalar::from_f64(mss_clean));
    if let Some(v) = ll {
        scalars.insert("ll".to_string(), StataScalar::from_f64(v));
    }
    if let Some(v) = ll_0 {
        scalars.insert("ll_0".to_string(), StataScalar::from_f64(v));
    }
    if let Some(g) = n_clust {
        scalars.insert("N_clust".to_string(), StataScalar::from_f64(g as f64));
    }
    if let Some((jk_summary, _)) = &jk_extra {
        scalars.insert(
            "N_reps".to_string(),
            StataScalar::from_f64(jk_summary.n_reps as f64),
        );
        scalars.insert(
            "N_misreps".to_string(),
            StataScalar::from_f64(jk_summary.n_misreps as f64),
        );
    }
    if matches!(effective_vce, RegressVce::ClusterHc(_)) || jk_extra.is_some() {
        let p_val = f_stat
            .map(|f| crate::estimation::ml_common::f_tail(df_m, df_r, f))
            .filter(|p| p.is_finite());
        scalars.insert(
            "p".to_string(),
            p_val.map_or(
                StataScalar::Missing(StataMissing::Dot),
                StataScalar::from_f64,
            ),
        );
    }

    if let Some(only) = &mut only {
        only.found = Some(RegressEstimates {
            stripes: expanded.spec.stripes(),
            b: b_full,
            v: v_full,
            scalars,
        });
        return Ok(());
    }

    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), "regress".to_string());
    macros.insert("depvar".to_string(), depvar.to_string());
    // Black-box Stata 19.5: both set for every `regress` fit (default and robust VCE).
    macros.insert("estat_cmd".to_string(), "regress_estat".to_string());
    macros.insert("marginsok".to_string(), "XB default".to_string());
    macros.insert("model".to_string(), "ols".to_string());
    macros.insert("predict".to_string(), "regres_p".to_string());
    macros.insert("properties".to_string(), "b V".to_string());
    macros.insert("title".to_string(), "Linear regression".to_string());
    match &effective_vce {
        RegressVce::Ols => {
            macros.insert("vce".to_string(), "ols".to_string());
        }
        RegressVce::Robust => {
            macros.insert("vce".to_string(), "robust".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        RegressVce::Hc2 => {
            macros.insert(
                "vce".to_string(),
                vce_macro_override.unwrap_or("hc2").to_string(),
            );
            macros.insert("vcetype".to_string(), "Robust HC2".to_string());
        }
        RegressVce::Hc3 => {
            macros.insert(
                "vce".to_string(),
                vce_macro_override.unwrap_or("hc3").to_string(),
            );
            macros.insert("vcetype".to_string(), "Robust HC3".to_string());
        }
        RegressVce::Cluster(cvar) => {
            macros.insert(
                "vce".to_string(),
                vce_macro_override.unwrap_or("cluster").to_string(),
            );
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cvar.clone());
        }
        RegressVce::ClusterHc(hc) => {
            let kind = if hc.hc3 { "3" } else { "2" };
            macros.insert("vce".to_string(), format!("hc{kind}"));
            macros.insert("vcetype".to_string(), format!("Robust HC{kind}"));
            macros.insert("clustvar".to_string(), hc.var.clone());
        }
        RegressVce::Jackknife(jk) => {
            macros.insert("vce".to_string(), "jackknife".to_string());
            macros.insert(
                "vcetype".to_string(),
                if jk.mse { "Jknife *" } else { "Jackknife" }.to_string(),
            );
            macros.insert("prefix".to_string(), "jackknife".to_string());
            macros.insert("marginsprop".to_string(), "minus".to_string());
            if jk.any_mse() {
                macros.insert("mse".to_string(), "mse".to_string());
            }
            if !jk.cluster.is_empty() {
                macros.insert("clustvar".to_string(), jk.cluster.join(" "));
            }
        }
    }
    if let Some(w) = weight {
        macros.insert("wtype".to_string(), w.kind.stata_name().to_string());
        macros.insert("wexp".to_string(), w.stata_wexp());
    }

    let stripes = expanded.spec.stripes();
    // Black-box Stata 19.5:
    // - Non-OLS `regress` (`robust`, `cluster`, `hc2`, `hc3`, `[pw]`/`[iw]`) posts
    //   `e(V_modelbased) = (X' W_raw X)^{-1}` (unscaled by s^2, using raw unnormalized weights).
    // - `vce(jackknife)` posts the full base-model `e(V)` as `e(V_modelbased)` (`s^2 * (X'WX)^{-1}`
    //   for unweighted/`[fw]`, robust sandwich for `[pw]`) plus `e(b_jk)` (pseudovalue mean).
    let mut extra_matrices = BTreeMap::new();
    if let Some((jk_summary, v_mb_kept)) = jk_extra {
        let v_mb_full = embed_symmetric(&v_mb_kept, 1.0, &kept_full_indices, k_total);
        let mut b_jk_full = vec![0.0f64; k_total];
        for (&full_j, &b) in kept_full_indices.iter().zip(&jk_summary.b_jk) {
            b_jk_full[full_j] = b;
        }
        extra_matrices.insert(
            "V_modelbased".to_string(),
            StataMatrix {
                rows: k_total,
                cols: k_total,
                row_stripes: stripes.clone(),
                col_stripes: stripes.clone(),
                values: v_mb_full.into_iter().map(MatrixCell::Finite).collect(),
                notes: Default::default(),
            },
        );
        extra_matrices.insert(
            "b_jk".to_string(),
            StataMatrix {
                rows: 1,
                cols: k_total,
                row_stripes: vec![(String::new(), "y1".to_string())],
                col_stripes: stripes.clone(),
                values: b_jk_full.into_iter().map(MatrixCell::Finite).collect(),
                notes: Default::default(),
            },
        );
    } else if exact_ols || !matches!(effective_vce, RegressVce::Ols) {
        let v_mb_scale = match sample.weight_kind() {
            _ if exact_ols || model_based.is_some() => 1.0,
            // Black-box Stata 19.5: the variance of `vce(ols)`, unlike after `vce(cluster cl)`.
            _ if is_cluster_hc && rss_clean == 0.0 => 0.0,
            _ if is_cluster_hc && is_fweight => rss_clean / df_resid,
            _ if is_cluster_hc => rss_clean / (n_rows - design_rank) as f64,
            Some(WeightKind::Analytic | WeightKind::Probability | WeightKind::Importance)
                if sum_w > 0.0 =>
            {
                (n_rows as f64) / sum_w
            }
            _ => 1.0,
        };
        let v_mb_full = embed_symmetric(
            model_based.as_ref().unwrap_or(&xtx_inv),
            v_mb_scale,
            &kept_full_indices,
            k_total,
        );
        extra_matrices.insert(
            match exact_ols {
                true => UNSCALED_INVERSE.to_string(),
                false => "V_modelbased".to_string(),
            },
            StataMatrix {
                rows: k_total,
                cols: k_total,
                row_stripes: stripes.clone(),
                col_stripes: stripes.clone(),
                values: v_mb_full.into_iter().map(MatrixCell::Finite).collect(),
                notes: Default::default(),
            },
        );
    }

    if let Some(adj_df) = adj_df {
        let mut values = vec![MatrixCell::Finite(0.0); k_total];
        for (&full, &df) in kept_full_indices.iter().zip(&adj_df) {
            values[full] = match df.is_finite() {
                true => MatrixCell::Finite(df),
                false => MatrixCell::Missing(StataMissing::Dot),
            };
        }
        extra_matrices.insert(
            crate::estimation::result::ADJUSTED_DF.to_string(),
            StataMatrix {
                rows: 1,
                cols: k_total,
                row_stripes: vec![(String::new(), "BM".to_string())],
                col_stripes: stripes.clone(),
                values,
                notes: Default::default(),
            },
        );
    }

    if let Some((sd_y, beta_sd_x)) = beta_sd_y_and_x {
        let mut beta_col_stripes = Vec::with_capacity(beta_sd_x.len());
        let mut beta_values = Vec::with_capacity(beta_sd_x.len());
        for (j, sx) in beta_sd_x {
            beta_col_stripes.push(stripes[j].clone());
            let cell = match (sd_y, sx) {
                (Some(sy), Some(sx)) => standardized_beta(b_full[j], sx, sy)
                    .map_or(MatrixCell::Missing(StataMissing::Dot), MatrixCell::Finite),
                _ => MatrixCell::Missing(StataMissing::Dot),
            };
            beta_values.push(cell);
        }
        extra_matrices.insert(
            "beta".to_string(),
            StataMatrix {
                rows: 1,
                cols: beta_col_stripes.len(),
                row_stripes: vec![(String::new(), "r1".to_string())],
                col_stripes: beta_col_stripes,
                values: beta_values,
                notes: Default::default(),
            },
        );
    }

    let design = expanded.spec;
    drop(expanded.full_columns);
    drop(y_vals);

    if cancel.is_cancelled() {
        return Err(SessionError::interrupted());
    }
    let defer_esample = session.defer_esample();
    let result = EstimationResult {
        cmd: "regress".to_string(),
        depvar: depvar.to_string(),
        title: "Linear regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: if defer_esample {
            Vec::new()
        } else {
            sample.kept_mask()
        },
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };

    let publish_res = result.publish_owned_with_display_and_sample_rows(
        session,
        level,
        display,
        defer_esample.then(|| sample.kept_rows()),
    );
    if let Some(err) = deferred_pre_rep_err {
        return Err(err);
    }
    publish_res
}

/// Omits what `_rmcoll` omits from the list. Whether there was anything. The list is tested beside
/// a `constant` or not: `noconstant hascons` has one in the design, but not here.
fn omit_like_rmcoll(
    expanded: &mut BorrowedDesignMatrix<'_>,
    constant: bool,
    weights: Option<&[f64]>,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<bool, SessionError> {
    let mut order = expanded.spec.active_col_indices();
    if expanded.spec.include_constant {
        order.pop();
    }
    order.sort_by_key(|&c| screen_class(&expanded.spec.columns[c]));
    let columns: Vec<ColumnRef<'_>> = (order.iter())
        .map(|&c| expanded.full_columns[c].as_column())
        .collect::<Option<_>>()
        .expect("active slope column has values");
    let kept = gram::screen_collinear_sequential(
        &columns, 0, None, weights, constant, false, 1e-9, threads, cancel,
    )?
    .kept_slots;
    for (slot, &c) in order.iter().enumerate() {
        if !kept.contains(&slot) {
            expanded.spec.mark_collinear_omitted(c);
            expanded.full_columns[c] = DesignColumnView::Zero;
        }
    }
    Ok(kept.len() < order.len())
}

/// Whether a term has a factor-variable operator other than a single `c.`.
pub(crate) fn has_factor_terms(terms: &ParsedTermList) -> bool {
    let plain = |a: &FactorAtom| matches!(a, FactorAtom::Continuous { omitted: false, .. });
    (terms.terms.iter()).any(|t| t.atoms.len() > 1 || !t.atoms.iter().all(plain))
}

/// Column-pivoted collinearity sweep using the shared Gram + TSQR engine.
///
/// Candidates whose plain weighted sum of squares (centered when `centered = true`, raw otherwise)
/// overflows (`!d.is_finite()`) or underflows to zero (`d <= 0.0`) are omitted before the TSQR
/// sweep (same plain-Gram overflow/underflow guard as `solve_ols_pivoted`).
pub(crate) fn pivoted_collinearity_sweep_with_threads(
    candidates: &[usize],
    cols: &[&[f64]],
    weights: Option<&[f64]>,
    centered: bool,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<(Vec<usize>, Vec<usize>), SessionError> {
    let screen = RegressScreen::BySize;
    collinearity_sweep(candidates, cols, weights, centered, screen, threads, cancel)
}

/// The same with the choice of the screen; the caller has put the candidates in its order.
pub(crate) fn collinearity_sweep(
    candidates: &[usize],
    cols: &[&[f64]],
    weights: Option<&[f64]>,
    centered: bool,
    screen: RegressScreen,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<(Vec<usize>, Vec<usize>), SessionError> {
    let tol = screen.tol();
    let screen = match screen {
        RegressScreen::BySize | RegressScreen::Passed => gram::pivoted_mgs_on_small_matrix,
        RegressScreen::ByClass => gram::sequential_ols_mgs_on_small_matrix,
    };
    let m = candidates.len();
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if centered {
        let cg = gram::stream_centered_gram(cols, None, weights, threads, cancel)?;
        let valid_slots: Vec<usize> = (0..m)
            .filter(|&j| {
                let d = cg.gram[j * m + j];
                d.is_finite() && d > 0.0
            })
            .collect();
        if valid_slots.is_empty() {
            return Ok((Vec::new(), candidates.to_vec()));
        }
        let sub_cols: Vec<&[f64]> = valid_slots.iter().map(|&j| cols[j]).collect();
        let sub_pivots: Vec<f64> = valid_slots.iter().map(|&j| cg.pivots[j]).collect();
        let sub_shifted: Vec<f64> = valid_slots.iter().map(|&j| cg.shifted_means[j]).collect();
        let sub_candidates: Vec<usize> = valid_slots.iter().map(|&j| candidates[j]).collect();
        let r_all = gram::chunked_tsqr_factor(
            &sub_cols,
            None,
            Some(&sub_pivots),
            Some(&sub_shifted),
            weights,
            threads,
            cancel,
        )?;
        let (sub_kept, _sub_dropped) = screen(&r_all, &sub_candidates, tol);
        let mut is_kept = vec![false; m];
        let mut kept = Vec::with_capacity(sub_kept.len());
        for s in sub_kept {
            let orig_slot = valid_slots[s];
            is_kept[orig_slot] = true;
            kept.push(candidates[orig_slot]);
        }
        let dropped: Vec<usize> = (0..m)
            .filter(|&j| !is_kept[j])
            .map(|j| candidates[j])
            .collect();
        Ok((kept, dropped))
    } else {
        let ug = gram::stream_uncentered_gram(cols, None, weights, threads, cancel)?;
        let valid_slots: Vec<usize> = (0..m)
            .filter(|&j| {
                let d = ug.gram[j * m + j];
                d.is_finite() && d > 0.0
            })
            .collect();
        if valid_slots.is_empty() {
            return Ok((Vec::new(), candidates.to_vec()));
        }
        let sub_cols: Vec<&[f64]> = valid_slots.iter().map(|&j| cols[j]).collect();
        let sub_candidates: Vec<usize> = valid_slots.iter().map(|&j| candidates[j]).collect();
        let r_all =
            gram::chunked_tsqr_factor(&sub_cols, None, None, None, weights, threads, cancel)?;
        let (sub_kept, _sub_dropped) = screen(&r_all, &sub_candidates, tol);
        let mut is_kept = vec![false; m];
        let mut kept = Vec::with_capacity(sub_kept.len());
        for s in sub_kept {
            let orig_slot = valid_slots[s];
            is_kept[orig_slot] = true;
            kept.push(candidates[orig_slot]);
        }
        let dropped: Vec<usize> = (0..m)
            .filter(|&j| !is_kept[j])
            .map(|j| candidates[j])
            .collect();
        Ok((kept, dropped))
    }
}

fn count_clusters(session: &StataSession, cvar: &str, kept_rows: &[usize]) -> usize {
    let c_col = session
        .dataset()
        .variable(cvar)
        .expect("validated cluster var")
        .data();
    if c_col.is_numeric() {
        let mut keys = std::collections::HashSet::new();
        for &orig_row in kept_rows {
            if let Some(k) = c_col.native_num_sort_key(orig_row) {
                keys.insert(k);
            }
        }
        keys.len()
    } else {
        let mut keys = std::collections::HashSet::new();
        for &orig_row in kept_rows {
            if let Some(s) = c_col.str_bytes_at(orig_row)
                && !s.is_empty()
            {
                keys.insert(s);
            }
        }
        keys.len()
    }
}

/// `e(rank)` from `e(V)`: what [`sym_invsym_pivoted`] finds. Black-box Stata 19.5: the limits are
/// 1e-9 of a variance and 1e-19, so the coefficient of GDP in dollars does not count.
fn covariance_rank(v: &Mat<f64>) -> usize {
    let n = v.nrows();
    if eigenvalues_exceed(rounding_of_correlations(n), v) {
        return n;
    }
    let cells: Vec<f64> = (0..n * n).map(|at| v[(at / n, at % n)]).collect();
    if cells.iter().any(|v| !v.is_finite()) {
        return 0;
    }
    sym_invsym_pivoted(&cells, n).1
}

/// Rounding in a Cholesky or a sweep of `n` columns is like a change of the correlations whose
/// eigenvalues are below this, `n^2` times the machine precision.
fn rounding_of_correlations(n: usize) -> f64 {
    f64::max(1e-7, 20.0 * (n * n) as f64 * f64::EPSILON)
}

/// `scale * v` as rows of `n` terms, of which `v` has those `at` these places. Both halves get the
/// mean of the two. With thousands of terms, going through it in tiles saves waiting for memory.
fn embed_symmetric(v: &Mat<f64>, scale: f64, at: &[usize], n: usize) -> Vec<f64> {
    const TILE: usize = 32;
    let mut full = vec![0.0f64; n * n];
    let tiles = |from: usize| (from..at.len()).step_by(TILE);
    for (rows, cols) in tiles(0).flat_map(|rows| tiles(rows).map(move |cols| (rows, cols))) {
        for c in cols..at.len().min(cols + TILE) {
            for r in rows..(c + 1).min(rows + TILE) {
                let (upper, lower) = (scale * v[(r, c)], scale * v[(c, r)]);
                let mean = if r == c { upper } else { 0.5 * (upper + lower) };
                full[at[r] * n + at[c]] = mean;
                full[at[c] * n + at[r]] = mean;
            }
        }
    }
    full
}

/// Whether the variances alone show that `v`, a multiple of the `inverse` of `X'WX`, has full rank for
/// [`covariance_rank`]. `squares` is the diagonal of `X'WX`.
///
/// The sweep leaves the least of a variance if it takes all others first: `v / (squares * inverse)`.
/// The sum of `squares * inverse` is also at least the inverse of the smallest eigenvalue of the
/// correlations, which has to be ten times their rounding.
fn variances_show_full_rank(v: &Mat<f64>, inverse: &Mat<f64>, squares: &[f64]) -> bool {
    let mut sum = 0.0;
    let mut enough_left = squares.len() == v.nrows();
    for (j, square) in squares.iter().enumerate() {
        let inflation = square * inverse[(j, j)];
        sum += inflation;
        let variance = v[(j, j)];
        // It is at least 1, unless the squares are too small for a number.
        enough_left &= inflation > 0.5 && variance.is_finite() && variance / inflation > 1e-18;
    }
    enough_left && sum * rounding_of_correlations(v.nrows()) <= 0.1
}

/// Whether all pivots and eigenvalues of `v` and of any block of it are above every limit here. The
/// strictest is 1e-9 of the largest eigenvalue of the correlations, which is at most their trace.
fn is_far_from_singular(v: &Mat<f64>) -> bool {
    eigenvalues_exceed(1e-8 * v.nrows() as f64, v)
}

/// Whether `margin` can be taken from the diagonal of the correlations and they stay positive
/// definite. A pivot of the sweep is at least their smallest eigenvalue times its variance.
fn eigenvalues_exceed(margin: f64, v: &Mat<f64>) -> bool {
    let n = v.nrows();
    let least = (0..n).map(|i| v[(i, i)]).fold(f64::INFINITY, f64::min);
    if least.is_nan() || least * margin <= 1e-18 {
        return false;
    }
    let mut shifted = correlations(v);
    for i in 0..n {
        shifted[(i, i)] -= margin;
    }
    shifted.llt(faer::Side::Lower).is_ok()
}

fn correlations(v: &Mat<f64>) -> Mat<f64> {
    let scale: Vec<f64> = (0..v.nrows()).map(|i| v[(i, i)].sqrt()).collect();
    Mat::from_fn(v.nrows(), v.nrows(), |r, c| {
        let scale = scale[r] * scale[c];
        if scale > 0.0 { v[(r, c)] / scale } else { 0.0 }
    })
}

/// The number of eigenvalues of the correlations above a `share` of the largest.
fn correlation_rank(v: &Mat<f64>, share: f64) -> usize {
    let (n, of) = (v.nrows(), correlations(v));
    let cells: Vec<f64> = (0..n * n).map(|at| of[(at / n, at % n)]).collect();
    eigenvalue_rank(&cells, n, share)
}

/// The number of terms in a row-major `e(V)` that are not nearly collinear, whatever their units.
pub(crate) fn terms_by_variance(v: &[f64], n: usize) -> usize {
    let counts = |i: &usize| (1e-30..f64::INFINITY).contains(&v[i * n + i]);
    let terms: Vec<usize> = (0..n).filter(counts).collect();
    let v = Mat::from_fn(terms.len(), terms.len(), |r, c| v[terms[r] * n + terms[c]]);
    if terms.is_empty() || is_far_from_singular(&v) {
        return terms.len();
    }
    correlation_rank(&v, 1e-10)
}

/// `e(rank)` and `e(df_m)` of a robust or cluster `e(V)`; `e(F)` is missing if the second is below
/// the number of `slopes`.
///
/// Black-box Stata 19.5: both are pivots of a sweep, as in [`covariance_rank`]. But the matrix of
/// nearly collinear regressors is less exact there than here, and rounding hides what is small
/// beside the largest eigenvalue of the correlations: 1e-9 among the slopes, 1e-10 with `_cons`. Of
/// 1,728 random fits this tells for 1,389 whether `e(F)` is missing. The rest are in no order.
fn sandwich_ranks(v: &Mat<f64>, slopes: &[usize]) -> (usize, usize) {
    let (n, m) = (v.nrows(), slopes.len());
    if is_far_from_singular(v) {
        return (n, m);
    }
    let rank = covariance_rank(v);
    if rank == 0 {
        return (0, 0);
    }
    let block = Mat::from_fn(m, m, |r, c| v[(slopes[r], slopes[c])]);
    let whole = correlation_rank(v, 1e-10);
    let tested = covariance_rank(&block).min(correlation_rank(&block, 1e-9));
    (rank.min(whole), tested.min(whole.saturating_sub(n - m)))
}

/// Compute unit-invariant Wald model `F = (1/m) * b_S' V_SS^{-1} b_S` by solving in standardized
/// correlation coordinates `R = D^{-1} V_SS D^{-1}` and `d = D^{-1} b_S`.
pub(crate) fn compute_unit_invariant_wald_f(
    b_kept: &[f64],
    v_kept: &Mat<f64>,
    test_indices: &[usize],
) -> Option<f64> {
    wald_f(b_kept, v_kept, test_indices, WaldSolver::FullPivots)
}

/// How [`wald_f`] solves for the correlations.
#[derive(Clone, Copy, PartialEq)]
enum WaldSolver {
    FullPivots,
    /// For thousands of dummies, where the search for pivots takes seconds. Correlations that are far
    /// from singular need no pivots; the last digits differ from those of the other way.
    Cholesky,
}

fn wald_f(
    b_kept: &[f64],
    v_kept: &Mat<f64>,
    test_indices: &[usize],
    solver: WaldSolver,
) -> Option<f64> {
    let m = test_indices.len();
    if m == 0 {
        return None;
    }
    let mut std_devs = Vec::with_capacity(m);
    for &idx in test_indices {
        let diag = v_kept[(idx, idx)];
        if !diag.is_finite() || diag <= 1e-30 {
            return None;
        }
        std_devs.push(diag.sqrt());
    }
    let d_vec = Mat::<f64>::from_fn(m, 1, |i, _| b_kept[test_indices[i]] / std_devs[i]);
    let corr = Mat::<f64>::from_fn(m, m, |r, c| {
        if r == c {
            1.0
        } else {
            v_kept[(test_indices[r], test_indices[c])] / (std_devs[r] * std_devs[c])
        }
    });

    // With many coefficients, the singular values take most of the time.
    let far_from_singular = is_far_from_singular(&corr);
    if !far_from_singular {
        let svals = dense::singular_values(corr.as_ref()).ok()?;
        let max_sv = svals.first().copied().unwrap_or(0.0);
        let min_sv = svals.last().copied().unwrap_or(0.0);
        if max_sv <= 0.0 || !min_sv.is_finite() || min_sv <= 1e-10 * max_sv {
            return None;
        }
    }

    let sol = match solver {
        WaldSolver::Cholesky if far_from_singular => {
            dense::solve_positive_definite(corr.as_ref(), d_vec.as_ref())?
        }
        _ => dense::solve(corr.as_ref(), d_vec.as_ref()),
    };
    let mut quad = 0.0f64;
    for i in 0..m {
        quad += d_vec[(i, 0)] * sol[(i, 0)];
    }
    let f = quad / (m as f64);
    f.is_finite().then_some(f)
}

/// Direct, shift-invariant leave-subset-out OLS solve used as an exact fallback whenever the
/// fast Sherman–Morrison (`1 - h_i <= 1e-2`) or cluster Gram downdate (`S_rem_jj <= 1e-2 * ...`
/// or ill-conditioned fast solve) risks catastrophic cancellation (e.g., `1e7+` outlier clusters
/// or observations). Re-centers slopes around the complement's own weighted mean in `Centered`
/// mode so extreme outliers never bias conditioning or trigger false replicate drops.
fn solve_regress_leave_subset_out(
    vce_design: &VceDesign<'_>,
    y_vals: &[f64],
    n_rows: usize,
    row_weight: impl Fn(usize) -> f64,
) -> Option<Vec<f64>> {
    match vce_design {
        VceDesign::Centered { slope_cols, .. } => {
            let r_s = slope_cols.len();
            let mut pivot_row: Option<usize> = None;
            let mut w_tot = 0.0f64;
            for i in 0..n_rows {
                let wi = row_weight(i);
                if wi > 0.0 {
                    if pivot_row.is_none() {
                        pivot_row = Some(i);
                    }
                    w_tot += wi;
                }
            }
            let piv = pivot_row?;
            if !(w_tot > 0.0 && w_tot.is_finite()) {
                return None;
            }
            let pivot_x: Vec<f64> = (0..r_s).map(|j| slope_cols[j][piv]).collect();
            let pivot_y = y_vals[piv];
            let mut sum_dx = vec![0.0f64; r_s];
            let mut sum_dy = 0.0f64;
            for i in 0..n_rows {
                let wi = row_weight(i);
                if wi <= 0.0 {
                    continue;
                }
                sum_dy += wi * (y_vals[i] - pivot_y);
                for j in 0..r_s {
                    sum_dx[j] += wi * (slope_cols[j][i] - pivot_x[j]);
                }
            }
            let shifted_y = sum_dy / w_tot;
            let shifted_x: Vec<f64> = sum_dx.iter().map(|&s| s / w_tot).collect();
            let mean_y = pivot_y + shifted_y;
            let mean_x: Vec<f64> = (0..r_s).map(|j| pivot_x[j] + shifted_x[j]).collect();
            if r_s == 0 {
                return mean_y.is_finite().then(|| vec![mean_y]);
            }

            let mut s_rem = vec![0.0f64; r_s * r_s];
            let mut s_xy = vec![0.0f64; r_s];
            let mut dx = vec![0.0f64; r_s];
            for i in 0..n_rows {
                let wi = row_weight(i);
                if wi <= 0.0 {
                    continue;
                }
                let dy = (y_vals[i] - pivot_y) - shifted_y;
                for j in 0..r_s {
                    dx[j] = (slope_cols[j][i] - pivot_x[j]) - shifted_x[j];
                }
                let wdy = wi * dy;
                for a in 0..r_s {
                    let dxa = dx[a];
                    s_xy[a] += wdy * dxa;
                    let wdxa = wi * dxa;
                    for c in 0..=a {
                        s_rem[a * r_s + c] += wdxa * dx[c];
                    }
                }
            }
            let mut d_inv = vec![0.0f64; r_s];
            for a in 0..r_s {
                let da = s_rem[a * r_s + a];
                if !da.is_finite() || da <= 0.0 {
                    return None;
                }
                d_inv[a] = 1.0 / da.sqrt();
                for c in 0..a {
                    s_rem[c * r_s + a] = s_rem[a * r_s + c];
                }
            }
            let corr = Mat::<f64>::from_fn(r_s, r_s, |r, c| {
                if r == c {
                    1.0
                } else {
                    s_rem[r * r_s + c] * d_inv[r] * d_inv[c]
                }
            });
            let svals = dense::singular_values(corr.as_ref()).ok()?;
            let max_sv = svals.first().copied().unwrap_or(0.0);
            let min_sv = svals.last().copied().unwrap_or(0.0);
            if max_sv <= 0.0 || !min_sv.is_finite() || min_sv <= 1e-12 * max_sv {
                return None;
            }
            let rhs_scaled = Mat::<f64>::from_fn(r_s, 1, |r, _| s_xy[r] * d_inv[r]);
            let u_sol = dense::solve(corr.as_ref(), rhs_scaled.as_ref());
            let mut b_rep = Vec::with_capacity(r_s + 1);
            let mut xbar_b = 0.0f64;
            for j in 0..r_s {
                let bj = d_inv[j] * u_sol[(j, 0)];
                if !bj.is_finite() {
                    return None;
                }
                b_rep.push(bj);
                xbar_b += mean_x[j] * bj;
            }
            let b_cons = mean_y - xbar_b;
            if !b_cons.is_finite() {
                return None;
            }
            b_rep.push(b_cons);
            Some(b_rep)
        }
        VceDesign::Uncentered { cols, .. } => {
            let p = cols.len();
            if p == 0 {
                return Some(Vec::new());
            }
            let mut g_rem = vec![0.0f64; p * p];
            let mut g_xy = vec![0.0f64; p];
            let mut x_row = vec![0.0f64; p];
            for i in 0..n_rows {
                let wi = row_weight(i);
                if wi <= 0.0 {
                    continue;
                }
                let wdy = wi * y_vals[i];
                for j in 0..p {
                    x_row[j] = cols[j][i];
                }
                for a in 0..p {
                    let xa = x_row[a];
                    g_xy[a] += wdy * xa;
                    let wxa = wi * xa;
                    for c in 0..=a {
                        g_rem[a * p + c] += wxa * x_row[c];
                    }
                }
            }
            let mut d_inv = vec![0.0f64; p];
            for a in 0..p {
                let da = g_rem[a * p + a];
                if !da.is_finite() || da <= 0.0 {
                    return None;
                }
                d_inv[a] = 1.0 / da.sqrt();
                for c in 0..a {
                    g_rem[c * p + a] = g_rem[a * p + c];
                }
            }
            let corr = Mat::<f64>::from_fn(p, p, |r, c| {
                if r == c {
                    1.0
                } else {
                    g_rem[r * p + c] * d_inv[r] * d_inv[c]
                }
            });
            let svals = dense::singular_values(corr.as_ref()).ok()?;
            let max_sv = svals.first().copied().unwrap_or(0.0);
            let min_sv = svals.last().copied().unwrap_or(0.0);
            if max_sv <= 0.0 || !min_sv.is_finite() || min_sv <= 1e-12 * max_sv {
                return None;
            }
            let rhs_scaled = Mat::<f64>::from_fn(p, 1, |r, _| g_xy[r] * d_inv[r]);
            let u_sol = dense::solve(corr.as_ref(), rhs_scaled.as_ref());
            let mut b_rep = Vec::with_capacity(p);
            for j in 0..p {
                let bj = d_inv[j] * u_sol[(j, 0)];
                if !bj.is_finite() {
                    return None;
                }
                b_rep.push(bj);
            }
            Some(b_rep)
        }
    }
}

/// Check whether a nested inner jackknife chain `[head, rest...]` succeeds (`rc == 0`) on a
/// replicate subsample given by per-row weights `w_sub` (`w_sub[i] == 0.0` drops row `i`).
/// Short-circuits as soon as accumulated valid inner replicate weight reaches `2.0`.
#[allow(clippy::too_many_arguments)]
fn regress_inner_chain_feasible(
    session: &StataSession,
    inner_chain: &[crate::estimation::ml_common::JackknifeOpts],
    vce_design: &VceDesign<'_>,
    y_vals: &[f64],
    w_sub: &[f64],
    weight_kind: Option<WeightKind>,
    kept_rows: &[usize],
    p: usize,
    cancel: &crate::session::CancelToken,
) -> Result<bool, SessionError> {
    let Some((head, rest)) = inner_chain.split_first() else {
        return Ok(true);
    };
    let n_rows = w_sub.len();
    let is_fweight = weight_kind == Some(WeightKind::Frequency);
    let allow_single = weight_kind == Some(WeightKind::Probability) && !head.mse;
    let min_valid_count = if allow_single { 1usize } else { 2usize };
    let min_valid_m = if allow_single { 1.0 } else { 2.0 };
    let active: Vec<usize> = (0..n_rows).filter(|&i| w_sub[i] > 0.0).collect();
    let w_tot: f64 = active.iter().map(|&i| w_sub[i]).sum();
    let mut w_next = vec![0.0f64; n_rows];

    if !head.cluster.is_empty() {
        let active_orig: Vec<usize> = active.iter().map(|&i| kept_rows[i]).collect();
        let Ok((ids, g_count)) = crate::estimation::ml_common::multi_cluster_groups(
            session,
            &head.cluster,
            &active_orig,
        ) else {
            return Ok(false);
        };
        if g_count < 3 {
            return Ok(false);
        }
        let mut g_counts = vec![0usize; g_count];
        for &g in &ids {
            g_counts[g] += 1;
        }
        let cluster_fw = if is_fweight {
            let w_active: Vec<f64> = active.iter().map(|&i| w_sub[i]).collect();
            let Ok(cfw) =
                crate::estimation::ml_common::validate_cluster_fweights(&ids, g_count, &w_active)
            else {
                return Ok(false);
            };
            Some(cfw)
        } else {
            None
        };
        let mut valid_count = 0usize;
        let mut valid_m_sum = 0.0f64;
        for g in 0..g_count {
            cancel.check()?;
            let m_g = cluster_fw.as_ref().map_or(1.0, |cfw| cfw[g]);
            let n_rem_ok = if is_fweight {
                w_tot - (g_counts[g] as f64) >= (p as f64).max(2.0)
            } else {
                active.len().saturating_sub(g_counts[g]) >= p.max(2)
            };
            if !n_rem_ok {
                continue;
            }
            w_next.copy_from_slice(w_sub);
            for (k, &pos) in active.iter().enumerate() {
                if ids[k] == g {
                    w_next[pos] = if is_fweight {
                        (w_sub[pos] - 1.0).max(0.0)
                    } else {
                        0.0
                    };
                }
            }
            if p > 0
                && solve_regress_leave_subset_out(vce_design, y_vals, n_rows, |i| w_next[i])
                    .is_none()
            {
                continue;
            }
            if !rest.is_empty()
                && !regress_inner_chain_feasible(
                    session,
                    rest,
                    vce_design,
                    y_vals,
                    &w_next,
                    weight_kind,
                    kept_rows,
                    p,
                    cancel,
                )?
            {
                continue;
            }
            valid_count += 1;
            valid_m_sum += m_g;
            if valid_count >= min_valid_count && valid_m_sum >= min_valid_m {
                return Ok(true);
            }
        }
        Ok(false)
    } else {
        let mut valid_count = 0usize;
        let mut valid_m_sum = 0.0f64;
        for &pos in &active {
            cancel.check()?;
            let m_r = if is_fweight { w_sub[pos] } else { 1.0 };
            let n_rem_ok = if is_fweight {
                w_tot - 1.0 >= (p as f64).max(2.0)
            } else {
                active.len().saturating_sub(1) >= p.max(2)
            };
            if !n_rem_ok {
                continue;
            }
            w_next.copy_from_slice(w_sub);
            w_next[pos] = if is_fweight {
                (w_sub[pos] - 1.0).max(0.0)
            } else {
                0.0
            };
            if p > 0
                && solve_regress_leave_subset_out(vce_design, y_vals, n_rows, |i| w_next[i])
                    .is_none()
            {
                continue;
            }
            if !rest.is_empty()
                && !regress_inner_chain_feasible(
                    session,
                    rest,
                    vce_design,
                    y_vals,
                    &w_next,
                    weight_kind,
                    kept_rows,
                    p,
                    cancel,
                )?
            {
                continue;
            }
            valid_count += 1;
            valid_m_sum += m_r;
            if valid_count >= min_valid_count && valid_m_sum >= min_valid_m {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Exact shift-invariant jackknife covariance & pseudovalue mean for `regress`.
///
/// - **Unclustered:** exact Sherman–Morrison rank-1 downdate in centered coordinates (or raw
///   coordinates for `noconstant`/`hascons`) when `1 - h_i > 1e-2`, falling back to
///   [`solve_regress_leave_subset_out`] (complement-recentered direct solve) for high-leverage
///   observations/outliers (`1 - h_i <= 1e-2`), accumulated via West's (1979) weighted online
///   covariance in `O(p^2)` memory. For `[fw]`, deleting 1 unit reduces `w_i` by `1.0` with
///   replicate multiplicity `m_i = w_i` (matching Stata 19.5).
/// - **Clustered:** single-pass per-cluster Gram & residual-score accumulation `O(N p^2)` with
///   complement-recentered [`solve_regress_leave_subset_out`] fallback whenever any diagonal or
///   complement-centered slope variance drops below `1%` of total energy or the fast equilibrated
///   correlation matrix has `min_sv <= 1e-4 * max_sv`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn compute_regress_jackknife(
    session: &StataSession,
    jk: &crate::estimation::ml_common::JackknifeOpts,
    inner_chain: &[crate::estimation::ml_common::JackknifeOpts],
    vce_design: &VceDesign<'_>,
    y_vals: &[f64],
    b_kept: &[f64],
    residuals: &[f64],
    w_eff: Option<&[f64]>,
    weight_kind: Option<WeightKind>,
    n_rows: usize,
    n_eff: f64,
    kept_rows: &[usize],
    cancel: &crate::session::CancelToken,
) -> Result<
    (
        Mat<f64>,
        crate::estimation::ml_common::JackknifeSummary,
        Option<usize>,
    ),
    crate::estimation::ml_common::JackknifeError,
> {
    use crate::estimation::ml_common::JackknifeError;

    let is_fweight = weight_kind == Some(WeightKind::Frequency);
    let allow_single_rep = weight_kind == Some(WeightKind::Probability) && !jk.mse;
    let p = b_kept.len();
    let mut w_rep_buf = if inner_chain.is_empty() {
        Vec::new()
    } else {
        vec![0.0f64; n_rows]
    };
    if !jk.cluster.is_empty() {
        let (row_cluster, g_count) =
            crate::estimation::ml_common::multi_cluster_groups(session, &jk.cluster, kept_rows)
                .map_err(JackknifeError::PreRep)?;
        if g_count < 3 {
            return Err(JackknifeError::PreRep(SessionError::runtime(
                459,
                "insufficient number of clusters",
            )));
        }
        let mut g_row_counts = vec![0usize; g_count];
        for &g in &row_cluster {
            g_row_counts[g] += 1;
        }
        let cluster_fw = if is_fweight {
            Some(
                crate::estimation::ml_common::validate_cluster_fweights(
                    &row_cluster,
                    g_count,
                    w_eff.expect("fweight has weights"),
                )
                .map_err(JackknifeError::PreRep)?,
            )
        } else {
            None
        };
        if p == 0 {
            let mut reps = Vec::with_capacity(g_count);
            for (g, &cnt) in g_row_counts.iter().enumerate() {
                let m_g = cluster_fw.as_ref().map_or(1.0, |cfw| cfw[g]);
                let ok = if m_g > 1.0 {
                    n_eff - (cnt as f64) >= 2.0
                } else {
                    n_rows.saturating_sub(cnt) >= 2
                };
                if ok {
                    if !inner_chain.is_empty() {
                        for i in 0..n_rows {
                            let wi = w_eff.map_or(1.0, |ws| ws[i]);
                            w_rep_buf[i] = if row_cluster[i] == g {
                                if is_fweight { (wi - 1.0).max(0.0) } else { 0.0 }
                            } else {
                                wi
                            };
                        }
                        if !regress_inner_chain_feasible(
                            session,
                            inner_chain,
                            vce_design,
                            y_vals,
                            &w_rep_buf,
                            weight_kind,
                            kept_rows,
                            p,
                            cancel,
                        )
                        .map_err(JackknifeError::PostRep)?
                        {
                            continue;
                        }
                    }
                    reps.push((Vec::new(), m_g));
                }
            }
            let summary = crate::estimation::ml_common::aggregate_jackknife(
                &[],
                &reps,
                g_count,
                jk.mse,
                allow_single_rep,
            )
            .map_err(JackknifeError::PostRep)?;
            return Ok((Mat::<f64>::zeros(0, 0), summary, Some(g_count)));
        }

        let r_s_centered = match vce_design {
            VceDesign::Centered { slope_cols, .. } => Some(slope_cols.len()),
            VceDesign::Uncentered { .. } => None,
        };
        let mut g_gram = vec![0.0f64; g_count * p * p];
        let mut g_rhs = vec![0.0f64; g_count * p];
        let mut g_wsum = vec![0.0f64; g_count];
        let mut g_sum_z = vec![0.0f64; g_count * r_s_centered.unwrap_or(0)];
        let mut tot_gram = vec![0.0f64; p * p];
        let mut z_row = vec![0.0f64; p];

        let fill_z = |i: usize, z: &mut [f64]| match vce_design {
            VceDesign::Centered {
                slope_cols,
                x_pivots,
                x_shifted,
                ..
            } => {
                let r_s = slope_cols.len();
                for j in 0..r_s {
                    z[j] = (slope_cols[j][i] - x_pivots[j]) - x_shifted[j];
                }
                z[r_s] = 1.0;
            }
            VceDesign::Uncentered { cols, .. } => {
                for j in 0..p {
                    z[j] = cols[j][i];
                }
            }
        };

        for i in 0..n_rows {
            if (i & 4095) == 0 {
                cancel.check().map_err(JackknifeError::PostRep)?;
            }
            let g = row_cluster[i];
            let wi = w_eff.map_or(1.0, |ws| ws[i]);
            let ei = residuals[i];
            fill_z(i, &mut z_row);
            g_wsum[g] += wi;
            if let Some(r_s) = r_s_centered {
                let zbase = g * r_s;
                for j in 0..r_s {
                    g_sum_z[zbase + j] += wi * z_row[j];
                }
            }
            let gram_base = g * p * p;
            let rhs_base = g * p;
            let neg_we = -wi * ei;
            for a in 0..p {
                let za = z_row[a];
                g_rhs[rhs_base + a] += neg_we * za;
                let wza = wi * za;
                for c in 0..=a {
                    let prod = wza * z_row[c];
                    g_gram[gram_base + a * p + c] += prod;
                    tot_gram[a * p + c] += prod;
                }
            }
        }
        for a in 0..p {
            for c in 0..a {
                tot_gram[c * p + a] = tot_gram[a * p + c];
            }
        }
        for g in 0..g_count {
            let base = g * p * p;
            for a in 0..p {
                for c in 0..a {
                    g_gram[base + c * p + a] = g_gram[base + a * p + c];
                }
            }
        }

        let mut reps: Vec<(Vec<f64>, f64)> = Vec::with_capacity(g_count);
        let mut a_rem = vec![0.0f64; p * p];
        let mut rhs_rem = vec![0.0f64; p];
        for g in 0..g_count {
            cancel.check().map_err(JackknifeError::PostRep)?;
            let m_g = cluster_fw.as_ref().map_or(1.0, |cfw| cfw[g]);
            let frac = 1.0 / m_g;
            let n_rem_ok = if is_fweight && m_g > 1.0 {
                n_eff - (g_row_counts[g] as f64) >= (p as f64).max(2.0)
            } else {
                n_rows.saturating_sub(g_row_counts[g]) >= p.max(2)
            };
            if !n_rem_ok {
                continue;
            }
            let g_base = g * p * p;
            for k in 0..(p * p) {
                a_rem[k] = tot_gram[k] - frac * g_gram[g_base + k];
            }
            for a in 0..p {
                rhs_rem[a] = frac * g_rhs[g * p + a];
            }

            let mut needs_direct = (0..p).any(|j| {
                let tot_d = tot_gram[j * p + j];
                let rem_d = a_rem[j * p + j];
                !rem_d.is_finite() || rem_d <= 1e-2 * tot_d.max(f64::MIN_POSITIVE)
            });
            if !needs_direct && let Some(r_s) = r_s_centered {
                let w_rem = n_eff - frac * g_wsum[g];
                if !(w_rem > 0.0 && w_rem.is_finite()) {
                    needs_direct = true;
                } else {
                    let zbase = g * r_s;
                    for j in 0..r_s {
                        let tot_d = tot_gram[j * p + j];
                        let rem_d = a_rem[j * p + j];
                        let dmu = -(frac * g_sum_z[zbase + j]) / w_rem;
                        let s_rem_jj = rem_d - w_rem * dmu * dmu;
                        if !s_rem_jj.is_finite()
                            || s_rem_jj <= 1e-2 * rem_d.max(f64::MIN_POSITIVE)
                            || s_rem_jj <= 1e-2 * tot_d.max(f64::MIN_POSITIVE)
                        {
                            needs_direct = true;
                            break;
                        }
                    }
                }
            }

            let fast_rep: Option<Vec<f64>> = if needs_direct {
                None
            } else {
                let mut d_inv = vec![0.0f64; p];
                let mut diag_ok = true;
                for j in 0..p {
                    let dj = a_rem[j * p + j];
                    if !dj.is_finite() || dj <= 0.0 {
                        diag_ok = false;
                        break;
                    }
                    d_inv[j] = 1.0 / dj.sqrt();
                }
                if !diag_ok {
                    None
                } else {
                    let corr = Mat::<f64>::from_fn(p, p, |r, c| {
                        if r == c {
                            1.0
                        } else {
                            a_rem[r * p + c] * d_inv[r] * d_inv[c]
                        }
                    });
                    let svals = dense::singular_values(corr.as_ref()).ok();
                    let cond_ok = svals.as_ref().is_some_and(|sv| {
                        let max_sv = sv.first().copied().unwrap_or(0.0);
                        let min_sv = sv.last().copied().unwrap_or(0.0);
                        max_sv > 0.0 && min_sv.is_finite() && min_sv > 1e-4 * max_sv
                    });
                    if !cond_ok {
                        None
                    } else {
                        let rhs_scaled = Mat::<f64>::from_fn(p, 1, |r, _| rhs_rem[r] * d_inv[r]);
                        let u_sol = dense::solve(corr.as_ref(), rhs_scaled.as_ref());
                        let mut delta_theta = vec![0.0f64; p];
                        let mut finite_ok = true;
                        for j in 0..p {
                            let dt = d_inv[j] * u_sol[(j, 0)];
                            if !dt.is_finite() {
                                finite_ok = false;
                                break;
                            }
                            delta_theta[j] = dt;
                        }
                        if !finite_ok {
                            None
                        } else {
                            let mut b_rep = vec![0.0f64; p];
                            match vce_design {
                                VceDesign::Centered { x_bar, .. } => {
                                    let r_s = x_bar.len();
                                    let mut shift = 0.0f64;
                                    for j in 0..r_s {
                                        b_rep[j] = b_kept[j] + delta_theta[j];
                                        shift += x_bar[j] * delta_theta[j];
                                    }
                                    b_rep[r_s] = b_kept[r_s] + (delta_theta[r_s] - shift);
                                }
                                VceDesign::Uncentered { .. } => {
                                    for j in 0..p {
                                        b_rep[j] = b_kept[j] + delta_theta[j];
                                    }
                                }
                            }
                            b_rep.iter().all(|v| v.is_finite()).then_some(b_rep)
                        }
                    }
                }
            };

            let b_rep_opt = match fast_rep {
                Some(b_rep) => Some(b_rep),
                None => solve_regress_leave_subset_out(vce_design, y_vals, n_rows, |i| {
                    let wi = w_eff.map_or(1.0, |ws| ws[i]);
                    if row_cluster[i] == g {
                        if is_fweight { (wi - 1.0).max(0.0) } else { 0.0 }
                    } else {
                        wi
                    }
                }),
            };
            if let Some(b_rep) = b_rep_opt {
                if !inner_chain.is_empty() {
                    for i in 0..n_rows {
                        let wi = w_eff.map_or(1.0, |ws| ws[i]);
                        w_rep_buf[i] = if row_cluster[i] == g {
                            if is_fweight { (wi - 1.0).max(0.0) } else { 0.0 }
                        } else {
                            wi
                        };
                    }
                    if !regress_inner_chain_feasible(
                        session,
                        inner_chain,
                        vce_design,
                        y_vals,
                        &w_rep_buf,
                        weight_kind,
                        kept_rows,
                        p,
                        cancel,
                    )
                    .map_err(JackknifeError::PostRep)?
                    {
                        continue;
                    }
                }
                reps.push((b_rep, m_g));
            }
        }

        let mut summary = crate::estimation::ml_common::aggregate_jackknife(
            b_kept,
            &reps,
            g_count,
            jk.mse,
            allow_single_rep,
        )
        .map_err(JackknifeError::PostRep)?;
        crate::estimation::ml_common::apply_jackknife_weight_adjustment(
            &mut summary,
            b_kept,
            g_count,
            weight_kind,
            jk.mse,
        );
        let v_mat = Mat::<f64>::from_fn(p, p, |r, c| summary.v[r * p + c]);
        return Ok((v_mat, summary, Some(g_count)));
    }

    // Unclustered jackknife.
    let sufficient_rep_n = if is_fweight {
        n_eff - 1.0 >= (p as f64).max(2.0)
    } else {
        n_rows.saturating_sub(1) >= p.max(2)
    };
    if !sufficient_rep_n {
        return Err(JackknifeError::PostRep(SessionError::runtime(
            2000,
            "insufficient observations to compute jackknife standard errors",
        )));
    }
    if p == 0 {
        let mut reps = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let m = if is_fweight {
                w_eff.map_or(1.0, |ws| ws[i])
            } else {
                1.0
            };
            if !inner_chain.is_empty() {
                for r in 0..n_rows {
                    let wr = w_eff.map_or(1.0, |ws| ws[r]);
                    w_rep_buf[r] = if r == i {
                        if is_fweight { (wr - 1.0).max(0.0) } else { 0.0 }
                    } else {
                        wr
                    };
                }
                if !regress_inner_chain_feasible(
                    session,
                    inner_chain,
                    vce_design,
                    y_vals,
                    &w_rep_buf,
                    weight_kind,
                    kept_rows,
                    p,
                    cancel,
                )
                .map_err(JackknifeError::PostRep)?
                {
                    continue;
                }
            }
            reps.push((Vec::new(), m));
        }
        let summary = crate::estimation::ml_common::aggregate_jackknife(
            &[],
            &reps,
            n_rows,
            jk.mse,
            allow_single_rep,
        )
        .map_err(JackknifeError::PostRep)?;
        return Ok((Mat::<f64>::zeros(0, 0), summary, None));
    }

    let mut w_sum = 0.0f64;
    let mut n_reps = 0usize;
    let mut mean = vec![0.0f64; p];
    let mut d1 = vec![0.0f64; p];
    let mut m2 = vec![0.0f64; p * p];
    let mut sum_dd = vec![0.0f64; p * p];
    let mut z_buf = vec![0.0f64; p];
    let mut u_buf = vec![0.0f64; p];
    let mut delta = vec![0.0f64; p];

    for i in 0..n_rows {
        if (i & 4095) == 0 {
            cancel.check().map_err(JackknifeError::PostRep)?;
        }
        let wi_raw = w_eff.map_or(1.0, |ws| ws[i]);
        let delta_w = if is_fweight { 1.0 } else { wi_raw };
        let m_i = if is_fweight { wi_raw } else { 1.0 };
        let ei = residuals[i];

        let fast_valid = match vce_design {
            VceDesign::Centered {
                slope_cols,
                x_pivots,
                x_shifted,
                x_bar,
                s_inv,
                inv_n_eff,
            } => {
                let r_s = slope_cols.len();
                for j in 0..r_s {
                    z_buf[j] = (slope_cols[j][i] - x_pivots[j]) - x_shifted[j];
                }
                let mut quad = *inv_n_eff;
                let mut xbar_u = 0.0f64;
                for j in 0..r_s {
                    let mut acc = 0.0f64;
                    for l in 0..r_s {
                        acc += s_inv[(j, l)] * z_buf[l];
                    }
                    u_buf[j] = acc;
                    quad += z_buf[j] * acc;
                    xbar_u += x_bar[j] * acc;
                }
                let h_i = delta_w * quad;
                if h_i.is_finite() && (1.0 - h_i) > 1e-2 {
                    let coef = -delta_w * ei / (1.0 - h_i);
                    for j in 0..r_s {
                        delta[j] = coef * u_buf[j];
                    }
                    delta[r_s] = coef * (*inv_n_eff - xbar_u);
                    delta.iter().all(|v| v.is_finite())
                } else {
                    false
                }
            }
            VceDesign::Uncentered { cols, xtx_inv } => {
                for j in 0..p {
                    z_buf[j] = cols[j][i];
                }
                let mut quad = 0.0f64;
                for j in 0..p {
                    let mut acc = 0.0f64;
                    for l in 0..p {
                        acc += xtx_inv[(j, l)] * z_buf[l];
                    }
                    u_buf[j] = acc;
                    quad += z_buf[j] * acc;
                }
                let h_i = delta_w * quad;
                if h_i.is_finite() && (1.0 - h_i) > 1e-2 {
                    let coef = -delta_w * ei / (1.0 - h_i);
                    for j in 0..p {
                        delta[j] = coef * u_buf[j];
                    }
                    delta.iter().all(|v| v.is_finite())
                } else {
                    false
                }
            }
        };
        let valid = if fast_valid {
            true
        } else if let Some(b_rep) =
            solve_regress_leave_subset_out(vce_design, y_vals, n_rows, |r| {
                let wr = w_eff.map_or(1.0, |ws| ws[r]);
                if r == i {
                    if is_fweight { (wr - 1.0).max(0.0) } else { 0.0 }
                } else {
                    wr
                }
            })
        {
            for j in 0..p {
                delta[j] = b_rep[j] - b_kept[j];
            }
            delta.iter().all(|v| v.is_finite())
        } else {
            false
        };
        if !valid {
            continue;
        }
        if !inner_chain.is_empty() {
            for r in 0..n_rows {
                let wr = w_eff.map_or(1.0, |ws| ws[r]);
                w_rep_buf[r] = if r == i {
                    if is_fweight { (wr - 1.0).max(0.0) } else { 0.0 }
                } else {
                    wr
                };
            }
            if !regress_inner_chain_feasible(
                session,
                inner_chain,
                vce_design,
                y_vals,
                &w_rep_buf,
                weight_kind,
                kept_rows,
                p,
                cancel,
            )
            .map_err(JackknifeError::PostRep)?
            {
                continue;
            }
        }

        n_reps += 1;
        w_sum += m_i;
        let inv_w = m_i / w_sum;
        for a in 0..p {
            let da = delta[a] - mean[a];
            d1[a] = da;
            mean[a] += inv_w * da;
        }
        if jk.mse {
            for a in 0..p {
                let mda = m_i * delta[a];
                for c in 0..=a {
                    sum_dd[a * p + c] += mda * delta[c];
                }
            }
        } else {
            for a in 0..p {
                let m_d1a = m_i * d1[a];
                for c in 0..=a {
                    m2[a * p + c] += m_d1a * (delta[c] - mean[c]);
                }
            }
        }
    }

    if n_reps == 0 {
        return Err(JackknifeError::PostRep(SessionError::runtime(
            2000,
            "insufficient observations to compute jackknife standard errors",
        )));
    }
    let min_w_sum = if allow_single_rep { 1.0 } else { 2.0 };
    if (!allow_single_rep && n_reps < 2) || !w_sum.is_finite() || w_sum < min_w_sum {
        return Err(JackknifeError::PostRep(SessionError::runtime(
            2000,
            "insufficient observations to compute jackknife standard errors",
        )));
    }
    let b_bar: Vec<f64> = (0..p).map(|a| b_kept[a] + mean[a]).collect();
    // Black-box Stata 19.5: `e(b_jk)` stores the plain replicate mean `b_bar = b + mean(delta)`
    // under `mse`, and the pseudovalue mean `b - (W - 1) * mean(delta)` otherwise.
    let b_jk: Vec<f64> = if jk.mse {
        b_bar.clone()
    } else {
        (0..p)
            .map(|a| b_kept[a] - (w_sum - 1.0) * mean[a])
            .collect()
    };
    let scale = (w_sum - 1.0) / w_sum;
    let src = if jk.mse { &sum_dd } else { &m2 };
    let mut v_vec = vec![0.0f64; p * p];
    for a in 0..p {
        for c in 0..=a {
            let val = scale * src[a * p + c];
            v_vec[a * p + c] = val;
            v_vec[c * p + a] = val;
        }
    }
    let mut summary = crate::estimation::ml_common::JackknifeSummary {
        v: v_vec,
        b_jk,
        b_bar,
        n_reps,
        n_misreps: n_rows.saturating_sub(n_reps),
        df_r: w_sum - 1.0,
    };
    crate::estimation::ml_common::apply_jackknife_weight_adjustment(
        &mut summary,
        b_kept,
        n_rows,
        weight_kind,
        jk.mse,
    );
    let v_mat = Mat::<f64>::from_fn(p, p, |r, c| summary.v[r * p + c]);
    Ok((v_mat, summary, None))
}

pub(crate) fn split_first_var_token(raw: &str) -> Result<(String, &str), SessionError> {
    crate::estimation::factor::split_first_var_token(raw)
}

/// Maximum column width `k` that uses L1-resident direct streaming SYRK / GEMM kernels instead of
/// `faer` BLAS-3 kernels (matching `gram::SMALL_SYRK_MAX_P` so tiny regressions incur zero
/// `gemm-f64` L3 packing allocation or AVX-to-SSE transition stalls).
const VCE_SMALL_SYRK_MAX_K: usize = 24;

/// L1-resident tile row count for small-`k` direct VCE kernels (`256 * 24 * 8 B = 48 KiB`).
const VCE_SMALL_TILE_ROWS: usize = 256;

/// Maximum L2-resident tile row count for wide `faer` VCE kernels.
const VCE_WIDE_TILE_MAX_ROWS: usize = 2_048;

/// Cap total partial `k × k` accumulator memory across a parallel batch to 32 MiB.
#[cfg(not(target_arch = "wasm32"))]
const VCE_MAX_CHUNK_BATCH_BYTES: usize = 32 * 1024 * 1024;

/// Cap cluster score matrix (`G_strip × K`) to 32 MiB (`4_096_000` `f64`s).
const VCE_MAX_CLUSTER_SCORE_ELEMS: usize = 4_096_000;

/// Fixed cluster row-strip chunk size for deterministic cluster SYRK reductions.
const VCE_CLUSTER_SYRK_CHUNK: usize = 4_096;

/// Minimum `N * K^2` work threshold for activating parallel VCE chunk execution.
#[cfg(not(target_arch = "wasm32"))]
const VCE_PARALLEL_MIN_WORK: usize = 4_000_000;

/// Minimum `N * K` work threshold for activating parallel column-wise cluster score accumulation.
const VCE_CLUSTER_COL_PARALLEL_MIN_WORK: usize = 200_000;

/// Clear dirty upper YMM/ZMM vector state after `faer` / `pulp` AVX2/AVX-512 kernels return
/// to scalar SSE floating-point loops.
#[inline]
fn clear_upper_avx_state() {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx") {
            #[target_feature(enable = "avx")]
            unsafe fn zeroupper() {
                std::arch::x86_64::_mm256_zeroupper();
            }
            // SAFETY: Runtime `avx` CPU feature support was verified above; `vzeroupper` only
            // zeroes the upper bits of caller-saved YMM/ZMM registers and cannot fault.
            unsafe { zeroupper() };
        }
    }
}

#[inline]
fn vce_tile_rows_for_width(k: usize) -> usize {
    if k == 0 {
        return VCE_WIDE_TILE_MAX_ROWS;
    }
    (262_144 / k).clamp(64, VCE_WIDE_TILE_MAX_ROWS)
}

#[inline]
fn vce_row_chunk_size(n_rows: usize) -> usize {
    if n_rows >= 262_144 {
        crate::parallel::CHUNK_SIZE
    } else {
        4_096
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn vce_max_batch_chunks(k: usize) -> usize {
    let mat_bytes = k.saturating_mul(k).saturating_mul(8).max(8);
    (VCE_MAX_CHUNK_BATCH_BYTES / mat_bytes).clamp(1, 64)
}

/// Exact unbiased IEEE-754 base-2 exponent of a positive finite `f64` (including subnormals).
#[inline]
fn f64_exp2(v: f64) -> i32 {
    let abs_v = v.abs();
    let bits = abs_v.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let norm_bits = (abs_v * f64::from_bits((1023u64 + 54) << 52)).to_bits();
        (((norm_bits >> 52) & 0x7ff) as i32) - 1023 - 54
    } else {
        biased - 1023
    }
}

/// Exact power of two `2^exp` for `exp in -1022..=1023` (zero mantissa rounding error).
#[inline]
fn pow2_f64(exp: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exp));
    f64::from_bits(((exp + 1023) as u64) << 52)
}

/// Exact power-of-two scaling `val * 2^exp` for arbitrary `exp: i32` (zero mantissa rounding error
/// when finite/normal, without intermediate overflow/underflow).
#[inline]
fn scale_pow2(val: f64, mut exp: i32) -> f64 {
    if exp == 0 || val == 0.0 || !val.is_finite() {
        return val;
    }
    let mut out = val;
    while exp > 1023 {
        out *= pow2_f64(1023);
        exp -= 1023;
    }
    while exp < -1022 {
        out *= pow2_f64(-1022);
        exp += 1022;
    }
    out * pow2_f64(exp)
}

/// Compute exact power-of-2 residual scaling `(r_scale, r_exp, is_all_zero)` where
/// `r_scale = 2^r_exp`, so extreme residual/weight magnitudes (`< 1e-60` or `> 1e60`) never
/// overflow or underflow inside tile bread/SYRK kernels.
fn compute_residual_power2_scale(
    n_rows: usize,
    residuals: &[f64],
    w_eff: Option<&[f64]>,
    sqrt_weight: bool,
) -> (f64, i32, bool) {
    let mut r_max = 0.0f64;
    match (w_eff, sqrt_weight) {
        (None, _) => {
            // The largest in each of eight columns, side by side.
            let mut largest = [0.0_f64; 8];
            let mut finite = [true; 8];
            for block in residuals[..n_rows].chunks(8) {
                for ((largest, finite), e) in largest.iter_mut().zip(&mut finite).zip(block) {
                    let a = e.abs();
                    *finite &= a < f64::INFINITY;
                    *largest = if a > *largest { a } else { *largest };
                }
            }
            if finite.contains(&false) {
                return (1.0, 0, false);
            }
            r_max = largest.into_iter().fold(r_max, f64::max);
        }
        (Some(ws), false) => {
            for (&w, &e) in ws[..n_rows].iter().zip(&residuals[..n_rows]) {
                let v = w * e;
                if !v.is_finite() {
                    return (1.0, 0, false);
                }
                let a = v.abs();
                if a > r_max {
                    r_max = a;
                }
            }
        }
        (Some(ws), true) => {
            for (&w, &e) in ws[..n_rows].iter().zip(&residuals[..n_rows]) {
                if !w.is_finite() || !e.is_finite() {
                    return (1.0, 0, false);
                }
                let v = if w > 0.0 { w.sqrt() * e } else { 0.0 };
                if !v.is_finite() {
                    return (1.0, 0, false);
                }
                let a = v.abs();
                if a > r_max {
                    r_max = a;
                }
            }
        }
    }
    if r_max == 0.0 {
        return (1.0, 0, true);
    }
    let exp = f64_exp2(r_max);
    if exp.abs() > 200 {
        let shift = (-exp).clamp(-1000, 1000);
        (pow2_f64(shift), shift, false)
    } else {
        (1.0, 0, false)
    }
}

enum VceDesign<'a> {
    Centered {
        slope_cols: &'a [ColumnRef<'a>],
        x_pivots: &'a [f64],
        x_shifted: &'a [f64],
        x_bar: &'a [f64],
        s_inv: &'a Mat<f64>,
        inv_n_eff: f64,
    },
    Uncentered {
        cols: &'a [ColumnRef<'a>],
        xtx_inv: &'a Mat<f64>,
    },
}

impl VceDesign<'_> {
    #[inline]
    fn design_rank(&self) -> usize {
        match self {
            Self::Centered { slope_cols, .. } => slope_cols.len() + 1,
            Self::Uncentered { cols, .. } => cols.len(),
        }
    }

    #[inline]
    fn data_width(&self) -> usize {
        match self {
            Self::Centered { slope_cols, .. } => slope_cols.len(),
            Self::Uncentered { cols, .. } => cols.len(),
        }
    }

    /// The rows in groups with the same dummies, if there are so many dummies that this pays.
    fn row_groups(&self, bread: &ScaledBread) -> Option<RowGroups<'_>> {
        if bread.any_col_scaled {
            return None;
        }
        RowGroups::find(match *self {
            Self::Centered {
                slope_cols,
                x_pivots,
                x_shifted,
                ..
            } => Design {
                cols: slope_cols,
                shifts: Some((x_pivots, x_shifted)),
            },
            Self::Uncentered { cols, .. } => Design { cols, shifts: None },
        })
    }

    /// The column `j` of the design in the rows from `first` on, times `row_mult`: centered if it is
    /// a slope of `Centered`, and `row_mult` itself for the constant.
    fn fill_weighted_column(
        &self,
        j: usize,
        first: usize,
        row_mult: &[f64],
        col_scale: Option<&[f64]>,
        buffer: &mut Vec<f64>,
        dst: &mut [f64],
    ) {
        let end = first + dst.len();
        let column = match self {
            Self::Centered { slope_cols, .. } => slope_cols.get(j),
            Self::Uncentered { cols, .. } => cols.get(j),
        };
        let Some(column) = column else {
            dst.copy_from_slice(row_mult);
            return;
        };
        let cells = dst
            .iter_mut()
            .zip(row_mult)
            .zip(column.part(first, end, buffer));
        match (self, col_scale.map(|scales| scales[j])) {
            (
                Self::Centered {
                    x_pivots,
                    x_shifted,
                    ..
                },
                scale,
            ) => {
                let (pj, sj) = (x_pivots[j], x_shifted[j]);
                if let Some(cs) = scale {
                    cells.for_each(|((dst, m), x)| *dst = m * (((x - pj) - sj) * cs));
                } else {
                    cells.for_each(|((dst, m), x)| *dst = m * ((x - pj) - sj));
                }
            }
            (Self::Uncentered { .. }, Some(cs)) => {
                cells.for_each(|((dst, m), x)| *dst = m * (x * cs));
            }
            (Self::Uncentered { .. }, None) => cells.for_each(|((dst, m), x)| *dst = m * x),
        }
    }

    /// Fill weighted design tile (`r_s` centered slope columns for `Centered`, or `k` columns for
    /// `Uncentered`) into column-major flat buffer `tile_buf` with column stride `stride`.
    #[allow(clippy::too_many_arguments)]
    fn fill_weighted_design_tile_flat(
        &self,
        t_lo: usize,
        tlen: usize,
        row_mult: &[f64],
        col_scale: &[f64],
        any_col_scaled: bool,
        tile_buf: &mut [f64],
        stride: usize,
    ) {
        let (scales, mut buffer) = (any_col_scaled.then_some(col_scale), Vec::new());
        for j in 0..self.data_width() {
            let dst = &mut tile_buf[j * stride..j * stride + tlen];
            self.fill_weighted_column(j, t_lo, &row_mult[..tlen], scales, &mut buffer, dst);
        }
    }

    /// Fill weighted design tile (`r_s` centered slope columns for `Centered`, or `k` columns for
    /// `Uncentered`) into `tile[0..tlen, 0..data_width()]`.
    fn fill_weighted_design_tile_mat(
        &self,
        t_lo: usize,
        tlen: usize,
        row_mult: &[f64],
        col_scale: &[f64],
        any_col_scaled: bool,
        tile: &mut Mat<f64>,
    ) {
        let (scales, mut buffer) = (any_col_scaled.then_some(col_scale), Vec::new());
        for j in 0..self.data_width() {
            let dst = &mut tile.col_as_slice_mut(j)[..tlen];
            self.fill_weighted_column(j, t_lo, &row_mult[..tlen], scales, &mut buffer, dst);
        }
    }
}

enum ScaledBreadKind {
    Centered {
        /// Symmetric scaled slope bread `D_inv * S^{-1} * D_inv` (`r_s × r_s`, O(1)).
        s_inv_scaled: Mat<f64>,
        /// Scaled `x_bar` vector for intercept recovery: `2^{c_a - c_cons} * x_bar[a]`.
        x_bar_scaled: Vec<f64>,
        /// Scaled `inv_n_eff` for intercept recovery: `2^{-c_cons} * inv_n_eff`.
        inv_n_eff_scaled: f64,
    },
    Uncentered {
        /// Symmetric scaled bread `D_inv * (X'X)^{-1} * D_inv` (`k × k`, O(1)).
        xtx_inv_scaled: Mat<f64>,
    },
}

/// Pre-scaled bread operator applied *before* SYRK (`U = Z * B'`) so covariance error stays
/// `O(eps * kappa)` and `V = q * U' * U` is positive semi-definite by construction while exact
/// power-of-2 column scaling keeps extreme-scale designs (`1e±153`) finite.
struct ScaledBread {
    kind: ScaledBreadKind,
    col_scale: Vec<f64>,
    col_exps: Vec<i32>,
    any_col_scaled: bool,
}

impl ScaledBread {
    fn new(design: &VceDesign<'_>, xtx_inv: &Mat<f64>) -> Self {
        let k = design.design_rank();
        let mut col_scale = vec![1.0f64; k];
        let mut col_exps = vec![0i32; k];
        let mut any_col_scaled = false;

        match design {
            VceDesign::Centered {
                slope_cols,
                x_bar,
                s_inv,
                inv_n_eff,
                ..
            } => {
                let r_s = slope_cols.len();
                for j in 0..r_s {
                    let diag = s_inv[(j, j)];
                    if diag > 0.0 && diag.is_finite() {
                        let half_exp = f64_exp2(diag) / 2;
                        if half_exp.abs() > 200 {
                            let shift = half_exp.clamp(-511, 511);
                            col_exps[j] = shift;
                            col_scale[j] = pow2_f64(shift);
                            any_col_scaled = true;
                        }
                    }
                }
                let cons_diag = xtx_inv[(r_s, r_s)];
                if cons_diag > 0.0 && cons_diag.is_finite() {
                    let half_exp = f64_exp2(cons_diag) / 2;
                    if half_exp.abs() > 200 {
                        col_exps[r_s] = half_exp.clamp(-511, 511);
                    }
                }
                let s_inv_scaled = Mat::<f64>::from_fn(r_s, r_s, |a, b| {
                    scale_pow2(s_inv[(a, b)], -col_exps[a] - col_exps[b])
                });
                let cons_exp = col_exps[r_s];
                let x_bar_scaled = (0..r_s)
                    .map(|a| scale_pow2(x_bar[a], col_exps[a] - cons_exp))
                    .collect();
                let inv_n_eff_scaled = scale_pow2(*inv_n_eff, -cons_exp);
                Self {
                    kind: ScaledBreadKind::Centered {
                        s_inv_scaled,
                        x_bar_scaled,
                        inv_n_eff_scaled,
                    },
                    col_scale,
                    col_exps,
                    any_col_scaled,
                }
            }
            VceDesign::Uncentered { cols, xtx_inv } => {
                let n_cols = cols.len();
                for j in 0..n_cols {
                    let diag = xtx_inv[(j, j)];
                    if diag > 0.0 && diag.is_finite() {
                        let half_exp = f64_exp2(diag) / 2;
                        if half_exp.abs() > 200 {
                            let shift = half_exp.clamp(-511, 511);
                            col_exps[j] = shift;
                            col_scale[j] = pow2_f64(shift);
                            any_col_scaled = true;
                        }
                    }
                }
                let xtx_inv_scaled = Mat::<f64>::from_fn(n_cols, n_cols, |a, b| {
                    scale_pow2(xtx_inv[(a, b)], -col_exps[a] - col_exps[b])
                });
                Self {
                    kind: ScaledBreadKind::Uncentered { xtx_inv_scaled },
                    col_scale,
                    col_exps,
                    any_col_scaled,
                }
            }
        }
    }

    #[inline]
    fn design_rank(&self) -> usize {
        self.col_exps.len()
    }
}

/// Apply `bread` to a small column-major flat tile (`k <= VCE_SMALL_SYRK_MAX_K`), writing influence
/// vectors `U = Z * B'` into `u_buf` with column stride `u_stride`.
#[allow(clippy::too_many_arguments)]
fn apply_bread_flat_to_u(
    bread: &ScaledBread,
    z_cols: &[f64],
    z_stride: usize,
    z_row_offset: usize,
    z_cons_override: Option<&[f64]>,
    tlen: usize,
    u_buf: &mut [f64],
    u_stride: usize,
) {
    match &bread.kind {
        ScaledBreadKind::Centered {
            s_inv_scaled,
            x_bar_scaled,
            inv_n_eff_scaled,
        } => {
            let r_s = x_bar_scaled.len();
            let (u_slopes, u_cons_tail) = u_buf.split_at_mut(r_s * u_stride);
            for a in 0..r_s {
                let u_dst = &mut u_slopes[a * u_stride..a * u_stride + tlen];
                u_dst.fill(0.0);
                for b in 0..r_s {
                    let coeff = s_inv_scaled[(a, b)];
                    let z_src =
                        &z_cols[b * z_stride + z_row_offset..b * z_stride + z_row_offset + tlen];
                    for t in 0..tlen {
                        u_dst[t] += z_src[t] * coeff;
                    }
                }
            }
            let cons_src = z_cons_override.unwrap_or_else(|| {
                &z_cols[r_s * z_stride + z_row_offset..r_s * z_stride + z_row_offset + tlen]
            });
            let u_cons = &mut u_cons_tail[..tlen];
            for t in 0..tlen {
                u_cons[t] = *inv_n_eff_scaled * cons_src[t];
            }
            for (a, &xb) in x_bar_scaled.iter().enumerate() {
                let u_col = &u_slopes[a * u_stride..a * u_stride + tlen];
                for t in 0..tlen {
                    u_cons[t] -= xb * u_col[t];
                }
            }
        }
        ScaledBreadKind::Uncentered { xtx_inv_scaled } => {
            let k = xtx_inv_scaled.nrows();
            for a in 0..k {
                let u_dst = &mut u_buf[a * u_stride..a * u_stride + tlen];
                u_dst.fill(0.0);
                for b in 0..k {
                    let coeff = xtx_inv_scaled[(a, b)];
                    let z_src =
                        &z_cols[b * z_stride + z_row_offset..b * z_stride + z_row_offset + tlen];
                    for t in 0..tlen {
                        u_dst[t] += z_src[t] * coeff;
                    }
                }
            }
        }
    }
}

/// Apply `bread` to a wide `faer::MatRef` tile (`k > VCE_SMALL_SYRK_MAX_K`), writing influence
/// vectors `U = Z * B'` into `u_tile[0..tlen, 0..k]`.
fn apply_bread_mat_to_u(
    bread: &ScaledBread,
    z_sub: faer::MatRef<'_, f64>,
    z_cons_override: Option<&[f64]>,
    u_tile: &mut Mat<f64>,
    xbar_dot_u: &mut [f64],
) {
    let tlen = z_sub.nrows();
    match &bread.kind {
        ScaledBreadKind::Centered {
            s_inv_scaled,
            x_bar_scaled,
            inv_n_eff_scaled,
        } => {
            let r_s = x_bar_scaled.len();
            dense::set_product(
                u_tile.as_mut().submatrix_mut(0, 0, tlen, r_s),
                z_sub.subcols(0, r_s),
                s_inv_scaled.as_ref().transpose(),
            );
            xbar_dot_u[..tlen].fill(0.0);
            for (a, &xb) in x_bar_scaled.iter().enumerate() {
                let u_col = &u_tile.col_as_slice(a)[..tlen];
                for t in 0..tlen {
                    xbar_dot_u[t] += xb * u_col[t];
                }
            }
            let u_cons = &mut u_tile.col_as_slice_mut(r_s)[..tlen];
            if let Some(cons_src) = z_cons_override {
                for t in 0..tlen {
                    u_cons[t] = *inv_n_eff_scaled * cons_src[t] - xbar_dot_u[t];
                }
            } else {
                let cons_col = z_sub.col(r_s);
                for t in 0..tlen {
                    u_cons[t] = *inv_n_eff_scaled * cons_col[t] - xbar_dot_u[t];
                }
            }
        }
        ScaledBreadKind::Uncentered { xtx_inv_scaled } => {
            dense::set_product(
                u_tile.as_mut().subrows_mut(0, tlen),
                z_sub,
                xtx_inv_scaled.as_ref().transpose(),
            );
        }
    }
}

/// L1-resident direct column-major upper-triangular SYRK (`s += cols[row_offset..row_offset+tlen]' * cols[...]`).
#[inline]
fn accumulate_syrk_upper_direct(
    cols_buf: &[f64],
    stride: usize,
    row_offset: usize,
    tlen: usize,
    k: usize,
    s: &mut [f64],
) {
    for a in 0..k {
        let ca = &cols_buf[a * stride + row_offset..a * stride + row_offset + tlen];
        let row = a * k;
        let mut b = a;
        while b + 4 <= k {
            let cb0 = &cols_buf[b * stride + row_offset..b * stride + row_offset + tlen];
            let cb1 =
                &cols_buf[(b + 1) * stride + row_offset..(b + 1) * stride + row_offset + tlen];
            let cb2 =
                &cols_buf[(b + 2) * stride + row_offset..(b + 2) * stride + row_offset + tlen];
            let cb3 =
                &cols_buf[(b + 3) * stride + row_offset..(b + 3) * stride + row_offset + tlen];
            let mut acc0 = 0.0f64;
            let mut acc1 = 0.0f64;
            let mut acc2 = 0.0f64;
            let mut acc3 = 0.0f64;
            for i in 0..tlen {
                let va = ca[i];
                acc0 += va * cb0[i];
                acc1 += va * cb1[i];
                acc2 += va * cb2[i];
                acc3 += va * cb3[i];
            }
            s[row + b] += acc0;
            s[row + b + 1] += acc1;
            s[row + b + 2] += acc2;
            s[row + b + 3] += acc3;
            b += 4;
        }
        while b < k {
            let cb = &cols_buf[b * stride + row_offset..b * stride + row_offset + tlen];
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut s3 = 0.0f64;
            let mut i = 0usize;
            while i + 4 <= tlen {
                s0 += ca[i] * cb[i];
                s1 += ca[i + 1] * cb[i + 1];
                s2 += ca[i + 2] * cb[i + 2];
                s3 += ca[i + 3] * cb[i + 3];
                i += 4;
            }
            while i < tlen {
                s0 += ca[i] * cb[i];
                i += 1;
            }
            s[row + b] += (s0 + s1) + (s2 + s3);
            b += 1;
        }
    }
}

#[inline]
fn add_upper_triangle(dst: &mut [f64], src: &[f64], k: usize) {
    for a in 0..k {
        let row = a * k;
        for b in a..k {
            dst[row + b] += src[row + b];
        }
    }
}

#[inline]
fn add_mat_upper_to_flat(src: &Mat<f64>, dst: &mut [f64], k: usize) {
    for a in 0..k {
        let row = a * k;
        for b in a..k {
            dst[row + b] += src[(a, b)];
        }
    }
}

/// Deterministic fixed-chunk upper-triangular reduction across `0..n_chunks` with bounded 32 MiB
/// batching, `try_run_in_pool` parallelism, `RLIMIT_NPROC` serial fallback, and bit-identical
/// ascending chunk summation across `threads = 1, 2, 4, 8, ...`.
fn accumulate_upper_chunks_into<F>(
    n_chunks: usize,
    k: usize,
    use_parallel: bool,
    threads: usize,
    cancel: &crate::session::CancelToken,
    total_upper: &mut [f64],
    compute_chunk: F,
) -> Result<(), SessionError>
where
    F: Fn(usize, &mut [f64]) + Sync,
{
    if n_chunks == 0 {
        return Ok(());
    }
    if n_chunks == 1 {
        if cancel.is_cancelled() {
            return Err(SessionError::interrupted());
        }
        compute_chunk(0, total_upper);
        return Ok(());
    }

    #[cfg(not(target_arch = "wasm32"))]
    if use_parallel && threads > 1 {
        use rayon::prelude::*;
        let batch_limit = vce_max_batch_chunks(k);
        let mut batch_start = 0usize;
        while batch_start < n_chunks {
            if cancel.is_cancelled() {
                return Err(SessionError::interrupted());
            }
            let batch_end = (batch_start + batch_limit).min(n_chunks);
            let par_res = crate::parallel::try_run_in_pool(threads, || {
                (batch_start..batch_end)
                    .into_par_iter()
                    .map(|chunk_idx| {
                        if cancel.is_cancelled() {
                            return Err(SessionError::interrupted());
                        }
                        let mut local = vec![0.0f64; k * k];
                        compute_chunk(chunk_idx, &mut local);
                        Ok(local)
                    })
                    .collect::<Result<Vec<Vec<f64>>, SessionError>>()
            });
            match par_res {
                Some(batch_mats) => {
                    for local in batch_mats? {
                        add_upper_triangle(total_upper, &local, k);
                    }
                }
                None => {
                    let mut local = vec![0.0f64; k * k];
                    for chunk_idx in batch_start..batch_end {
                        if cancel.is_cancelled() {
                            return Err(SessionError::interrupted());
                        }
                        local.fill(0.0);
                        compute_chunk(chunk_idx, &mut local);
                        add_upper_triangle(total_upper, &local, k);
                    }
                }
            }
            batch_start = batch_end;
        }
        return Ok(());
    }

    #[cfg(target_arch = "wasm32")]
    let _ = (use_parallel, threads);

    let mut local = vec![0.0f64; k * k];
    for chunk_idx in 0..n_chunks {
        if cancel.is_cancelled() {
            return Err(SessionError::interrupted());
        }
        local.fill(0.0);
        compute_chunk(chunk_idx, &mut local);
        add_upper_triangle(total_upper, &local, k);
    }
    Ok(())
}

fn upper_flat_to_sym_mat(upper: &[f64], k: usize) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(k, k);
    for a in 0..k {
        let row = a * k;
        let d = upper[row + a];
        out[(a, a)] = if d < 0.0 { 0.0 } else { d };
        for b in (a + 1)..k {
            let v = upper[row + b];
            out[(a, b)] = v;
            out[(b, a)] = v;
        }
    }
    out
}

/// Mirror upper-triangular scaled `U' U` accumulator into a symmetric covariance matrix
/// `V[(a, b)] = q * 2^{col_exps[a] + col_exps[b] - 2 * r_exp} * v_upper[(a, b)]`.
fn finalize_scaled_vce_upper(v_upper: &[f64], q: f64, col_exps: &[i32], r_exp: i32) -> Mat<f64> {
    let k = col_exps.len();
    let neg_2r = -2 * r_exp;
    let mut out = Mat::<f64>::zeros(k, k);
    for a in 0..k {
        let row = a * k;
        let ea = col_exps[a];
        let d = scale_pow2(q * v_upper[row + a], ea + ea + neg_2r);
        out[(a, a)] = if d < 0.0 { 0.0 } else { d };
        for b in (a + 1)..k {
            let v = scale_pow2(q * v_upper[row + b], ea + col_exps[b] + neg_2r);
            out[(a, b)] = v;
            out[(b, a)] = v;
        }
    }
    out
}

#[inline]
fn fill_row_mult_tile<'a>(
    residuals: &'a [f64],
    w_eff: Option<&[f64]>,
    sqrt_weight: bool,
    r_scale: f64,
    cursor: usize,
    tlen: usize,
    scratch: &'a mut [f64],
) -> &'a [f64] {
    let t_hi = cursor + tlen;
    match (w_eff, sqrt_weight) {
        (None, _) if r_scale == 1.0 => &residuals[cursor..t_hi],
        (None, _) => {
            let r_sub = &residuals[cursor..t_hi];
            for t in 0..tlen {
                scratch[t] = r_sub[t] * r_scale;
            }
            &scratch[..tlen]
        }
        (Some(ws), false) => {
            let r_sub = &residuals[cursor..t_hi];
            let w_sub = &ws[cursor..t_hi];
            if r_scale == 1.0 {
                for t in 0..tlen {
                    scratch[t] = w_sub[t] * r_sub[t];
                }
            } else {
                for t in 0..tlen {
                    scratch[t] = (w_sub[t] * r_sub[t]) * r_scale;
                }
            }
            &scratch[..tlen]
        }
        (Some(ws), true) => {
            let r_sub = &residuals[cursor..t_hi];
            let w_sub = &ws[cursor..t_hi];
            if r_scale == 1.0 {
                for t in 0..tlen {
                    let wi = w_sub[t];
                    scratch[t] = if wi > 0.0 { wi.sqrt() * r_sub[t] } else { 0.0 };
                }
            } else {
                for t in 0..tlen {
                    let wi = w_sub[t];
                    scratch[t] = if wi > 0.0 {
                        (wi.sqrt() * r_sub[t]) * r_scale
                    } else {
                        0.0
                    };
                }
            }
            &scratch[..tlen]
        }
    }
}

/// Accumulate upper-triangular influence outer product `Ṽ = sum_i u_i u_i'` (with `u_i = B * z_i`
/// formed per tile before SYRK) over `[lo, hi)` into `out_upper`.
#[allow(clippy::too_many_arguments)]
fn accumulate_robust_vce_chunk(
    design: &VceDesign<'_>,
    bread: &ScaledBread,
    residuals: &[f64],
    w_eff: Option<&[f64]>,
    sqrt_weight: bool,
    r_scale: f64,
    lo: usize,
    hi: usize,
    out_upper: &mut [f64],
) {
    let k = bread.design_rank();
    let z_width = design.data_width();
    let len = hi - lo;
    if len == 0 || k == 0 {
        return;
    }

    if k <= VCE_SMALL_SYRK_MAX_K {
        let tile_cap = VCE_SMALL_TILE_ROWS.min(len);
        let mut z_buf = vec![0.0f64; z_width * tile_cap];
        let mut u_buf = vec![0.0f64; k * tile_cap];
        let mut mult_scratch = vec![0.0f64; tile_cap];
        let mut cursor = lo;
        while cursor < hi {
            let tlen = (hi - cursor).min(tile_cap);
            let row_mult = fill_row_mult_tile(
                residuals,
                w_eff,
                sqrt_weight,
                r_scale,
                cursor,
                tlen,
                &mut mult_scratch,
            );
            design.fill_weighted_design_tile_flat(
                cursor,
                tlen,
                row_mult,
                &bread.col_scale,
                bread.any_col_scaled,
                &mut z_buf,
                tile_cap,
            );
            apply_bread_flat_to_u(
                bread,
                &z_buf,
                tile_cap,
                0,
                Some(row_mult),
                tlen,
                &mut u_buf,
                tile_cap,
            );
            accumulate_syrk_upper_direct(&u_buf, tile_cap, 0, tlen, k, out_upper);
            cursor += tlen;
        }
        return;
    }

    let tile_cap = vce_tile_rows_for_width(2 * k).min(len);
    let mut z_tile = Mat::<f64>::zeros(tile_cap, z_width);
    let mut u_tile = Mat::<f64>::zeros(tile_cap, k);
    let mut v_mat = Mat::<f64>::zeros(k, k);
    let mut mult_scratch = vec![0.0f64; tile_cap];
    let mut xbar_dot_u = vec![0.0f64; tile_cap];
    let mut cursor = lo;
    while cursor < hi {
        let tlen = (hi - cursor).min(tile_cap);
        let row_mult = fill_row_mult_tile(
            residuals,
            w_eff,
            sqrt_weight,
            r_scale,
            cursor,
            tlen,
            &mut mult_scratch,
        );
        design.fill_weighted_design_tile_mat(
            cursor,
            tlen,
            row_mult,
            &bread.col_scale,
            bread.any_col_scaled,
            &mut z_tile,
        );
        apply_bread_mat_to_u(
            bread,
            z_tile.as_ref().subrows(0, tlen),
            Some(row_mult),
            &mut u_tile,
            &mut xbar_dot_u,
        );
        let u_sub = u_tile.as_ref().subrows(0, tlen);
        dense::add_cross_products(v_mat.as_mut(), u_sub);
        cursor += tlen;
    }
    clear_upper_avx_state();
    add_mat_upper_to_flat(&v_mat, out_upper, k);
}

/// A symmetric matrix `B` for products `B z` that are accurate even if their terms cancel, as they
/// do for a design that is not well conditioned. The sum over all rows of the data averages such
/// errors, but a sum over a few reduced rows does not.
///
/// `B` and `z` are split into a coarse part and a rest. The coarse parts have so few digits that
/// the sums of their products are exact, and the products with a rest are small.
struct SplitBread {
    /// Powers of two. `B[(r, c)] * scale[r] * scale[c]` is split; it is at most 4.
    scale: Vec<f64>,
    /// `(x + big) - big` is the coarse part of `x`.
    big: f64,
    coarse: Mat<f64>,
    rest: Mat<f64>,
}

impl SplitBread {
    /// The diagonal of `b` must be in the range that [`ScaledBread`] does not scale.
    fn new(b: &Mat<f64>) -> Self {
        let k = b.nrows();
        let scale: Vec<f64> = (0..k)
            .map(|j| match b[(j, j)] {
                d if d > 0.0 && d.is_finite() => pow2_f64(-(f64_exp2(d) / 2)),
                _ => 1.0,
            })
            .collect();
        // Sums of `k` products of multiples of `2^-digits` that are at most 4 and 1, with one bit
        // to spare.
        let digits = (50 - k.next_power_of_two().ilog2() as i32) / 2;
        let big = 1.5 * pow2_f64(52 - digits);
        let scaled = |r: usize, c: usize| b[(r, c)] * scale[r] * scale[c];
        let coarse = Mat::from_fn(k, k, |r, c| (scaled(r, c) + big) - big);
        let rest = Mat::from_fn(k, k, |r, c| scaled(r, c) - coarse[(r, c)]);
        Self {
            scale,
            big,
            coarse,
            rest,
        }
    }

    /// `out = B z`.
    fn product(&self, z: MatRef<'_, f64>, mut out: MatMut<'_, f64>) {
        let (k, n) = (z.nrows(), z.ncols());
        let mut sizes = vec![1.0; n];
        let mut z = Mat::from_fn(k, n, |r, c| z[(r, c)] / self.scale[r]);
        let mut coarse_z = Mat::<f64>::zeros(k, n);
        let mut rest_z = Mat::<f64>::zeros(k, n);
        for (c, size) in sizes.iter_mut().enumerate() {
            let z = z.col_as_slice_mut(c);
            let largest = z.iter().fold(0.0f64, |a, z| a.max(z.abs()));
            if largest > 0.0 && largest.is_finite() {
                *size = pow2_f64((f64_exp2(largest) + 1).clamp(-1000, 1000));
            }
            let parts = coarse_z.col_as_slice_mut(c).iter_mut();
            let parts = parts.zip(rest_z.col_as_slice_mut(c));
            for (z, (coarse, rest)) in z.iter_mut().zip(parts) {
                *z /= *size;
                *coarse = (*z + self.big) - self.big;
                *rest = *z - *coarse;
            }
        }
        let mut small = Mat::<f64>::zeros(k, n);
        let add = |out: MatMut<'_, f64>, a: &Mat<f64>, b: &Mat<f64>| {
            faer_matmul(out, Accum::Add, a, b, 1.0, Par::Seq);
        };
        out.fill(0.0);
        add(out.as_mut(), &self.coarse, &coarse_z);
        add(small.as_mut(), &self.coarse, &rest_z);
        add(small.as_mut(), &self.rest, &z);
        clear_upper_avx_state();
        for (c, size) in sizes.iter().enumerate() {
            for r in 0..k {
                out[(r, c)] = (out[(r, c)] + small[(r, c)]) * size / self.scale[r];
            }
        }
    }
}

/// The upper triangle of the sum of `(B z)(B z)'` over the `rows` of [`RowGroups::reduced_rows`],
/// for a `bread` that does not scale the columns. It is computed in blocks that do not depend on
/// the threads.
fn reduced_rows_vce_upper(
    mut rows: Vec<f64>,
    groups: &RowGroups<'_>,
    bread: &ScaledBread,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Vec<f64>, SessionError> {
    const BLOCK: usize = 64;
    let k = bread.design_rank();
    let (b, n_eff) = match &bread.kind {
        ScaledBreadKind::Centered {
            s_inv_scaled,
            inv_n_eff_scaled,
            ..
        } => {
            let cons_exp = bread.col_exps[s_inv_scaled.nrows()];
            (s_inv_scaled, scale_pow2(1.0 / inv_n_eff_scaled, -cons_exp))
        }
        // Nothing is taken off the values.
        ScaledBreadKind::Uncentered { xtx_inv_scaled } => (xtx_inv_scaled, 1.0),
    };
    let few_places = FewPlaces::find(groups, (b, n_eff), &rows);
    let split = few_places.is_none().then(|| SplitBread::new(b));
    let tiles = rows.chunks_mut(k * BLOCK).collect();
    crate::parallel::for_each_task(threads, tiles, |u: &mut [f64]| {
        if cancel.is_cancelled() {
            return;
        }
        let z = u.to_vec();
        let n = z.len() / k;
        let slopes = b.nrows();
        if let Some(split) = &split {
            split.product(
                MatRef::from_column_major_slice(&z, k, n).subrows(0, slopes),
                MatMut::from_column_major_slice_mut(u, k, n).subrows_mut(0, slopes),
            );
        }
        if let Some(few_places) = &few_places {
            for (u, z) in u.chunks_exact_mut(k).zip(z.chunks_exact(k)) {
                few_places.product(z, &mut u[..slopes]);
            }
        }
        if let ScaledBreadKind::Centered {
            x_bar_scaled,
            inv_n_eff_scaled,
            ..
        } = &bread.kind
        {
            for (u, z) in u.chunks_exact_mut(k).zip(z.chunks_exact(k)) {
                let slopes = u.iter().zip(x_bar_scaled);
                let taken: f64 = slopes.map(|(u, x_bar)| u * x_bar).sum();
                u[k - 1] = *inv_n_eff_scaled * z[k - 1] - taken;
            }
        }
    });

    let u = MatRef::from_column_major_slice(&rows, k, rows.len() / k);
    let mut upper = vec![0.0f64; k * k];
    // Row `a` of the upper triangle is column `a` of the lower one.
    let blocks = upper.chunks_mut(k * BLOCK).enumerate().collect();
    crate::parallel::for_each_task(threads, blocks, |(block, out): (usize, &mut [f64])| {
        if cancel.is_cancelled() {
            return;
        }
        let (from, n) = (block * BLOCK, out.len() / k);
        faer_matmul(
            MatMut::from_column_major_slice_mut(out, k, n).subrows_mut(from, k - from),
            Accum::Replace,
            u.subrows(from, k - from),
            u.subrows(from, n).transpose(),
            1.0,
            Par::Seq,
        );
        clear_upper_avx_state();
    });
    if cancel.is_cancelled() {
        return Err(SessionError::interrupted());
    }
    Ok(upper)
}

/// Deterministic chunked parallel/serial accumulator for `Ṽ = sum_i (B z_i)(B z_i)'`.
#[allow(clippy::too_many_arguments)]
fn compute_robust_vce_upper(
    design: &VceDesign<'_>,
    bread: &ScaledBread,
    residuals: &[f64],
    w_eff: Option<&[f64]>,
    sqrt_weight: bool,
    r_scale: f64,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Vec<f64>, SessionError> {
    let n_rows = residuals.len();
    let k = bread.design_rank();
    let chunk_size = vce_row_chunk_size(n_rows);
    let n_chunks = n_rows.div_ceil(chunk_size);
    if let Some(groups) = design.row_groups(bread) {
        let mut scratch = vec![0.0f64; n_rows];
        let row_mult = fill_row_mult_tile(
            residuals,
            w_eff,
            sqrt_weight,
            r_scale,
            0,
            n_rows,
            &mut scratch,
        );
        if let Some(rows) = groups.reduced_rows(row_mult, threads, cancel)? {
            return reduced_rows_vce_upper(rows, &groups, bread, threads, cancel);
        }
    }
    let mut total = vec![0.0f64; k * k];

    #[cfg(not(target_arch = "wasm32"))]
    let use_parallel = n_rows >= crate::parallel::PARALLEL_OLS_ROW_THRESHOLD
        || n_rows.saturating_mul(k).saturating_mul(k) >= VCE_PARALLEL_MIN_WORK;
    #[cfg(target_arch = "wasm32")]
    let use_parallel = false;

    accumulate_upper_chunks_into(
        n_chunks,
        k,
        use_parallel,
        threads,
        cancel,
        &mut total,
        |chunk_idx, local| {
            let lo = chunk_idx * chunk_size;
            let hi = (lo + chunk_size).min(n_rows);
            accumulate_robust_vce_chunk(
                design,
                bread,
                residuals,
                w_eff,
                sqrt_weight,
                r_scale,
                lo,
                hi,
                local,
            );
        },
    )?;
    Ok(total)
}

/// HC1 (`vce(robust)`) blocked sandwich covariance estimator: forms `U = Z * B'` per tile before
/// SYRK so `V = q * U' * U` preserves `O(eps * kappa)` conditioning and positive semi-definiteness.
#[allow(clippy::too_many_arguments)]
fn compute_robust_vce(
    design: &VceDesign<'_>,
    xtx_inv: &Mat<f64>,
    residuals: &[f64],
    w_eff: Option<&[f64]>,
    is_fweight: bool,
    q: f64,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Mat<f64>, SessionError> {
    let n_rows = residuals.len();
    let k = design.design_rank();
    let (r_scale, r_exp, is_all_zero) =
        compute_residual_power2_scale(n_rows, residuals, w_eff, is_fweight);
    if is_all_zero {
        return Ok(Mat::<f64>::zeros(k, k));
    }

    // Fast path for intercept-only (`r_s == 0`, `design_rank == 1`).
    if let VceDesign::Centered {
        slope_cols,
        inv_n_eff,
        ..
    } = design
        && slope_cols.is_empty()
    {
        let mut m00 = 0.0f64;
        match (w_eff, is_fweight) {
            (None, _) => {
                for &e in residuals {
                    let re = e * r_scale;
                    m00 += re * re;
                }
            }
            (Some(ws), false) => {
                for (&w, &e) in ws.iter().zip(residuals.iter()) {
                    let re = (w * e) * r_scale;
                    m00 += re * re;
                }
            }
            (Some(ws), true) => {
                for (&w, &e) in ws.iter().zip(residuals.iter()) {
                    if w > 0.0 {
                        let re = (w.sqrt() * e) * r_scale;
                        m00 += re * re;
                    }
                }
            }
        }
        let inv_r_scale = pow2_f64(-r_exp);
        let s = *inv_n_eff * inv_r_scale;
        let mut v = Mat::<f64>::zeros(1, 1);
        let val = q * ((s * m00) * s);
        v[(0, 0)] = if val < 0.0 { 0.0 } else { val };
        return Ok(v);
    }

    let bread = ScaledBread::new(design, xtx_inv);
    let v_upper = compute_robust_vce_upper(
        design, &bread, residuals, w_eff, is_fweight, r_scale, threads, cancel,
    )?;
    Ok(finalize_scaled_vce_upper(
        &v_upper,
        q,
        &bread.col_exps,
        r_exp,
    ))
}

/// So many columns of cluster scores are added up side by side.
const SCORE_COLUMNS: usize = 4;

/// The scores of the clusters in the columns of the design from `first` on, one for each of `dst`.
/// A sum of a cluster takes its rows in their order; the sums of several columns do not have to
/// wait for each other.
fn sum_cluster_scores<const WIDTH: usize>(
    design: &VceDesign<'_>,
    first: usize,
    we_slice: &[f64],
    row_cids: &[u32],
    col_scale: Option<&[f64]>,
    dst: &mut [&mut [f64]],
) {
    const ROWS: usize = 256;
    let Ok(dst) = <&mut [&mut [f64]; WIDTH]>::try_from(dst) else {
        unreachable!("one target for each column");
    };
    let mut buffer = Vec::new();
    let mut terms = [[0.0_f64; ROWS]; WIDTH];
    let blocks = we_slice.chunks(ROWS).zip(row_cids.chunks(ROWS));
    for (block, (we, cids)) in blocks.enumerate() {
        for (j, terms) in terms.iter_mut().enumerate() {
            let terms = &mut terms[..we.len()];
            let row = block * ROWS;
            design.fill_weighted_column(first + j, row, we, col_scale, &mut buffer, terms);
        }
        let mut row = 0;
        for same in cids.chunk_by(|a, b| a == b) {
            let cid = same[0] as usize;
            let mut sums: [f64; WIDTH] = std::array::from_fn(|j| dst[j][cid]);
            for row in row..row + same.len() {
                for (sum, terms) in sums.iter_mut().zip(&terms) {
                    *sum += terms[row];
                }
            }
            for (dst, sum) in dst.iter_mut().zip(sums) {
                dst[cid] = sum;
            }
            row += same.len();
        }
    }
}

/// Fill `columns` with the scores of a strip of clusters, one for each column of the design: over
/// all rows (`rows_subset = None`, the strip has all clusters then) or over the strip's rows.
#[allow(clippy::too_many_arguments)]
fn accumulate_cluster_scores(
    design: &VceDesign<'_>,
    bread: &ScaledBread,
    we_slice: &[f64],
    row_cids: &[u32],
    rows_subset: Option<&[u32]>,
    g_lo: usize,
    threads: usize,
    cancel: &crate::session::CancelToken,
    columns: &mut [&mut [f64]],
) -> Result<(), SessionError> {
    let k = columns.len();
    let col_scale = bread.any_col_scaled.then_some(&bread.col_scale[..]);
    let row_work = rows_subset.map_or(we_slice.len(), <[u32]>::len);
    let parallel = cfg!(not(target_arch = "wasm32"))
        && k > 1
        && row_work.saturating_mul(k) >= VCE_CLUSTER_COL_PARALLEL_MIN_WORK;
    let threads = if parallel { threads.max(1) } else { 1 };
    // Threads without work are worse than columns that wait.
    let width = k.div_ceil(threads).clamp(1, SCORE_COLUMNS);
    let fill = |(part, dst): (usize, &mut [&mut [f64]])| {
        if cancel.is_cancelled() {
            return Err(SessionError::interrupted());
        }
        dst.iter_mut().for_each(|dst| dst.fill(0.0));
        let first = part * width;
        if let Some(rows) = rows_subset {
            for (j, dst) in dst.iter_mut().enumerate() {
                let cids = |row: u32| row_cids[row as usize] as usize - g_lo;
                add_scores_of_rows(design, first + j, we_slice, rows, col_scale, cids, dst);
            }
            return Ok(());
        }
        let sum = match dst.len() {
            1 => sum_cluster_scores::<1>,
            2 => sum_cluster_scores::<2>,
            3 => sum_cluster_scores::<3>,
            _ => sum_cluster_scores::<SCORE_COLUMNS>,
        };
        sum(design, first, we_slice, row_cids, col_scale, dst);
        Ok(())
    };
    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1 {
        use rayon::prelude::*;
        let parts = || {
            let parts = columns.par_chunks_mut(width).enumerate();
            parts.try_for_each(fill)
        };
        if let Some(done) = crate::parallel::try_run_in_pool(threads, parts) {
            return done;
        }
    }
    columns.chunks_mut(width).enumerate().try_for_each(fill)
}

/// Add the scores of the column `j` in some `rows` to the sums of their clusters.
fn add_scores_of_rows(
    design: &VceDesign<'_>,
    j: usize,
    we_slice: &[f64],
    rows: &[u32],
    col_scale: Option<&[f64]>,
    cluster: impl Fn(u32) -> usize,
    dst: &mut [f64],
) {
    let scale = col_scale.map(|scales| scales[j]);
    let mut add = |row: usize, x: f64| dst[cluster(row as u32)] += we_slice[row] * x;
    match design {
        VceDesign::Centered {
            slope_cols,
            x_pivots,
            x_shifted,
            ..
        } => {
            let Some(col) = slope_cols.get(j) else {
                rows.iter().for_each(|&row| add(row as usize, 1.0));
                return;
            };
            let (pj, sj) = (x_pivots[j], x_shifted[j]);
            if let Some(cs) = scale {
                col.for_each_value(Some(rows), |i, x| add(i, ((x - pj) - sj) * cs));
            } else {
                col.for_each_value(Some(rows), |i, x| add(i, (x - pj) - sj));
            }
        }
        VceDesign::Uncentered { cols, .. } => {
            if let Some(cs) = scale {
                cols[j].for_each_value(Some(rows), |i, x| add(i, x * cs));
            } else {
                cols[j].for_each_value(Some(rows), add);
            }
        }
    }
}

/// Apply `bread` to a column-major flat cluster-score strip (`k <= VCE_SMALL_SYRK_MAX_K`) and
/// accumulate `v_upper += U' * U` where `U = S * B'` in deterministic chunks of
/// `VCE_CLUSTER_SYRK_CHUNK`.
#[allow(clippy::too_many_arguments)]
fn accumulate_flat_scores_vce_upper(
    scores_flat: &[f64],
    g_len: usize,
    bread: &ScaledBread,
    threads: usize,
    cancel: &crate::session::CancelToken,
    v_upper: &mut [f64],
) -> Result<(), SessionError> {
    let k = bread.design_rank();
    let n_chunks = g_len.div_ceil(VCE_CLUSTER_SYRK_CHUNK);
    #[cfg(not(target_arch = "wasm32"))]
    let use_parallel = g_len.saturating_mul(k).saturating_mul(k) >= VCE_PARALLEL_MIN_WORK;
    #[cfg(target_arch = "wasm32")]
    let use_parallel = false;

    accumulate_upper_chunks_into(
        n_chunks,
        k,
        use_parallel,
        threads,
        cancel,
        v_upper,
        |chunk_idx, local| {
            let lo = chunk_idx * VCE_CLUSTER_SYRK_CHUNK;
            let hi = (lo + VCE_CLUSTER_SYRK_CHUNK).min(g_len);
            let tile_cap = VCE_SMALL_TILE_ROWS.min(hi - lo);
            let mut u_buf = vec![0.0f64; k * tile_cap];
            let mut cursor = lo;
            while cursor < hi {
                let tlen = (hi - cursor).min(tile_cap);
                apply_bread_flat_to_u(
                    bread,
                    scores_flat,
                    g_len,
                    cursor,
                    None,
                    tlen,
                    &mut u_buf,
                    tile_cap,
                );
                accumulate_syrk_upper_direct(&u_buf, tile_cap, 0, tlen, k, local);
                cursor += tlen;
            }
        },
    )
}

/// Apply `bread` to a wide `faer::Mat<f64>` cluster-score strip (`k > VCE_SMALL_SYRK_MAX_K`) and
/// accumulate `v_upper += U' * U` where `U = S * B'` in deterministic chunks of
/// `VCE_CLUSTER_SYRK_CHUNK`.
#[allow(clippy::too_many_arguments)]
fn accumulate_mat_scores_vce_upper(
    scores_mat: &Mat<f64>,
    g_len: usize,
    bread: &ScaledBread,
    threads: usize,
    cancel: &crate::session::CancelToken,
    v_upper: &mut [f64],
) -> Result<(), SessionError> {
    let k = bread.design_rank();
    let n_chunks = g_len.div_ceil(VCE_CLUSTER_SYRK_CHUNK);
    let max_tile_cap = vce_tile_rows_for_width(2 * k);
    #[cfg(not(target_arch = "wasm32"))]
    let use_parallel = g_len.saturating_mul(k).saturating_mul(k) >= VCE_PARALLEL_MIN_WORK;
    #[cfg(target_arch = "wasm32")]
    let use_parallel = false;

    accumulate_upper_chunks_into(
        n_chunks,
        k,
        use_parallel,
        threads,
        cancel,
        v_upper,
        |chunk_idx, local| {
            let lo = chunk_idx * VCE_CLUSTER_SYRK_CHUNK;
            let hi = (lo + VCE_CLUSTER_SYRK_CHUNK).min(g_len);
            let tile_cap = max_tile_cap.min(hi - lo);
            let mut u_tile = Mat::<f64>::zeros(tile_cap, k);
            let mut v_mat = Mat::<f64>::zeros(k, k);
            let mut xbar_dot_u = vec![0.0f64; tile_cap];
            let mut cursor = lo;
            while cursor < hi {
                let tlen = (hi - cursor).min(tile_cap);
                apply_bread_mat_to_u(
                    bread,
                    scores_mat.as_ref().subrows(cursor, tlen),
                    None,
                    &mut u_tile,
                    &mut xbar_dot_u,
                );
                let u_sub = u_tile.as_ref().subrows(0, tlen);
                dense::add_cross_products(v_mat.as_mut(), u_sub);
                cursor += tlen;
            }
            clear_upper_avx_state();
            add_mat_upper_to_flat(&v_mat, local, k);
        },
    )
}

/// Fill one strip of cluster scores (`g_len × k`), apply `bread` to form `U_strip = S_strip * B'`,
/// and accumulate `U_strip' * U_strip` into `v_upper`.
#[allow(clippy::too_many_arguments)]
fn accumulate_cluster_strip_vce(
    design: &VceDesign<'_>,
    bread: &ScaledBread,
    we_slice: &[f64],
    row_cids: &[u32],
    rows_subset: Option<&[u32]>,
    g_lo: usize,
    g_len: usize,
    threads: usize,
    cancel: &crate::session::CancelToken,
    v_upper: &mut [f64],
    flat_scratch: &mut Vec<f64>,
    mat_scratch: &mut Option<Mat<f64>>,
) -> Result<(), SessionError> {
    let k = bread.design_rank();
    let fill = |columns: &mut [&mut [f64]]| {
        accumulate_cluster_scores(
            design,
            bread,
            we_slice,
            row_cids,
            rows_subset,
            g_lo,
            threads,
            cancel,
            columns,
        )
    };
    if k <= VCE_SMALL_SYRK_MAX_K {
        let needed = g_len * k;
        if flat_scratch.len() < needed {
            flat_scratch.resize(needed, 0.0);
        }
        let buf = &mut flat_scratch[..needed];
        fill(&mut buf.chunks_exact_mut(g_len).collect::<Vec<_>>())?;
        return accumulate_flat_scores_vce_upper(buf, g_len, bread, threads, cancel, v_upper);
    }
    let scores_mat = mat_scratch.get_or_insert_with(|| Mat::<f64>::zeros(g_len, k));
    let columns = scores_mat.col_iter_mut().map(|column| {
        let column = column.try_as_col_major_mut();
        &mut column
            .expect("contiguous column-major Mat column")
            .as_slice_mut()[..g_len]
    });
    fill(&mut columns.collect::<Vec<_>>())?;
    accumulate_mat_scores_vce_upper(scores_mat, g_len, bread, threads, cancel, v_upper)
}

/// Cluster-robust (`vce(cluster clustvar)`) O(N*K) score accumulation + O(G*K^2) bread transform
/// before bounded-memory SYRK (`V = q * (S B')' (S B')`) so near-collinear designs preserve
/// `O(eps * kappa)` accuracy and positive semi-definiteness.
#[allow(clippy::too_many_arguments)]
fn compute_cluster_vce(
    design: &VceDesign<'_>,
    xtx_inv: &Mat<f64>,
    residuals: &[f64],
    w_eff: Option<&[f64]>,
    c_col: &crate::dataset::ColumnData,
    kept_rows: &[usize],
    n_eff: f64,
    df_resid: f64,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<(Mat<f64>, usize), SessionError> {
    let n_rows = residuals.len();
    let k = design.design_rank();
    let (row_cids, g_count) = number_rows(c_col, kept_rows);
    if g_count < 2 {
        return Ok((Mat::<f64>::zeros(k, k), g_count));
    }

    // In `vce(cluster)`, all weight kinds (including `[fw]`) sum `w_i * e_i` within each cluster.
    let (r_scale, r_exp, is_all_zero) =
        compute_residual_power2_scale(n_rows, residuals, w_eff, false);
    if is_all_zero {
        return Ok((Mat::<f64>::zeros(k, k), g_count));
    }

    let g_f = g_count as f64;
    let q = (g_f / (g_f - 1.0)) * ((n_eff - 1.0) / df_resid);

    // Fast path for intercept-only (`r_s == 0`, `design_rank == 1`).
    if let VceDesign::Centered {
        slope_cols,
        inv_n_eff,
        ..
    } = design
        && slope_cols.is_empty()
    {
        let mut s_cons = vec![0.0f64; g_count];
        match w_eff {
            None => {
                for (i, &cid) in row_cids.iter().enumerate() {
                    s_cons[cid as usize] += residuals[i] * r_scale;
                }
            }
            Some(ws) => {
                for (i, &cid) in row_cids.iter().enumerate() {
                    s_cons[cid as usize] += (ws[i] * residuals[i]) * r_scale;
                }
            }
        }
        let mut m00 = 0.0f64;
        for &sg in &s_cons {
            m00 += sg * sg;
        }
        let inv_r_scale = pow2_f64(-r_exp);
        let s = *inv_n_eff * inv_r_scale;
        let mut v = Mat::<f64>::zeros(1, 1);
        let val = q * ((s * m00) * s);
        v[(0, 0)] = if val < 0.0 { 0.0 } else { val };
        return Ok((v, g_count));
    }

    let bread = ScaledBread::new(design, xtx_inv);

    // Special case `G == N`: every observation is a singleton cluster, so `(S B')' (S B')` equals
    // the observation-level influence sum `sum_i (B (w_i e_i z_i))(B (w_i e_i z_i))'` with zero
    // cluster score allocation.
    if g_count == n_rows {
        let v_upper = compute_robust_vce_upper(
            design, &bread, residuals, w_eff, false, r_scale, threads, cancel,
        )?;
        let v = finalize_scaled_vce_upper(&v_upper, q, &bread.col_exps, r_exp);
        return Ok((v, g_count));
    }

    // Materialize `we_i = (w_i * e_i) * r_scale` once (or borrow `&residuals` zero-copy).
    let we_owned: Vec<f64>;
    let we_slice: &[f64] = match w_eff {
        None if r_scale == 1.0 => residuals,
        None => {
            we_owned = residuals.iter().map(|&e| e * r_scale).collect();
            &we_owned
        }
        Some(ws) => {
            we_owned = if r_scale == 1.0 {
                ws.iter()
                    .zip(residuals.iter())
                    .map(|(&w, &e)| w * e)
                    .collect()
            } else {
                ws.iter()
                    .zip(residuals.iter())
                    .map(|(&w, &e)| (w * e) * r_scale)
                    .collect()
            };
            &we_owned
        }
    };

    let strip_g = (VCE_MAX_CLUSTER_SCORE_ELEMS / k.max(1))
        .max(256)
        .min(g_count);
    let n_strips = g_count.div_ceil(strip_g);
    let mut v_upper = vec![0.0f64; k * k];
    let mut flat_scratch: Vec<f64> = Vec::new();
    let mut mat_scratch: Option<Mat<f64>> = None;

    if n_strips == 1 {
        accumulate_cluster_strip_vce(
            design,
            &bread,
            we_slice,
            &row_cids,
            None,
            0,
            g_count,
            threads,
            cancel,
            &mut v_upper,
            &mut flat_scratch,
            &mut mat_scratch,
        )?;
    } else {
        // Bounded-memory O(N) counting-sort of row indices into cluster strips preserving exact
        // ascending row order inside every strip so `1T` and `MT` are bit-identical.
        let mut strip_counts = vec![0usize; n_strips];
        for &cid in &row_cids {
            strip_counts[(cid as usize) / strip_g] += 1;
        }
        let mut strip_offsets = vec![0usize; n_strips + 1];
        for s in 0..n_strips {
            strip_offsets[s + 1] = strip_offsets[s] + strip_counts[s];
        }
        let mut cursors = strip_offsets[..n_strips].to_vec();
        let mut strip_rows = vec![0u32; n_rows];
        for (i, &cid) in row_cids.iter().enumerate() {
            let s = (cid as usize) / strip_g;
            let pos = cursors[s];
            strip_rows[pos] = i as u32;
            cursors[s] = pos + 1;
        }
        if k > VCE_SMALL_SYRK_MAX_K {
            mat_scratch = Some(Mat::<f64>::zeros(strip_g, k));
        }
        for s in 0..n_strips {
            if cancel.is_cancelled() {
                return Err(SessionError::interrupted());
            }
            let g_lo = s * strip_g;
            let g_hi = (g_lo + strip_g).min(g_count);
            let g_len = g_hi - g_lo;
            let rows_s = &strip_rows[strip_offsets[s]..strip_offsets[s + 1]];
            accumulate_cluster_strip_vce(
                design,
                &bread,
                we_slice,
                &row_cids,
                Some(rows_s),
                g_lo,
                g_len,
                threads,
                cancel,
                &mut v_upper,
                &mut flat_scratch,
                &mut mat_scratch,
            )?;
        }
    }

    let v = finalize_scaled_vce_upper(&v_upper, q, &bread.col_exps, r_exp);
    Ok((v, g_count))
}

#[inline]
fn hc23_row_factor(
    e: f64,
    wi: f64,
    h_unit: f64,
    is_fweight: bool,
    is_hc3: bool,
    y_scale: f64,
) -> f64 {
    // For `[fw]`, leverage is the unit leverage `x_i' (X' W X)^{-1} x_i`;
    // for unweighted/`[aw]`/`[pw]`, `w_eff[i] * x_i' (X' W X)^{-1} x_i`.
    let h_i = if is_fweight { h_unit } else { wi * h_unit };
    let denom = 1.0 - h_i;
    if denom <= 0.0 || (denom <= 1e-12 && e.abs() <= 1e-11 * y_scale) {
        return 0.0;
    }
    if is_fweight {
        if wi <= 0.0 {
            return 0.0;
        }
        if is_hc3 {
            (wi.sqrt() * e) / denom
        } else {
            (wi / denom).sqrt() * e
        }
    } else {
        let we = wi * e;
        if is_hc3 {
            we / denom
        } else {
            we / denom.sqrt()
        }
    }
}

/// Accumulate HC2/HC3 upper-triangular covariance chunk over `[lo, hi)` into `out_upper`.
#[allow(clippy::too_many_arguments)]
fn accumulate_hc23_chunk(
    design: &VceDesign<'_>,
    residuals: &[f64],
    w_eff: Option<&[f64]>,
    is_fweight: bool,
    is_hc3: bool,
    y_scale: f64,
    lo: usize,
    hi: usize,
    out_upper: &mut [f64],
) {
    let k = design.design_rank();
    let len = hi - lo;
    if len == 0 || k == 0 {
        return;
    }
    let mut buffer = Vec::new();

    if k <= VCE_SMALL_SYRK_MAX_K {
        let tile_cap = VCE_SMALL_TILE_ROWS.min(len);
        let x_width = match design {
            VceDesign::Centered { slope_cols, .. } => slope_cols.len(),
            VceDesign::Uncentered { cols, .. } => cols.len(),
        };
        let mut x_buf = vec![0.0f64; x_width * tile_cap];
        let mut u_buf = vec![0.0f64; k * tile_cap];
        let mut quad = vec![0.0f64; tile_cap];
        let mut xbar_dot_u = vec![0.0f64; tile_cap];
        let mut row_factor = vec![0.0f64; tile_cap];

        let mut cursor = lo;
        while cursor < hi {
            let tlen = (hi - cursor).min(tile_cap);
            let t_hi = cursor + tlen;
            match design {
                VceDesign::Centered {
                    slope_cols,
                    x_pivots,
                    x_shifted,
                    x_bar,
                    s_inv,
                    inv_n_eff,
                } => {
                    let r_s = slope_cols.len();
                    for j in 0..r_s {
                        let dst = &mut x_buf[j * tile_cap..j * tile_cap + tlen];
                        write_centered(slope_cols[j], cursor, x_pivots[j], x_shifted[j], dst);
                    }
                    for a in 0..r_s {
                        let u_dst = &mut u_buf[a * tile_cap..a * tile_cap + tlen];
                        u_dst.fill(0.0);
                        for b in 0..r_s {
                            let coeff = s_inv[(a, b)];
                            let x_src = &x_buf[b * tile_cap..b * tile_cap + tlen];
                            for t in 0..tlen {
                                u_dst[t] += x_src[t] * coeff;
                            }
                        }
                    }
                    quad[..tlen].fill(0.0);
                    xbar_dot_u[..tlen].fill(0.0);
                    for j in 0..r_s {
                        let x_col = &x_buf[j * tile_cap..j * tile_cap + tlen];
                        let u_col = &u_buf[j * tile_cap..j * tile_cap + tlen];
                        let xb = x_bar[j];
                        for t in 0..tlen {
                            let u = u_col[t];
                            quad[t] += x_col[t] * u;
                            xbar_dot_u[t] += xb * u;
                        }
                    }
                    let u_cons = &mut u_buf[r_s * tile_cap..r_s * tile_cap + tlen];
                    let mut any_zero = false;
                    for t in 0..tlen {
                        let i = cursor + t;
                        let wi = w_eff.map_or(1.0, |ws| ws[i]);
                        let h_unit = *inv_n_eff + quad[t];
                        let rf =
                            hc23_row_factor(residuals[i], wi, h_unit, is_fweight, is_hc3, y_scale);
                        row_factor[t] = rf;
                        if rf == 0.0 {
                            any_zero = true;
                            u_cons[t] = 0.0;
                        } else {
                            u_cons[t] = rf * (*inv_n_eff - xbar_dot_u[t]);
                        }
                    }
                    for j in 0..r_s {
                        let u_col = &mut u_buf[j * tile_cap..j * tile_cap + tlen];
                        if any_zero {
                            for t in 0..tlen {
                                let rf = row_factor[t];
                                u_col[t] = if rf == 0.0 { 0.0 } else { u_col[t] * rf };
                            }
                        } else {
                            for t in 0..tlen {
                                u_col[t] *= row_factor[t];
                            }
                        }
                    }
                }
                VceDesign::Uncentered { cols, xtx_inv } => {
                    for (j, col) in cols.iter().enumerate() {
                        let src = col.part(cursor, t_hi, &mut buffer);
                        x_buf[j * tile_cap..j * tile_cap + tlen].copy_from_slice(src);
                    }
                    for a in 0..k {
                        let u_dst = &mut u_buf[a * tile_cap..a * tile_cap + tlen];
                        u_dst.fill(0.0);
                        for b in 0..k {
                            let coeff = xtx_inv[(a, b)];
                            let x_src = &x_buf[b * tile_cap..b * tile_cap + tlen];
                            for t in 0..tlen {
                                u_dst[t] += x_src[t] * coeff;
                            }
                        }
                    }
                    quad[..tlen].fill(0.0);
                    for j in 0..k {
                        let x_col = &x_buf[j * tile_cap..j * tile_cap + tlen];
                        let u_col = &u_buf[j * tile_cap..j * tile_cap + tlen];
                        for t in 0..tlen {
                            quad[t] += x_col[t] * u_col[t];
                        }
                    }
                    let mut any_zero = false;
                    for t in 0..tlen {
                        let i = cursor + t;
                        let wi = w_eff.map_or(1.0, |ws| ws[i]);
                        let rf =
                            hc23_row_factor(residuals[i], wi, quad[t], is_fweight, is_hc3, y_scale);
                        row_factor[t] = rf;
                        if rf == 0.0 {
                            any_zero = true;
                        }
                    }
                    for j in 0..k {
                        let u_col = &mut u_buf[j * tile_cap..j * tile_cap + tlen];
                        if any_zero {
                            for t in 0..tlen {
                                let rf = row_factor[t];
                                u_col[t] = if rf == 0.0 { 0.0 } else { u_col[t] * rf };
                            }
                        } else {
                            for t in 0..tlen {
                                u_col[t] *= row_factor[t];
                            }
                        }
                    }
                }
            }
            accumulate_syrk_upper_direct(&u_buf, tile_cap, 0, tlen, k, out_upper);
            cursor = t_hi;
        }
        return;
    }

    // Wide design (`k > VCE_SMALL_SYRK_MAX_K`): L2-resident `faer` GEMM + SYRK.
    let tile_cap = vce_tile_rows_for_width(2 * k).min(len);
    let x_width = match design {
        VceDesign::Centered { slope_cols, .. } => slope_cols.len(),
        VceDesign::Uncentered { cols, .. } => cols.len(),
    };
    let mut x_tile = Mat::<f64>::zeros(tile_cap, x_width);
    let mut u_tile = Mat::<f64>::zeros(tile_cap, k);
    let mut v_mat = Mat::<f64>::zeros(k, k);
    let mut quad = vec![0.0f64; tile_cap];
    let mut xbar_dot_u = vec![0.0f64; tile_cap];
    let mut row_factor = vec![0.0f64; tile_cap];

    let mut cursor = lo;
    while cursor < hi {
        let tlen = (hi - cursor).min(tile_cap);
        let t_hi = cursor + tlen;
        match design {
            VceDesign::Centered {
                slope_cols,
                x_pivots,
                x_shifted,
                x_bar,
                s_inv,
                inv_n_eff,
            } => {
                let r_s = slope_cols.len();
                for j in 0..r_s {
                    let dst = &mut x_tile.col_as_slice_mut(j)[..tlen];
                    write_centered(slope_cols[j], cursor, x_pivots[j], x_shifted[j], dst);
                }
                dense::set_product(
                    u_tile.as_mut().submatrix_mut(0, 0, tlen, r_s),
                    x_tile.as_ref().subrows(0, tlen),
                    s_inv.as_ref().transpose(),
                );
                quad[..tlen].fill(0.0);
                xbar_dot_u[..tlen].fill(0.0);
                for j in 0..r_s {
                    let x_col = &x_tile.col_as_slice(j)[..tlen];
                    let u_col = &u_tile.col_as_slice(j)[..tlen];
                    let xb = x_bar[j];
                    for t in 0..tlen {
                        let u = u_col[t];
                        quad[t] += x_col[t] * u;
                        xbar_dot_u[t] += xb * u;
                    }
                }
                let mut any_zero = false;
                {
                    let u_cons = &mut u_tile.col_as_slice_mut(r_s)[..tlen];
                    for t in 0..tlen {
                        let i = cursor + t;
                        let wi = w_eff.map_or(1.0, |ws| ws[i]);
                        let h_unit = *inv_n_eff + quad[t];
                        let rf =
                            hc23_row_factor(residuals[i], wi, h_unit, is_fweight, is_hc3, y_scale);
                        row_factor[t] = rf;
                        if rf == 0.0 {
                            any_zero = true;
                            u_cons[t] = 0.0;
                        } else {
                            u_cons[t] = rf * (*inv_n_eff - xbar_dot_u[t]);
                        }
                    }
                }
                for j in 0..r_s {
                    let u_col = &mut u_tile.col_as_slice_mut(j)[..tlen];
                    if any_zero {
                        for t in 0..tlen {
                            let rf = row_factor[t];
                            u_col[t] = if rf == 0.0 { 0.0 } else { u_col[t] * rf };
                        }
                    } else {
                        for t in 0..tlen {
                            u_col[t] *= row_factor[t];
                        }
                    }
                }
            }
            VceDesign::Uncentered { cols, xtx_inv } => {
                for (j, col) in cols.iter().enumerate() {
                    let src = col.part(cursor, t_hi, &mut buffer);
                    x_tile.col_as_slice_mut(j)[..tlen].copy_from_slice(src);
                }
                dense::set_product(
                    u_tile.as_mut().subrows_mut(0, tlen),
                    x_tile.as_ref().subrows(0, tlen),
                    xtx_inv.as_ref().transpose(),
                );
                quad[..tlen].fill(0.0);
                for j in 0..k {
                    let x_col = &x_tile.col_as_slice(j)[..tlen];
                    let u_col = &u_tile.col_as_slice(j)[..tlen];
                    for t in 0..tlen {
                        quad[t] += x_col[t] * u_col[t];
                    }
                }
                let mut any_zero = false;
                for t in 0..tlen {
                    let i = cursor + t;
                    let wi = w_eff.map_or(1.0, |ws| ws[i]);
                    let rf =
                        hc23_row_factor(residuals[i], wi, quad[t], is_fweight, is_hc3, y_scale);
                    row_factor[t] = rf;
                    if rf == 0.0 {
                        any_zero = true;
                    }
                }
                for j in 0..k {
                    let u_col = &mut u_tile.col_as_slice_mut(j)[..tlen];
                    if any_zero {
                        for t in 0..tlen {
                            let rf = row_factor[t];
                            u_col[t] = if rf == 0.0 { 0.0 } else { u_col[t] * rf };
                        }
                    } else {
                        for t in 0..tlen {
                            u_col[t] *= row_factor[t];
                        }
                    }
                }
            }
        }
        let u_sub = u_tile.as_ref().subrows(0, tlen);
        dense::add_cross_products(v_mat.as_mut(), u_sub);
        cursor = t_hi;
    }
    clear_upper_avx_state();
    add_mat_upper_to_flat(&v_mat, out_upper, k);
}

/// HC2/HC3 (`vce(hc2)` / `vce(hc3)`) chunked GEMM leverage + SYRK covariance estimator.
#[allow(clippy::too_many_arguments)]
fn compute_hc23_vce(
    design: &VceDesign<'_>,
    xtx_inv: &Mat<f64>,
    residuals: &[f64],
    w_eff: Option<&[f64]>,
    is_fweight: bool,
    is_hc3: bool,
    y_scale: f64,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Mat<f64>, SessionError> {
    let n_rows = residuals.len();
    let k = design.design_rank();

    // Fast path for intercept-only (`r_s == 0`, `design_rank == 1`).
    if let VceDesign::Centered {
        slope_cols,
        inv_n_eff,
        ..
    } = design
        && slope_cols.is_empty()
    {
        let mut acc = 0.0f64;
        for (i, &e) in residuals.iter().enumerate() {
            let wi = w_eff.map_or(1.0, |ws| ws[i]);
            let rf = hc23_row_factor(e, wi, *inv_n_eff, is_fweight, is_hc3, y_scale);
            if rf != 0.0 {
                let s = rf * *inv_n_eff;
                acc += s * s;
            }
        }
        let mut v = Mat::<f64>::zeros(1, 1);
        v[(0, 0)] = acc;
        return Ok(v);
    }

    let bread = ScaledBread::new(design, xtx_inv);
    let (b, constant) = match design {
        VceDesign::Centered {
            s_inv, inv_n_eff, ..
        } => (*s_inv, *inv_n_eff),
        VceDesign::Uncentered { xtx_inv, .. } => (*xtx_inv, 0.0),
    };
    if let Some(groups) = design.row_groups(&bread)
        && let Some(mut factors) = groups.leverages(b, constant, w_eff, threads, cancel)?
    {
        for (i, factor) in factors.iter_mut().enumerate() {
            let wi = w_eff.map_or(1.0, |ws| ws[i]);
            *factor = hc23_row_factor(residuals[i], wi, *factor, is_fweight, is_hc3, y_scale);
        }
        let (r_scale, r_exp, is_all_zero) =
            compute_residual_power2_scale(n_rows, &factors, None, false);
        if is_all_zero {
            return Ok(Mat::<f64>::zeros(k, k));
        }
        factors.iter_mut().for_each(|factor| *factor *= r_scale);
        if let Some(rows) = groups.reduced_rows(&factors, threads, cancel)? {
            let total = reduced_rows_vce_upper(rows, &groups, &bread, threads, cancel)?;
            return Ok(finalize_scaled_vce_upper(
                &total,
                1.0,
                &bread.col_exps,
                r_exp,
            ));
        }
    }

    let chunk_size = vce_row_chunk_size(n_rows);
    let n_chunks = n_rows.div_ceil(chunk_size);
    let mut total = vec![0.0f64; k * k];

    #[cfg(not(target_arch = "wasm32"))]
    let use_parallel = n_rows >= crate::parallel::PARALLEL_OLS_ROW_THRESHOLD
        || n_rows.saturating_mul(k).saturating_mul(k) >= VCE_PARALLEL_MIN_WORK;
    #[cfg(target_arch = "wasm32")]
    let use_parallel = false;

    accumulate_upper_chunks_into(
        n_chunks,
        k,
        use_parallel,
        threads,
        cancel,
        &mut total,
        |chunk_idx, local| {
            let lo = chunk_idx * chunk_size;
            let hi = (lo + chunk_size).min(n_rows);
            accumulate_hc23_chunk(
                design, residuals, w_eff, is_fweight, is_hc3, y_scale, lo, hi, local,
            );
        },
    )?;
    Ok(upper_flat_to_sym_mat(&total, k))
}

/// Overflow/underflow-safe weighted centered L2 norm `sqrt(sum_i w_i (x_i - xbar)^2)`, returning
/// Compute shift-invariant weighted centered sum of squares `sum_i w_i (y_i - ybar)^2`.
fn weighted_centered_ss(vals: &[f64], w_eff: Option<&[f64]>, n_eff: f64) -> f64 {
    let Some(&pivot) = vals.first() else {
        return 0.0;
    };
    if vals.iter().all(|&v| v == pivot) || n_eff <= 0.0 {
        return 0.0;
    }
    let shifted_mean = match w_eff {
        None => vals.iter().map(|&x| (x - pivot) / n_eff).sum::<f64>(),
        Some(ws) => vals
            .iter()
            .zip(ws.iter())
            .map(|(&x, &w)| (w / n_eff) * (x - pivot))
            .sum::<f64>(),
    };
    match w_eff {
        None => vals
            .iter()
            .map(|&x| {
                let d = (x - pivot) - shifted_mean;
                d * d
            })
            .sum(),
        Some(ws) => vals
            .iter()
            .zip(ws.iter())
            .map(|(&x, &w)| {
                let d = (x - pivot) - shifted_mean;
                w * d * d
            })
            .sum(),
    }
}

/// Test whether the constant vector `1` lies in the weighted column space of `kept_cols` within
/// `tol`, a share of its norm (`hascons` screening of `_cons` last), returning the linear
/// combination weights `gamma` (`X gamma == 1`) when spanned.
fn constant_in_column_span(
    kept_cols: &[&[f64]],
    xtx_inv: &Mat<f64>,
    w_eff: Option<&[f64]>,
    n_eff: f64,
    tol: f64,
) -> Option<Vec<f64>> {
    let r = kept_cols.len();
    if r == 0 || n_eff <= 0.0 {
        return None;
    }
    let weight = |i: usize| w_eff.map_or(1.0, |ws| ws[i]);
    let mut gamma = vec![0.0f64; r];
    let mut left = vec![1.0f64; kept_cols[0].len()];
    // The later steps take back the rounding of the first: `yr yr2` leave 1e-10 of the constant.
    for _ in 0..3 {
        let s: Vec<f64> = (kept_cols.iter())
            .map(|col| {
                let terms = col.iter().zip(&left).enumerate();
                terms.map(|(i, (x, e))| weight(i) * x * e).sum()
            })
            .collect();
        for (a, col) in kept_cols.iter().enumerate() {
            let step: f64 = (0..r).map(|b| xtx_inv[(a, b)] * s[b]).sum();
            if !step.is_finite() {
                return None;
            }
            gamma[a] += step;
            left.iter_mut().zip(*col).for_each(|(e, x)| *e -= step * x);
        }
    }
    let rem_sq: f64 = (left.iter().enumerate())
        .map(|(i, e)| weight(i) * e * e)
        .sum();
    ((rem_sq / n_eff).sqrt() <= tol).then_some(gamma)
}

/// `None` if `x` is constant across the sample or non-finite.
fn weighted_centered_norm(column: ColumnRef<'_>, w_eff: Option<&[f64]>, n_eff: f64) -> Option<f64> {
    if column.n_rows() == 0 {
        return None;
    }
    let first = column.at(0);
    let mut constant = true;
    column.for_each_value(None, |_, x| constant &= x == first);
    if constant {
        return None;
    }
    let mut mean = 0.0f64;
    match w_eff {
        None => column.for_each_value(None, |_, x| mean += x / n_eff),
        Some(ws) => column.for_each_value(None, |i, x| mean += (ws[i] / n_eff) * x),
    }
    if !mean.is_finite() {
        return None;
    }
    let mut max_dev = 0.0f64;
    column.for_each_value(None, |_, x| max_dev = max_dev.max((x - mean).abs()));
    if max_dev == 0.0 || !max_dev.is_finite() {
        return None;
    }
    let mut scaled_ss = 0.0f64;
    match w_eff {
        None => column.for_each_value(None, |_, x| scaled_ss += ((x - mean) / max_dev).powi(2)),
        Some(ws) => column.for_each_value(None, |i, x| {
            scaled_ss += ws[i] * ((x - mean) / max_dev).powi(2);
        }),
    }
    let norm = max_dev * scaled_ss.sqrt();
    (norm > 0.0 && norm.is_finite()).then_some(norm)
}

/// Compute `b * sd_x / sd_y` without intermediate overflow/underflow even when `sd_x` and `sd_y`
/// differ by `> 1e150`, returning `None` if the final value is non-finite.
fn standardized_beta(b: f64, sd_x: f64, sd_y: f64) -> Option<f64> {
    if !b.is_finite() || !sd_x.is_finite() || !sd_y.is_finite() || sd_y <= 0.0 {
        return None;
    }
    if b == 0.0 {
        return Some(0.0);
    }
    // Try both multiplication orders first (exact IEEE rounding without log/exp loss),
    // falling back to log-space magnitude only when both intermediate products overflow/underflow.
    let direct_a = (b * sd_x) / sd_y;
    if direct_a.is_finite() && direct_a != 0.0 {
        return Some(direct_a);
    }
    let direct_b = b * (sd_x / sd_y);
    if direct_b.is_finite() && direct_b != 0.0 {
        return Some(direct_b);
    }
    let direct_c = (b / sd_y) * sd_x;
    if direct_c.is_finite() && direct_c != 0.0 {
        return Some(direct_c);
    }
    let mag = (b.abs().ln() + sd_x.ln() - sd_y.ln()).exp();
    mag.is_finite().then(|| mag.copysign(b))
}

/// Sizes of numbers whose sums, squares and products stay far from the ends of a double.
const TAME: std::ops::RangeInclusive<f64> = 1e-60..=1e60;

/// What stands for the norm of an omitted column in `e(beta)`. Its coefficient is zero, so nobody
/// reads the size of the norm, only whether there is one: `None` where the column is constant.
///
/// A design with interactions has hundreds of omitted cells. The norm of each needs five passes
/// over the rows ([`eval_column_centered_norm`]), the answer mostly the first few rows.
/// `tame_weights` says that all weights and their sum are in [`TAME`].
fn omitted_column_norm(
    dataset: &crate::dataset::StataDataset,
    col_spec: &crate::estimation::factor::FittedColumnSpec,
    kept_rows: &[usize],
    w_eff: Option<&[f64]>,
    n_eff: f64,
    tame_weights: bool,
) -> Option<f64> {
    use crate::dataset::StataNum;
    use crate::estimation::factor::FittedComponent;

    // Zero in all rows.
    if col_spec.is_empty {
        return None;
    }
    let mut factors = Vec::new();
    let mut numbers = Vec::new();
    for component in &col_spec.components {
        match component {
            FittedComponent::Constant => {}
            FittedComponent::Continuous { var, .. } => numbers.push(dataset.variable(var)?.data()),
            FittedComponent::FactorLevel { var, level, .. } => {
                factors.push((dataset.variable(var)?.data(), *level as f64));
            }
        }
    }
    let in_cell = |row: usize| {
        let mut factors = factors.iter();
        factors.all(|(data, level)| data.get_num(row) == Some(StataNum::Finite(*level)))
    };
    if tame_weights && numbers.is_empty() && !factors.is_empty() {
        // The cell is not empty: one row outside of it is enough.
        return (!kept_rows.iter().all(|&row| in_cell(row))).then_some(1.0);
    }
    if tame_weights {
        let (mut low, mut high, mut tame) = (f64::INFINITY, f64::NEG_INFINITY, true);
        for &row in kept_rows {
            let mut x = 1.0;
            for data in &numbers {
                x *= data.get_num(row)?.finite()?;
            }
            if !in_cell(row) {
                x = 0.0;
            }
            (low, high) = (low.min(x), high.max(x));
            tame &= x.abs() <= 1e100;
        }
        if tame && low == high {
            return None;
        }
        // The norm of such numbers is neither zero nor infinite.
        if tame && high - low >= 1e-100 {
            return Some(1.0);
        }
    }
    eval_column_centered_norm(dataset, col_spec, kept_rows, w_eff, n_eff)
}

/// Re-evaluate a pre-omitted design column (base level, duplicate, explicit `o.`) on the kept
/// sample so `e(beta)` distinguishes non-constant omitted terms (`0`) from constant terms (`.`).
fn eval_column_centered_norm(
    dataset: &crate::dataset::StataDataset,
    col_spec: &crate::estimation::factor::FittedColumnSpec,
    kept_rows: &[usize],
    w_eff: Option<&[f64]>,
    n_eff: f64,
) -> Option<f64> {
    use crate::dataset::StataNum;
    use crate::estimation::factor::FittedComponent;

    let mut vals = vec![1.0f64; kept_rows.len()];
    for comp in &col_spec.components {
        match comp {
            FittedComponent::Constant => {}
            FittedComponent::Continuous { var, .. } => {
                let data = dataset.variable(var)?.data();
                for (dst, &row) in vals.iter_mut().zip(kept_rows.iter()) {
                    match data.get_num(row) {
                        Some(StataNum::Finite(v)) => *dst *= v,
                        _ => return None,
                    }
                }
            }
            FittedComponent::FactorLevel { var, level, .. } => {
                let data = dataset.variable(var)?.data();
                let target = *level as f64;
                for (dst, &row) in vals.iter_mut().zip(kept_rows.iter()) {
                    match data.get_num(row) {
                        Some(StataNum::Finite(v)) if v == target => {}
                        Some(StataNum::Finite(_)) => *dst = 0.0,
                        _ => return None,
                    }
                }
            }
        }
    }
    weighted_centered_norm(vals.as_slice().into(), w_eff, n_eff)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::ColumnData;
    use crate::session::{CancelToken, MatrixCell, StataSession};

    fn extract_mat_bits(session: &StataSession, name: &str) -> Vec<u64> {
        let mat = session
            .e_returns()
            .get_matrix(name)
            .unwrap_or_else(|| panic!("missing e({name})"));
        mat.values
            .iter()
            .map(|c| match c {
                MatrixCell::Finite(v) => v.to_bits(),
                MatrixCell::Missing(_) => u64::MAX,
            })
            .collect()
    }

    /// The short answer has to say for every column what the norm itself says.
    #[test]
    fn an_omitted_column_varies_when_its_norm_exists() {
        use crate::dataset::{PackedDouble, StataDataset, StataVariable};
        use crate::estimation::factor::{FittedColumnSpec, FittedComponent, LevelTag};

        let mut state = 7_u64;
        let mut below = move |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize % n
        };
        let values = [
            0.0, 1.0, 2.0, -3.0, 0.1, 1e-170, -1e-170, 1e90, 1e200, -1e200,
        ];
        let sizes = [1.0, 2.0, 0.3, 1e-200, 1e200];
        let mut found = [0; 2];
        for case in 0..4000 {
            let rows = 1 + below(5);
            let mut data = StataDataset::with_obs(rows);
            // The smaller the choice, the more columns are constant or tame.
            let (levels, choice) = (1 + below(3), 1 + below(values.len()));
            for name in ["a", "b", "x", "z"] {
                let cells = (0..rows).map(|_| match name {
                    "a" | "b" => below(levels) as f64,
                    _ => values[below(choice)],
                });
                let cells: Vec<PackedDouble> = cells.map(PackedDouble::finite).collect();
                let column = ColumnData::Double(cells.into());
                data.add_variable(StataVariable::new(name, column)).unwrap();
            }
            let factor = |var: &str, level: usize| FittedComponent::FactorLevel {
                var: var.to_string(),
                level: level as i64,
                tag: LevelTag::Omitted,
            };
            let number = |var: &str| FittedComponent::Continuous {
                var: var.to_string(),
                omitted_tag: true,
            };
            let mut components = Vec::new();
            for (k, var) in ["x", "a", "z", "b"].into_iter().enumerate() {
                match below(2) {
                    0 => {}
                    _ if k % 2 == 1 => components.push(factor(var, below(levels))),
                    _ => components.push(number(var)),
                }
            }
            let level_of = |component: &FittedComponent, row: usize| match component {
                FittedComponent::FactorLevel { var, level, .. } => {
                    let cell = data.variable(var).unwrap().data().get_num(row);
                    cell == Some(crate::dataset::StataNum::Finite(*level as f64))
                }
                _ => true,
            };
            let has_rows = (0..rows).any(|row| components.iter().all(|c| level_of(c, row)));
            let column = FittedColumnSpec {
                stripe: (String::new(), String::new()),
                components,
                is_base: false,
                is_empty: !has_rows,
                is_duplicate: false,
                is_omitted: true,
                drops_predicted_obs: false,
                perfect_pred_kept_value: 0.0,
            };
            let kept: Vec<usize> = (0..rows).collect();
            let choice = 1 + below(sizes.len());
            let weights: Vec<f64> = kept.iter().map(|_| sizes[below(choice)]).collect();
            let weights = (below(2) == 1).then_some(weights.as_slice());
            let n = weights.map_or(rows as f64, |ws| ws.iter().sum());
            let tame = weights.is_none_or(|ws| ws.iter().chain([&n]).all(|w| TAME.contains(w)));
            let short = omitted_column_norm(&data, &column, &kept, weights, n, tame);
            let norm = eval_column_centered_norm(&data, &column, &kept, weights, n);
            assert_eq!(short.is_some(), norm.is_some(), "case {case}: {column:?}");
            found[usize::from(short.is_some())] += 1;
        }
        assert!(found.iter().all(|&n| n > 500), "{found:?}");
    }

    /// The first row outside of a cell answers the question. The row behind it does not exist.
    #[test]
    fn an_omitted_cell_needs_only_the_first_rows() {
        use crate::dataset::StataDataset;
        use crate::estimation::factor::{FittedColumnSpec, FittedComponent, LevelTag};

        let mut data = StataDataset::with_obs(2);
        let cells = [1, 2].map(crate::dataset::PackedByte::finite).to_vec();
        let column = ColumnData::Byte(cells.into());
        data.add_variable(crate::dataset::StataVariable::new("a", column))
            .unwrap();
        let mut column = FittedColumnSpec {
            stripe: (String::new(), "1b.a".to_string()),
            components: vec![FittedComponent::FactorLevel {
                var: "a".to_string(),
                level: 1,
                tag: LevelTag::Base,
            }],
            is_base: true,
            is_empty: false,
            is_duplicate: false,
            is_omitted: true,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        };
        let rows = [0, 1, 99];
        assert!(omitted_column_norm(&data, &column, &rows, None, 3.0, true).is_some());
        column.is_empty = true;
        assert!(omitted_column_norm(&data, &column, &rows, None, 3.0, true).is_none());
    }

    fn extract_scalar_bits(session: &StataSession, name: &str) -> u64 {
        match session.e_returns().get_scalar(name) {
            Some(StataScalar::Float(v)) => v.to_bits(),
            Some(StataScalar::Missing(_) | StataScalar::String(_)) => u64::MAX,
            None => panic!("missing e({name})"),
        }
    }

    /// Reference scalar `fill_u_h` sandwich evaluator (the exact specification)
    /// used solely inside unit tests to verify ULP-level fidelity across all VCE modes.
    #[allow(clippy::too_many_arguments)]
    fn scalar_reference_vce(
        design: &VceDesign<'_>,
        residuals: &[f64],
        w_eff: Option<&[f64]>,
        is_fweight: bool,
        mode: &str,
        cluster_ids: Option<&[u32]>,
        n_eff: f64,
        df_resid: f64,
        y_scale: f64,
    ) -> Mat<f64> {
        let n_rows = residuals.len();
        let k = design.design_rank();
        let mut u_i = vec![0.0f64; k];
        let fill = |i: usize, out: &mut [f64]| -> f64 {
            match design {
                VceDesign::Centered {
                    slope_cols,
                    x_pivots,
                    x_shifted,
                    x_bar,
                    s_inv,
                    inv_n_eff,
                } => {
                    let r_s = slope_cols.len();
                    let mut quad_c = 0.0f64;
                    let mut xbar_dot_u = 0.0f64;
                    for a in 0..r_s {
                        let mut acc = 0.0f64;
                        for b in 0..r_s {
                            let xcb = (slope_cols[b][i] - x_pivots[b]) - x_shifted[b];
                            acc += s_inv[(a, b)] * xcb;
                        }
                        let xca = (slope_cols[a][i] - x_pivots[a]) - x_shifted[a];
                        out[a] = acc;
                        quad_c += xca * acc;
                        xbar_dot_u += x_bar[a] * acc;
                    }
                    out[r_s] = *inv_n_eff - xbar_dot_u;
                    *inv_n_eff + quad_c
                }
                VceDesign::Uncentered { cols, xtx_inv } => {
                    let mut h_i = 0.0f64;
                    for a in 0..k {
                        let mut acc = 0.0f64;
                        for b in 0..k {
                            acc += xtx_inv[(a, b)] * cols[b][i];
                        }
                        out[a] = acc;
                        h_i += cols[a][i] * acc;
                    }
                    h_i
                }
            }
        };

        let mut v = Mat::<f64>::zeros(k, k);
        match mode {
            "robust" => {
                let q = n_eff / df_resid;
                for (i, &e) in residuals.iter().enumerate() {
                    let wi = w_eff.map_or(1.0, |ws| ws[i]);
                    let mult = if is_fweight {
                        q * wi * e * e
                    } else {
                        let we = wi * e;
                        q * we * we
                    };
                    let _ = fill(i, &mut u_i);
                    for a in 0..k {
                        let mua = mult * u_i[a];
                        for b in a..k {
                            v[(a, b)] += mua * u_i[b];
                        }
                    }
                }
            }
            "hc2" | "hc3" => {
                let is_hc3 = mode == "hc3";
                for (i, &e) in residuals.iter().enumerate() {
                    let wi = w_eff.map_or(1.0, |ws| ws[i]);
                    let h_unit = fill(i, &mut u_i);
                    let h_i = if is_fweight { h_unit } else { wi * h_unit };
                    let denom = 1.0 - h_i;
                    if denom <= 0.0 || (denom <= 1e-12 && e.abs() <= 1e-11 * y_scale) {
                        continue;
                    }
                    let base = if is_fweight {
                        wi * e * e
                    } else {
                        let we = wi * e;
                        we * we
                    };
                    let scale = if is_hc3 {
                        base / (denom * denom)
                    } else {
                        base / denom
                    };
                    for a in 0..k {
                        let sua = scale * u_i[a];
                        for b in a..k {
                            v[(a, b)] += sua * u_i[b];
                        }
                    }
                }
            }
            "cluster" => {
                let cids = cluster_ids.expect("cluster ids");
                let g = cids.iter().copied().max().map_or(0, |m| m as usize + 1);
                if g < 2 {
                    return v;
                }
                let mut scores = vec![vec![0.0f64; k]; g];
                for i in 0..n_rows {
                    let wi = w_eff.map_or(1.0, |ws| ws[i]);
                    let we = wi * residuals[i];
                    let _ = fill(i, &mut u_i);
                    let sc = &mut scores[cids[i] as usize];
                    for a in 0..k {
                        sc[a] += we * u_i[a];
                    }
                }
                let g_f = g as f64;
                let q = (g_f / (g_f - 1.0)) * ((n_eff - 1.0) / df_resid);
                for sc in &scores {
                    for a in 0..k {
                        let qsa = q * sc[a];
                        for b in a..k {
                            v[(a, b)] += qsa * sc[b];
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        for a in 0..k {
            for b in (a + 1)..k {
                v[(b, a)] = v[(a, b)];
            }
        }
        v
    }

    fn assert_mat_close(got: &Mat<f64>, expected: &Mat<f64>, rtol: f64, atol: f64, label: &str) {
        assert_eq!(got.nrows(), expected.nrows(), "{label}: nrows mismatch");
        assert_eq!(got.ncols(), expected.ncols(), "{label}: ncols mismatch");
        let mut max_rel = 0.0f64;
        for r in 0..got.nrows() {
            for c in 0..got.ncols() {
                let g = got[(r, c)];
                let e = expected[(r, c)];
                assert!(g.is_finite(), "{label}: non-finite got[{r},{c}] = {g}");
                let diff = (g - e).abs();
                let scale = e.abs().max(g.abs()).max(1.0);
                if diff > atol && diff / scale > max_rel {
                    max_rel = diff / scale;
                }
                assert!(
                    diff <= atol + rtol * e.abs().max(g.abs()),
                    "{label}: mismatch at ({r},{c}): got={g:.16e}, expected={e:.16e}, diff={diff:.3e}"
                );
            }
        }
        assert!(max_rel <= rtol, "{label}: max_rel={max_rel:.3e} > {rtol}");
    }

    #[test]
    fn aie203_vce_1t_vs_8t_bit_identical_determinism() {
        let dir = tempfile::tempdir().expect("tempdir");
        // N = 45,000 (> PARALLEL_OLS_ROW_THRESHOLD = 32_768 and > 10 fixed 4_096 chunks),
        // K = 100 (`x1-x5` + `i.f95` + `_cons`, well above VCE_SMALL_SYRK_MAX_K = 24),
        // plus `g42k` with 42,000 clusters (`42,000 * 100 = 4,200,000 > 4,096,000`) to force the
        // multi-strip bounded-memory cluster path (`n_strips = 2`) and `id` for `G == N`!
        let setup = r#"
clear all
set obs 45000
gen long id = _n
gen int f95 = mod(_n - 1, 95) + 1
gen int g200 = mod(_n - 1, 200) + 1
gen long g42k = cond(_n <= 42000, _n, mod(_n - 1, 3000) + 1)
gen byte singleton = (_n == 1)
gen double aw = 1.0 + mod(_n, 5) * 0.25
gen int fw = 1 + mod(_n, 3)
forvalues j = 1/5 {
    gen double x`j' = sin(_n * 0.0017 * `j' + `j') + 0.3 * cos(_n * 0.0031 * (`j' + 1))
}
gen double y = 1.2 + 0.8 * x1 - 0.5 * x2 + 0.4 * x3 - 0.2 * x4 + 0.3 * x5 + 0.1 * sin(f95) + 0.5 * cos(_n * 0.019)
"#;

        let mut s1 = StataSession::new(dir.path());
        s1.set_processors(1).expect("set processors 1");
        s1.eval(setup).expect("setup 1T");

        let mut s8 = StataSession::new(dir.path());
        s8.set_processors(8).expect("set processors 8");
        s8.eval(setup).expect("setup 8T");

        let commands = [
            // Wide K=100 (`faer` BLAS-3 SYRK/GEMM path + multi-chunk parallel reduction)
            "regress y x1-x5 i.f95, vce(robust)",
            "regress y x1-x5 i.f95 [aw=aw], vce(robust)",
            "regress y x1-x5 i.f95 [pw=aw]",
            "regress y x1-x5 i.f95 [fw=fw], vce(robust)",
            "regress y x1-x5 i.f95, noconstant vce(robust)",
            "regress y x1-x5 i.f95, vce(cluster g200)",
            "regress y x1-x5 i.f95 [aw=aw], vce(cluster g42k)",
            "regress y x1-x5 i.f95 [fw=fw], vce(cluster id)",
            "regress y x1-x5 i.f95, noconstant vce(cluster g200)",
            "regress y x1-x5 i.f95 singleton, vce(hc2)",
            "regress y x1-x5 i.f95 singleton, vce(hc3)",
            "regress y x1-x5 i.f95 [fw=fw], noconstant vce(hc3)",
            // Small K=6 (`VCE_SMALL_SYRK_MAX_K = 24` L1-direct path + multi-chunk parallel)
            "regress y x1-x5, vce(robust)",
            "regress y x1-x5, vce(cluster g200)",
            "regress y x1-x5 singleton, vce(hc2)",
            "regress y x1-x5 singleton, vce(hc3)",
        ];

        for cmd in commands {
            s1.eval(cmd)
                .unwrap_or_else(|e| panic!("1T failed for `{cmd}`: {e}"));
            s8.eval(cmd)
                .unwrap_or_else(|e| panic!("8T failed for `{cmd}`: {e}"));

            assert_eq!(
                extract_mat_bits(&s1, "b"),
                extract_mat_bits(&s8, "b"),
                "1T vs 8T e(b) must be bit-identical for `{cmd}`"
            );
            assert_eq!(
                extract_mat_bits(&s1, "V"),
                extract_mat_bits(&s8, "V"),
                "1T vs 8T e(V) must be bit-identical for `{cmd}`"
            );
            assert_eq!(
                extract_scalar_bits(&s1, "rss"),
                extract_scalar_bits(&s8, "rss"),
                "1T vs 8T e(rss) must be bit-identical for `{cmd}`"
            );
            assert_eq!(
                extract_scalar_bits(&s1, "F"),
                extract_scalar_bits(&s8, "F"),
                "1T vs 8T e(F) must be bit-identical for `{cmd}`"
            );
            assert_eq!(
                extract_scalar_bits(&s1, "rank"),
                extract_scalar_bits(&s8, "rank"),
                "1T vs 8T e(rank) must be bit-identical for `{cmd}`"
            );
        }
    }

    #[test]
    fn aie203_vce_matches_scalar_reference_all_modes_and_extreme_scales() {
        let cancel = CancelToken::new();
        let n = 4_500usize; // > 4096 so multi-chunk reduction is exercised
        for &r_s in &[0usize, 5usize, 30usize] {
            let mut raw_cols: Vec<Vec<f64>> = (0..r_s)
                .map(|j| {
                    let shift = if j == 0 { 1e12 } else { 0.0 };
                    (0..n)
                        .map(|i| {
                            let t = (i + 1) as f64;
                            shift
                                + (t * 0.013 * (j + 1) as f64 + j as f64).sin()
                                + 0.25 * (t * 0.007 * (j + 2) as f64).cos()
                        })
                        .collect()
                })
                .collect();
            // Make row 0 a singleton dummy when r_s == 5 to test `h_i -> 1` skipping!
            if r_s == 5 {
                raw_cols[4] = (0..n).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
            }
            let col_slices: Vec<&[f64]> = raw_cols.iter().map(Vec::as_slice).collect();
            let y: Vec<f64> = (0..n)
                .map(|i| {
                    let t = (i + 1) as f64;
                    let mut v = 1.5 + 0.4 * (t * 0.023).sin();
                    for (j, col) in raw_cols.iter().enumerate() {
                        let x = if j == 0 { col[i] - 1e12 } else { col[i] };
                        v += ((j % 3) as f64 - 0.7) * 0.2 * x;
                    }
                    v
                })
                .collect();
            let y_scale = y.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-300);
            let fw: Vec<f64> = (0..n).map(|i| (1 + (i % 3)) as f64).collect();
            let aw_raw: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64 * 0.3).collect();
            let aw_sum: f64 = aw_raw.iter().sum();
            let aw: Vec<f64> = aw_raw.iter().map(|&w| w * (n as f64) / aw_sum).collect();

            let c_col = ColumnData::from_finite_doubles((0..n).map(|i| ((i % 37) + 1) as f64));
            let c_col_eq_n = ColumnData::from_finite_doubles((0..n).map(|i| (i + 1) as f64));
            let kept_rows: Vec<usize> = (0..n).collect();

            for &(centered, w_opt, is_fw, w_label) in &[
                (true, None, false, "centered_unw"),
                (true, Some(aw.as_slice()), false, "centered_aw"),
                (true, Some(fw.as_slice()), true, "centered_fw"),
                (false, None, false, "uncentered_unw"),
                (false, Some(fw.as_slice()), true, "uncentered_fw"),
            ] {
                if !centered && r_s == 0 {
                    continue;
                }
                let n_eff: f64 = w_opt.map_or(n as f64, |ws| ws.iter().sum());
                let candidates: Vec<usize> = (0..r_s).collect();
                // For Uncentered, strip the 1e12 shift on col 0 since uncentered Gram squares 1e12.
                let unshifted_col0: Vec<f64>;
                let mut adj_slices = col_slices.clone();
                if !centered && r_s > 0 {
                    unshifted_col0 = raw_cols[0].iter().map(|&v| v - 1e12).collect();
                    adj_slices[0] = &unshifted_col0;
                }

                let sol = gram::solve_ols_ordered(
                    &candidates,
                    &adj_slices,
                    &y,
                    w_opt,
                    centered,
                    RegressScreen::BySize,
                    4,
                    &cancel,
                )
                .expect("solve_ols_ordered");
                let k = if centered {
                    sol.kept_slots.len() + 1
                } else {
                    sol.kept_slots.len()
                };
                let df_resid = n_eff - k as f64;
                let kept_slices: Vec<&[f64]> =
                    sol.kept_slots.iter().map(|&s| adj_slices[s]).collect();
                let kept_columns: Vec<ColumnRef<'_>> =
                    kept_slices.iter().map(|&col| col.into()).collect();

                let mut residuals = vec![0.0f64; n];
                let mut xtx_inv = Mat::<f64>::zeros(k, k);
                let x_pivots_kept: Vec<f64> = if centered {
                    sol.kept_slots.iter().map(|&s| sol.x_pivots[s]).collect()
                } else {
                    Vec::new()
                };
                let x_shifted_kept: Vec<f64> = if centered {
                    sol.kept_slots
                        .iter()
                        .map(|&s| sol.x_shifted_means[s])
                        .collect()
                } else {
                    Vec::new()
                };
                let x_bar_kept: Vec<f64> = if centered {
                    sol.kept_slots.iter().map(|&s| sol.x_means[s]).collect()
                } else {
                    Vec::new()
                };
                let inv_n_eff = 1.0 / n_eff;

                let design = if centered {
                    let rs = kept_slices.len();
                    let mut s_xbar = vec![0.0f64; rs];
                    for (a, slot) in s_xbar.iter_mut().enumerate().take(rs) {
                        let mut acc = 0.0;
                        for (b, &xb) in x_bar_kept.iter().enumerate().take(rs) {
                            acc += sol.xtx_inv[(a, b)] * xb;
                        }
                        *slot = acc;
                    }
                    let xbar_s_xbar: f64 = x_bar_kept.iter().zip(&s_xbar).map(|(m, v)| m * v).sum();
                    for a in 0..rs {
                        for b in 0..rs {
                            xtx_inv[(a, b)] = sol.xtx_inv[(a, b)];
                        }
                        xtx_inv[(a, rs)] = -s_xbar[a];
                        xtx_inv[(rs, a)] = -s_xbar[a];
                    }
                    xtx_inv[(rs, rs)] = inv_n_eff + xbar_s_xbar;
                    for i in 0..n {
                        let dy = (y[i] - sol.y_pivot) - sol.y_shifted_mean;
                        let mut yhat = 0.0;
                        for j in 0..rs {
                            yhat += ((kept_slices[j][i] - x_pivots_kept[j]) - x_shifted_kept[j])
                                * sol.b[j];
                        }
                        residuals[i] = dy - yhat;
                    }
                    VceDesign::Centered {
                        slope_cols: &kept_columns,
                        x_pivots: &x_pivots_kept,
                        x_shifted: &x_shifted_kept,
                        x_bar: &x_bar_kept,
                        s_inv: &sol.xtx_inv,
                        inv_n_eff,
                    }
                } else {
                    xtx_inv = sol.xtx_inv.clone();
                    for (i, res_slot) in residuals.iter_mut().enumerate().take(n) {
                        let mut yhat = 0.0;
                        for (j, col) in kept_slices.iter().enumerate().take(k) {
                            yhat += col[i] * sol.b[j];
                        }
                        *res_slot = y[i] - yhat;
                    }
                    VceDesign::Uncentered {
                        cols: &kept_columns,
                        xtx_inv: &xtx_inv,
                    }
                };

                let q_rob = n_eff / df_resid;
                let got_rob = compute_robust_vce(
                    &design, &xtx_inv, &residuals, w_opt, is_fw, q_rob, 4, &cancel,
                )
                .expect("robust");
                let ref_rob = scalar_reference_vce(
                    &design, &residuals, w_opt, is_fw, "robust", None, n_eff, df_resid, y_scale,
                );
                assert_mat_close(
                    &got_rob,
                    &ref_rob,
                    1e-11,
                    1e-15,
                    &format!("robust rs={r_s} {w_label}"),
                );

                let (cids, _) = number_rows(&c_col, &kept_rows);
                let (got_cl, g_cl) = compute_cluster_vce(
                    &design, &xtx_inv, &residuals, w_opt, &c_col, &kept_rows, n_eff, df_resid, 4,
                    &cancel,
                )
                .expect("cluster");
                assert_eq!(g_cl, 37);
                let ref_cl = scalar_reference_vce(
                    &design,
                    &residuals,
                    w_opt,
                    is_fw,
                    "cluster",
                    Some(&cids),
                    n_eff,
                    df_resid,
                    y_scale,
                );
                assert_mat_close(
                    &got_cl,
                    &ref_cl,
                    1e-11,
                    1e-15,
                    &format!("cluster rs={r_s} {w_label}"),
                );

                let (cids_n, _) = number_rows(&c_col_eq_n, &kept_rows);
                let (got_cl_n, g_cl_n) = compute_cluster_vce(
                    &design,
                    &xtx_inv,
                    &residuals,
                    w_opt,
                    &c_col_eq_n,
                    &kept_rows,
                    n_eff,
                    df_resid,
                    4,
                    &cancel,
                )
                .expect("cluster G==N");
                assert_eq!(g_cl_n, n);
                let ref_cl_n = scalar_reference_vce(
                    &design,
                    &residuals,
                    w_opt,
                    is_fw,
                    "cluster",
                    Some(&cids_n),
                    n_eff,
                    df_resid,
                    y_scale,
                );
                assert_mat_close(
                    &got_cl_n,
                    &ref_cl_n,
                    1e-11,
                    1e-15,
                    &format!("cluster G==N rs={r_s} {w_label}"),
                );

                let got_hc2 = compute_hc23_vce(
                    &design, &xtx_inv, &residuals, w_opt, is_fw, false, y_scale, 4, &cancel,
                )
                .expect("hc2");
                let ref_hc2 = scalar_reference_vce(
                    &design, &residuals, w_opt, is_fw, "hc2", None, n_eff, df_resid, y_scale,
                );
                assert_mat_close(
                    &got_hc2,
                    &ref_hc2,
                    1e-11,
                    1e-15,
                    &format!("hc2 rs={r_s} {w_label}"),
                );

                let got_hc3 = compute_hc23_vce(
                    &design, &xtx_inv, &residuals, w_opt, is_fw, true, y_scale, 4, &cancel,
                )
                .expect("hc3");
                let ref_hc3 = scalar_reference_vce(
                    &design, &residuals, w_opt, is_fw, "hc3", None, n_eff, df_resid, y_scale,
                );
                assert_mat_close(
                    &got_hc3,
                    &ref_hc3,
                    1e-11,
                    1e-15,
                    &format!("hc3 rs={r_s} {w_label}"),
                );
            }
        }

        // Verify extreme-scale power-of-2 guard: `xb = 1e153 * x1` with `y ~ 10` does NOT overflow
        // intermediate meat `M = sum (r_i x_i)^2` in `robust` / `cluster` / `hc2` / `hc3`.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = StataSession::new(dir.path());
        s.eval(
            r#"
clear all
set obs 500
gen long g = mod(_n - 1, 25) + 1
gen double x1 = mod(_n * 73, 997) / 997.0
gen double xb = x1 * 1e153
gen double x3 = mod(_n * 137, 991) / 991.0
gen double y = 10.0 + 20.0 * x1 - 8.0 * x3 + 5.0 * sin(_n * 0.05)
"#,
        )
        .expect("extreme scale setup");
        for cmd in [
            "regress y xb x3, vce(robust)",
            "regress y xb x3, vce(cluster g)",
            "regress y xb x3, vce(hc2)",
            "regress y xb x3, vce(hc3)",
        ] {
            s.eval(cmd)
                .unwrap_or_else(|e| panic!("extreme scale failed `{cmd}`: {e}"));
            let v = s.e_returns().get_matrix("V").expect("e(V)");
            for (idx, cell) in v.values.iter().enumerate() {
                match cell {
                    MatrixCell::Finite(val) => {
                        assert!(val.is_finite(), "non-finite V[{idx}] for `{cmd}`: {val}");
                    }
                    MatrixCell::Missing(_) => panic!("missing V[{idx}] for `{cmd}`"),
                }
            }
            // Diagonal variances for `x3` and `_cons` must remain strictly positive and finite.
            if let MatrixCell::Finite(v_x3) = v.values[4] {
                assert!(
                    v_x3 > 0.0 && v_x3.is_finite(),
                    "bad V(x3,x3)={v_x3} for `{cmd}`"
                );
            }
            if let MatrixCell::Finite(v_cons) = v.values[2 * 3 + 2] {
                assert!(
                    v_cons > 0.0 && v_cons.is_finite(),
                    "bad V(_cons,_cons)={v_cons} for `{cmd}`"
                );
            }
        }
    }

    /// The first element of `B z` is about 2^-50 of its terms. Integers give the exact product.
    #[test]
    fn split_bread_keeps_the_digits_of_a_sum_that_cancels() {
        const K: usize = 70;
        let mut state = 88_172_645_463_325_252u64;
        let mut draw = |bits: u32| -> i64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> (63 - bits)) as i64 - (1i64 << bits)
        };
        let mut b = vec![0i64; K * K];
        for r in 0..K {
            for c in 0..r {
                b[r * K + c] = draw(50);
                b[c * K + r] = b[r * K + c];
            }
            b[r * K + r] = 1 << 50;
        }
        (b[K - 1], b[(K - 1) * K]) = (1 << 50, 1 << 50);
        let product = |r: usize, z: &[i64]| -> i128 {
            let terms = b[r * K..]
                .iter()
                .zip(z)
                .map(|(&b, &z)| i128::from(b) * i128::from(z));
            terms.sum()
        };
        let columns: Vec<Vec<i64>> = (0..3)
            .map(|_| {
                let mut z: Vec<i64> = (0..K).map(|_| draw(44)).collect();
                z[K - 1] = 0;
                z[K - 1] = -(product(0, &z) >> 50) as i64;
                z
            })
            .collect();
        // Columns of the bread with sizes from 1e-6 to 1e6.
        let size = |r: usize| pow2_f64(r as i32 % 41 - 20);
        let bread = Mat::from_fn(K, K, |r, c| b[r * K + c] as f64 * size(r) * size(c));
        let z = Mat::from_fn(K, 3, |r, c| columns[c][r] as f64 / size(r));
        let mut out = Mat::<f64>::zeros(K, 3);
        SplitBread::new(&bread).product(z.as_ref(), out.as_mut());
        for (c, z) in columns.iter().enumerate() {
            for r in 0..K {
                let want = product(r, z) as f64;
                let off = (out[(r, c)] / size(r) - want).abs();
                let limit = want.abs() * f64::EPSILON + 2f64.powi(-70) * 2f64.powi(50 + 51);
                assert!(
                    off <= limit,
                    "{r} {c}: {off:e} of {want:e}, limit {limit:e}"
                );
            }
            assert!((product(0, z) as f64).abs() < 2f64.powi(51));
        }
    }

    /// The fit and every variance estimator read the cells of a factor term from its list of rows and
    /// give the bits of the stored columns, without ever writing a column out.
    #[test]
    fn listed_cells_have_the_bits_of_stored_columns() {
        use crate::estimation::design_column::{CellColumn, CellRows};
        use std::sync::Arc;

        let n = crate::parallel::CHUNK_SIZE + 700;
        let mut state = 7u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let x: Vec<f64> = (0..n).map(|_| draw() * 3.0 - 1.0).collect();
        let w: Vec<f64> = (0..n).map(|_| draw() + 0.25).collect();
        let noise: Vec<f64> = (0..n).map(|_| draw() * 4.0).collect();
        let cancel = crate::session::CancelToken::new();
        let bits = |m: &Mat<f64>| -> Vec<u64> {
            (0..m.ncols())
                .flat_map(|c| m.col_as_slice(c).iter().map(|v| v.to_bits()))
                .collect()
        };
        let mut fallbacks = 0;
        for levels in [4u32, 45] {
            let of_row: Vec<u32> = (0..n)
                .map(|_| (draw() * f64::from(levels)) as u32)
                .collect();
            let y: Vec<f64> = (0..n)
                .map(|i| x[i] + f64::from(of_row[i] % 3) + noise[i])
                .collect();
            let cluster = |(i, &cell): (usize, &u32)| f64::from(cell) * 50.0 + (i % 50) as f64;
            let clusters = crate::dataset::ColumnData::from_finite_doubles(
                of_row.iter().enumerate().map(cluster),
            );
            let all_rows: Vec<usize> = (0..n).collect();
            let product = |row: usize| x[row];
            let dummies = Arc::new(CellRows::new(&of_row, levels as usize, None));
            let slopes = Arc::new(CellRows::new(&of_row, levels as usize, Some(&product)));
            // `x i.k i.k#c.x` without the first cell of each term; then the first cells as well,
            // which makes the design collinear and takes the QR fallback.
            for first in [1, 0] {
                let cells: Vec<CellColumn> = [&dummies, &slopes]
                    .into_iter()
                    .flat_map(|term| {
                        (first..levels as usize).map(|cell| CellColumn::new(term.clone(), cell))
                    })
                    .collect();
                let copies: Vec<CellColumn> = cells.clone();
                let mut listed = vec![ColumnRef::Stored(&x)];
                listed.extend(cells.iter().map(ColumnRef::from));
                let mut stored: Vec<&[f64]> = vec![&x];
                stored.extend(copies.iter().map(CellColumn::whole));
                let slots: Vec<usize> = (0..stored.len()).collect();
                for (weights, centered) in [
                    (None, true),
                    (Some(&w), true),
                    (None, false),
                    (Some(&w), false),
                ] {
                    let weights = weights.map(Vec::as_slice);
                    let screen = RegressScreen::ByClass;
                    let a = gram::solve_ols_ordered(
                        &slots, &listed, &y, weights, centered, screen, 1, &cancel,
                    )
                    .expect("listed");
                    let b = gram::solve_ols_ordered(
                        &slots, &stored, &y, weights, centered, screen, 1, &cancel,
                    )
                    .expect("stored");
                    let label = format!("{levels} levels from {first}, centered {centered}");
                    let numbers = |s: &gram::OlsPivotedSolution| {
                        format!(
                            "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {}",
                            s.kept_slots,
                            s.b,
                            s.x_means,
                            s.x_pivots,
                            s.x_shifted_means,
                            s.x_centered_sq_norms,
                            s.tss,
                            s.rss_gram,
                            s.y_mean,
                            s.used_tsqr_fallback
                        )
                    };
                    assert_eq!(numbers(&a), numbers(&b), "{label}");
                    fallbacks += usize::from(a.used_tsqr_fallback);
                    assert_eq!(bits(&a.xtx_inv), bits(&b.xtx_inv), "{label}");

                    let kept = |from: &[f64]| -> Vec<f64> {
                        a.kept_slots.iter().map(|&s| from[s]).collect()
                    };
                    let (pivots, shifted, means) = if centered {
                        (
                            kept(&a.x_pivots),
                            kept(&a.x_shifted_means),
                            kept(&a.x_means),
                        )
                    } else {
                        Default::default()
                    };
                    let k = a.kept_slots.len() + usize::from(centered);
                    let bread = Mat::<f64>::from_fn(k, k, |r, c| {
                        if r < a.kept_slots.len() && c < a.kept_slots.len() {
                            a.xtx_inv[(r, c)]
                        } else {
                            f64::from(u8::from(r == c)) / n as f64
                        }
                    });
                    let as_listed: Vec<ColumnRef<'_>> =
                        a.kept_slots.iter().map(|&s| listed[s]).collect();
                    let as_stored: Vec<ColumnRef<'_>> =
                        a.kept_slots.iter().map(|&s| stored[s].into()).collect();
                    let variances = |columns: &[ColumnRef<'_>]| -> Vec<Vec<u64>> {
                        let design = if centered {
                            VceDesign::Centered {
                                slope_cols: columns,
                                x_pivots: &pivots,
                                x_shifted: &shifted,
                                x_bar: &means,
                                s_inv: &a.xtx_inv,
                                inv_n_eff: 1.0 / n as f64,
                            }
                        } else {
                            VceDesign::Uncentered {
                                cols: columns,
                                xtx_inv: &a.xtx_inv,
                            }
                        };
                        let robust = compute_robust_vce(
                            &design, &bread, &noise, weights, false, 1.5, 1, &cancel,
                        );
                        let hc3 = compute_hc23_vce(
                            &design, &bread, &noise, weights, false, true, 5.0, 1, &cancel,
                        );
                        let cluster = compute_cluster_vce(
                            &design, &bread, &noise, weights, &clusters, &all_rows, n as f64, 1e4,
                            1, &cancel,
                        );
                        vec![
                            bits(&robust.expect("robust")),
                            bits(&hc3.expect("hc3")),
                            bits(&cluster.expect("cluster").0),
                        ]
                    };
                    assert_eq!(variances(&as_listed), variances(&as_stored), "{label}");
                }
                assert!(!cells.iter().any(CellColumn::is_written_out));
            }
        }
        assert!((1..16).contains(&fallbacks), "{fallbacks} of 16 fits by QR");
    }

    #[test]
    fn aie203_vce_cancellation_restores_prior_estimates() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = StataSession::new(dir.path());
        s.set_processors(4).expect("set processors");
        s.eval(
            r#"
clear all
set obs 200
gen int g = mod(_n - 1, 20) + 1
gen double x1 = sin(_n * 0.1)
gen double x2 = cos(_n * 0.2)
gen double y = 1.0 + 2.0 * x1 - 0.5 * x2 + 0.3 * sin(_n * 0.3)
regress y x1
"#,
        )
        .expect("setup");
        let prior_b = extract_mat_bits(&s, "b");
        for rest in [
            "y x1 x2, vce(robust)",
            "y x1 x2, vce(cluster g)",
            "y x1 x2, vce(hc2)",
            "y x1 x2, vce(hc3)",
        ] {
            s.cancel_token().cancel();
            let err = exec_regress(&mut s, rest).expect_err("cancelled regress must fail");
            assert_eq!(err.rc(), 1);
            s.cancel_token().reset();
            assert_eq!(
                extract_mat_bits(&s, "b"),
                prior_b,
                "cancelled `{rest}` must restore prior e(b)"
            );
        }
    }

    /// The short proof of full rank must agree with the sweep on both sides of its limits.
    #[test]
    fn covariance_rank_counts_the_pivots_above_the_limits() {
        let m = 40;
        // `D * (I + (c - 1) u u') * D` has one eigenvalue `c` beside ones, scaled by `D`.
        let v = |c: f64| {
            let u = 1.0 / (m as f64).sqrt();
            let scale = |i: usize| 10f64.powi(i as i32 % 9 - 4);
            Mat::<f64>::from_fn(m, m, |i, j| {
                (f64::from(u8::from(i == j)) + (c - 1.0) * u * u) * scale(i) * scale(j)
            })
        };
        for (c, rank) in [
            (1.0, m),
            (30.0, m),
            (1e-3, m),
            (1e-5, m),
            (1e-8, m),
            (1e-12, m - 1),
            (0.0, m - 1),
        ] {
            assert_eq!(covariance_rank(&v(c)), rank, "eigenvalue {c}");
        }
        let mut dropped = v(1.0);
        dropped[(3, 3)] = 0.0;
        assert_eq!(covariance_rank(&dropped), m - 1);
        // A standard error of 1e-10 does not count, one of 1e-9 does.
        let small =
            |se: f64| Mat::from_fn(2, 2, |i, j| f64::from(u8::from(i == j)) * [1.0, se * se][i]);
        assert_eq!(covariance_rank(&small(1e-10)), 1);
        assert_eq!(covariance_rank(&small(1e-9)), 2);
        // Influence statistics count both, but not a variance of zero or a nearly collinear term.
        for (v, terms) in [
            ([1.0, 0.0, 0.0, 1e-20], 2),
            ([1.0, 0.0, 0.0, 0.0], 1),
            ([0.0; 4], 0),
            ([1.0, 1.0 - 1e-9, 1.0 - 1e-9, 1.0], 2),
            ([1.0, 1.0 - 1e-11, 1.0 - 1e-11, 1.0], 1),
        ] {
            assert_eq!(terms_by_variance(&v, 2), terms, "{v:?}");
        }
        let mut broken = v(1.0);
        broken[(7, 5)] = f64::NAN;
        broken[(5, 7)] = f64::NAN;
        assert_eq!(covariance_rank(&broken), 0);
        assert_eq!(sandwich_ranks(&broken, &[0, 1]), (0, 0));

        // Slopes with little left beside each other are not tested. Beside `_cons` they are.
        let slopes: Vec<usize> = (0..m - 1).collect();
        let pair = |with: usize, share: f64| {
            Mat::from_fn(m, m, |i, j| match (i, j) {
                _ if i == j => 1.0,
                (0, j) if j == with => (1.0 - share).sqrt(),
                (i, 0) if i == with => (1.0 - share).sqrt(),
                _ => 0.0,
            })
        };
        for (with, share, ranks) in [
            (1, 1e-3, (m, m - 1)),
            (1, 1.5e-9, (m, m - 2)),
            (1, 1e-11, (m - 1, m - 2)),
            (m - 1, 1.5e-9, (m, m - 1)),
            (m - 1, 5e-10, (m - 1, m - 1)),
            (m - 1, 1e-11, (m - 1, m - 2)),
        ] {
            let found = sandwich_ranks(&pair(with, share), &slopes);
            assert_eq!(found, ranks, "{share} beside {with}");
        }
    }

    /// Where the variances are said to show the rank, the sweep must find all pivots.
    #[test]
    fn variances_show_full_rank_only_where_the_sweep_finds_it() {
        let m = 40;
        let same = |i: usize, j: usize| f64::from(u8::from(i == j));
        let scale = |i: usize| 10f64.powi(i as i32 % 5 - 2);
        // The correlations of the regressors have one eigenvalue `c` beside ones.
        for c in [30.0, 1.0, 1e-2, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9, 1e-11] {
            let square = |i: usize| (1.0 + (c - 1.0) / m as f64) * scale(i) * scale(i);
            let squares: Vec<f64> = (0..m).map(square).collect();
            let inverse = Mat::from_fn(m, m, |i, j| {
                (same(i, j) + (1.0 / c - 1.0) / m as f64) / (scale(i) * scale(j))
            });
            for variance in [1.0, 1e-9, 1e-12, 1e-15, 1e-18, 1e-21, 0.0] {
                let v = Mat::from_fn(m, m, |i, j| variance * inverse[(i, j)]);
                let shown = variances_show_full_rank(&v, &inverse, &squares);
                if shown {
                    let cells: Vec<f64> = (0..m * m).map(|at| v[(at / m, at % m)]).collect();
                    assert_eq!(sym_invsym_pivoted(&cells, m).1, m, "{c} {variance}");
                }
                assert!(shown || c < 1e-4 || variance < 1e-13, "{c} {variance}");
                assert!(!shown || c > 1e-7 && variance > 1e-15, "{c} {variance}");
            }
        }
        let one = Mat::from_fn(1, 1, |_, _| 1.0);
        assert!(variances_show_full_rank(&one, &one, &[1.0]));
        for squares in [&[][..], &[0.0], &[f64::NAN]] {
            assert!(!variances_show_full_rank(&one, &one, squares));
        }
        for variance in [f64::INFINITY, f64::NAN] {
            let v = Mat::from_fn(1, 1, |_, _| variance);
            assert!(!variances_show_full_rank(&v, &one, &[1.0]));
            assert_eq!(covariance_rank(&v), 0);
        }
    }

    #[test]
    fn embedding_gives_both_halves_the_mean() {
        let (k, n) = (70, 90);
        let at: Vec<usize> = (0..k).map(|j| j + j / 4).collect();
        let v = Mat::from_fn(k, k, |r, c| ((r * 37 + c * 11) % 101) as f64 / 7.0);
        let full = embed_symmetric(&v, 0.3, &at, n);
        for (r, c) in (0..n).flat_map(|r| (0..n).map(move |c| (r, c))) {
            let place = |of: usize| at.iter().position(|&a| a == of);
            let expected = match (place(r), place(c)) {
                (Some(r), Some(c)) if r == c => 0.3 * v[(r, c)],
                (Some(r), Some(c)) => 0.5 * (0.3 * v[(r, c)] + 0.3 * v[(c, r)]),
                _ => 0.0,
            };
            assert_eq!(full[r * n + c].to_bits(), expected.to_bits(), "{r} {c}");
        }
    }

    #[test]
    fn the_wald_test_without_pivots_is_the_one_with_pivots() {
        let m = 60;
        let u = |i: usize| ((i * i) as f64).sin();
        for ridge in [1.0, 1e-2, 1e-4] {
            let v = Mat::from_fn(m, m, |i, j| {
                let own = if i == j {
                    ridge * (1.0 + i as f64)
                } else {
                    0.0
                };
                own + u(i) * u(j) + (u(i + 90) * u(j + 90)) / 3.0
            });
            let b: Vec<f64> = (0..m).map(|i| (i as f64).cos()).collect();
            let test: Vec<usize> = (0..m).filter(|i| i % 7 != 3).collect();
            let [with, without] = [WaldSolver::FullPivots, WaldSolver::Cholesky]
                .map(|solver| wald_f(&b, &v, &test, solver).expect("full rank"));
            assert!((with / without - 1.0).abs() < 1e-11, "{with} {without}");
        }
    }

    #[test]
    fn aie203_near_collinear_rank_psd_and_nan_leverage() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = StataSession::new(dir.path());
        s.set_processors(4).expect("set processors");

        // 1. Cubic year trend with G=3 clusters: rank(V) <= G-1 = 2, df_m = 1, e(F) missing.
        s.eval(
            r#"
clear all
set obs 600
gen int g = ceil(_n/200)
gen double yr = 1970 + mod(_n*37, 51)
gen double yr2 = yr^2
gen double yr3 = yr^3
gen double y2 = 0.02*(yr-1990) + sin(_n*78.233) + 0.4*cos(_n*3.7)
regress y2 yr yr2 yr3, vce(cluster g)
"#,
        )
        .expect("cubic cluster g=3");
        assert_eq!(
            s.e_returns().get_scalar("rank"),
            Some(&StataScalar::Float(2.0))
        );
        assert_eq!(
            s.e_returns().get_scalar("df_m"),
            Some(&StataScalar::Float(1.0))
        );
        assert!(
            matches!(
                s.e_returns().get_scalar("F"),
                None | Some(StataScalar::Missing(_))
            ),
            "cubic cluster G=3 must post missing e(F), got {:?}",
            s.e_returns().get_scalar("F")
        );

        // 2. Same cubic trend + lpop/lgdp with G=3 clusters: still rank <= 2 and missing e(F) (never negative).
        s.eval(
            r#"
gen double pop = 1000 + mod(_n*97, 9000)
gen double gdp = 50000 + mod(_n*131, 450000)
gen double lpop = round(ln(pop), 0.0001)
gen double lgdp = round(ln(gdp), 0.0001)
gen double lpc = round(ln(gdp / pop), 0.0001)
regress y2 yr yr2 yr3 lpop lgdp, vce(cluster g)
"#,
        )
        .expect("cubic+logs cluster g=3");
        assert_eq!(
            s.e_returns().get_scalar("rank"),
            Some(&StataScalar::Float(2.0))
        );
        assert!(
            matches!(
                s.e_returns().get_scalar("F"),
                None | Some(StataScalar::Missing(_))
            ),
            "cubic+logs cluster G=3 must post missing e(F), got {:?}",
            s.e_returns().get_scalar("F")
        );

        // 3. Near-collinear 4-decimal logs (`lpc ≈ lgdp - lpop`) under vce(robust) and vce(cluster).
        s.eval(
            r#"
gen int g60 = ceil(_n/10)
gen double y_log = 1.0 + 0.5*lpop + 0.8*lgdp + sin(_n*0.37)
regress y_log lpop lgdp lpc, vce(robust)
"#,
        )
        .expect("4-dec logs robust");
        assert_eq!(
            s.e_returns().get_scalar("rank"),
            Some(&StataScalar::Float(3.0))
        );
        assert_eq!(
            s.e_returns().get_scalar("df_m"),
            Some(&StataScalar::Float(2.0))
        );
        assert!(
            matches!(
                s.e_returns().get_scalar("F"),
                None | Some(StataScalar::Missing(_))
            ),
            "4-dec logs robust must post missing e(F), got {:?}",
            s.e_returns().get_scalar("F")
        );

        s.eval("regress y_log lpop lgdp lpc, vce(cluster g60)")
            .expect("4-dec logs cluster");
        assert!(
            matches!(
                s.e_returns().get_scalar("F"),
                None | Some(StataScalar::Missing(_))
            ),
            "4-dec logs cluster must post missing e(F), got {:?}",
            s.e_returns().get_scalar("F")
        );

        // 4. noconstant with explicit constant column `one` and G=4 clusters: rank <= 3, missing e(F).
        s.eval(
            r#"
clear all
set obs 600
gen int g = ceil(_n/150)
gen double yr = 1970 + mod(_n*37, 51)
gen double yr2 = yr^2
gen double z = sin(_n*0.13)
gen double w = cos(_n*0.17)
gen double one = 1.0
gen double y = 1.0 + 0.02*(yr-1990) + 0.3*z - 0.2*w + sin(_n*78.233)
regress y yr yr2 z w one, noconstant vce(cluster g)
"#,
        )
        .expect("nocons g=4 cluster");
        assert!(
            matches!(s.e_returns().get_scalar("rank"), Some(StataScalar::Float(r)) if *r <= 3.0),
            "nocons G=4 with explicit `one` must have rank <= 3, got {:?}",
            s.e_returns().get_scalar("rank")
        );
        assert!(
            matches!(
                s.e_returns().get_scalar("F"),
                None | Some(StataScalar::Missing(_))
            ),
            "nocons G=4 must post missing e(F), got {:?}",
            s.e_returns().get_scalar("F")
        );

        // 5. NaN leverage in HC2/HC3 (`x0 ~ 1e-156` with a zero row giving `0 * inf = NaN`)
        // must propagate missing rather than silently zeroing out all entries of `e(V)`.
        s.eval(
            r#"
clear all
set obs 200
gen double x0 = cos(_n*2.1)*1e-156
replace x0 = 0 in 1
gen double x1 = sin(_n*1.3)
gen double y = 1.0 + 2.0*x1 + 0.5*cos(_n*0.7)
regress y x0 x1, vce(hc2) noconstant
"#,
        )
        .expect("hc2 nan leverage");
        let v_hc2 = s.e_returns().get_matrix("V").expect("e(V)");
        assert!(
            v_hc2
                .values
                .iter()
                .all(|cell| matches!(cell, MatrixCell::Missing(_))),
            "HC2 with NaN leverage must propagate missing into e(V) matching base, got {:?}",
            v_hc2.values
        );

        // 6. Mixed extreme scales (`1e150`, `1e-150`, `y ~ 1e100`) stay finite and match base scaling.
        s.eval(
            r#"
clear all
set obs 400
gen int g = mod(_n - 1, 20) + 1
gen double x_hi = sin(_n * 0.11) * 1e150
gen double x_lo = cos(_n * 0.17) * 1e-150
gen double y = (1.0 + 2.0 * sin(_n * 0.11) - 0.7 * cos(_n * 0.17) + 0.4 * sin(_n * 0.29)) * 1e100
"#,
        )
        .expect("mixed extreme scales setup");
        for cmd in [
            "regress y x_hi x_lo, vce(robust)",
            "regress y x_hi x_lo, vce(cluster g)",
        ] {
            s.eval(cmd).expect("mixed scale regress");
            let v = s.e_returns().get_matrix("V").expect("e(V)");
            // V(x_hi, x_hi) ~ (1e100 / 1e150)^2 = 1e-100, V(_cons, _cons) ~ 1e200: both strictly positive & finite.
            assert!(
                matches!(v.values[0], MatrixCell::Finite(val) if val > 0.0 && val.is_finite()),
                "V(x_hi,x_hi) should be positive finite for `{cmd}`: {:?}",
                v.values[0]
            );
            assert!(
                matches!(v.values[8], MatrixCell::Finite(val) if val > 0.0 && val.is_finite()),
                "V(_cons,_cons) should be positive finite for `{cmd}`: {:?}",
                v.values[8]
            );
        }
    }
}
