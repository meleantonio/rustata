//! Shared machinery for the v2 estimators (`ologit` / `oprobit` / `mlogit`,
//! `poisson` / `glm`, `ivregress`, `newey`, `stcox`): option and `vce()` parsing, model-data
//! construction (weights, `if`/`in`, factor variables, time-series operators, listwise
//! deletion), collinearity screening, Newton–Raphson maximisation with Stata `ml` step rules,
//! sandwich (robust / cluster) variances, Wald tests, dense symmetric linear algebra, and
//! `e()` result assembly helpers.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use fixreg_core::sweeps::{Leaves, Order, Sweep, Waiting};
use rustata_mata::opt_core::sweep_all_by_rows;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::commands::extract_if_in;
use crate::dataset::StataNum;
use crate::dataset::ts_ops::{is_ts_column_name, materialize_ts_columns};
use crate::estimation::design_rows::DesignRows;
use crate::estimation::factor::{
    ExpandedDesignMatrix, FittedColumnSpec, FittedComponent, ParsedTermList, expand_design_matrix,
    expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_vec;
use crate::estimation::glm_count::parse_stata_float;
use crate::estimation::gram::clear_upper_avx_state;
use crate::estimation::group_numbers::{number_groups, number_texts};
use crate::estimation::ols_direct::cluster_hc::ClusterHc;
use crate::estimation::product_factor::{
    Decisions, Drift, MIN_LISTED, SparseInverse, doubt, has_used_blocks, note_variance_rounding,
    reject_blocks, settled, small_model, stands_in, variance_rounding,
};
use crate::estimation::result::FeKeyAtom;
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::estimation::selection_multi::MlTolerances;
use crate::estimation::xtreg::{narrow_factor, rank_of_few_eigenvalues};
use crate::session::{
    CancelToken, MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

// ---------------------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------------------

/// Whether the lower-cased option name `lower` abbreviates `full` with at least `min` letters.
#[must_use]
pub(crate) fn abbrev(lower: &str, full: &str, min: usize) -> bool {
    lower.len() >= min && full.starts_with(lower)
}

/// Parsed `vce()` / shorthand variance request.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) enum VceSpec {
    #[default]
    Oim,
    Eim,
    Opg,
    Robust,
    Cluster(String),
    Unadjusted,
    /// `vce(hac kernel [#])`: kernel name (lower-cased, canonical) and optional lag count.
    Hac {
        kernel: String,
        lags: Option<usize>,
    },
}

impl VceSpec {
    /// Canonical Stata `e(vce)`.
    #[must_use]
    pub(crate) fn stata_name(&self) -> &'static str {
        match self {
            Self::Oim => "oim",
            Self::Eim => "eim",
            Self::Opg => "opg",
            Self::Robust => "robust",
            Self::Cluster(_) => "cluster",
            Self::Unadjusted => "unadjusted",
            Self::Hac { .. } => "hac",
        }
    }
}

/// Parse a `vce(...)` argument. Valid Stata variance types this engine does not implement
/// (`bootstrap`, `jackknife`, multiway clusters) are `_rc = 199`; unknown types are `_rc = 198`.
pub(crate) fn parse_vce(arg: &str) -> Result<VceSpec, SessionError> {
    let tokens: Vec<&str> = arg
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect();
    let Some(first) = tokens.first() else {
        return Err(SessionError::syntax("vce() requires a variance type"));
    };
    let kind = first.to_ascii_lowercase();
    let rest = &tokens[1..];
    if kind == "oim" && rest.is_empty() {
        return Ok(VceSpec::Oim);
    }
    if kind == "eim" && rest.is_empty() {
        return Ok(VceSpec::Eim);
    }
    if kind == "opg" && rest.is_empty() {
        return Ok(VceSpec::Opg);
    }
    if abbrev(&kind, "robust", 1) && rest.is_empty() {
        return Ok(VceSpec::Robust);
    }
    if abbrev(&kind, "unadjusted", 2) && rest.is_empty() {
        return Ok(VceSpec::Unadjusted);
    }
    if abbrev(&kind, "cluster", 2) {
        return match rest {
            [var] => Ok(VceSpec::Cluster((*var).to_string())),
            [] => Err(SessionError::syntax("vce(cluster) requires a variable")),
            _ => Err(SessionError::not_implemented(
                "multiway vce(cluster ...) is not implemented for this estimator",
            )),
        };
    }
    if kind == "hac" {
        let Some(kraw) = rest.first() else {
            return Err(SessionError::syntax("vce(hac) requires a kernel"));
        };
        let k = kraw.to_ascii_lowercase();
        let kernel = if abbrev(&k, "bartlett", 3) || abbrev(&k, "nwest", 2) {
            "bartlett"
        } else if abbrev(&k, "parzen", 3) || abbrev(&k, "gallant", 3) {
            "parzen"
        } else if abbrev(&k, "quadraticspectral", 4) || abbrev(&k, "andrews", 3) {
            return Err(SessionError::not_implemented(
                "vce(hac quadraticspectral) is not implemented",
            ));
        } else {
            return Err(SessionError::syntax(format!("vce(hac {kraw}) invalid")));
        };
        let lags = match rest.get(1) {
            None => None,
            Some(raw) if raw.eq_ignore_ascii_case("opt") => {
                return Err(SessionError::not_implemented(
                    "vce(hac ..., opt) automatic lag selection is not implemented",
                ));
            }
            Some(raw) => {
                let v: f64 = raw
                    .parse()
                    .map_err(|_| SessionError::syntax(format!("vce(hac) lag {raw} invalid")))?;
                if v < 0.0 || v.fract() != 0.0 {
                    return Err(SessionError::syntax(format!("vce(hac) lag {raw} invalid")));
                }
                Some(v as usize)
            }
        };
        return Ok(VceSpec::Hac {
            kernel: kernel.to_string(),
            lags,
        });
    }
    if abbrev(&kind, "bootstrap", 4) || abbrev(&kind, "jackknife", 4) {
        return Err(SessionError::not_implemented(format!(
            "vce({kind}) is not implemented"
        )));
    }
    Err(SessionError::runtime(198, format!("vce({arg}) invalid")))
}

/// Parse `iterate(#)`.
pub(crate) fn parse_iterate(arg: Option<&str>) -> Result<usize, SessionError> {
    let raw = arg.unwrap_or("").trim();
    let v: f64 = raw
        .parse()
        .map_err(|_| SessionError::syntax(format!("iterate({raw}) invalid")))?;
    if v < 0.0 || v.fract() != 0.0 {
        return Err(SessionError::syntax(format!("iterate({raw}) invalid")));
    }
    Ok(v as usize)
}

/// The `technique()` option. Every fit uses Newton's method, so the list only sets the default
/// variance: Stata uses the outer product of the gradients when `bhhh` is the only method.
#[derive(Default)]
pub(crate) struct Technique {
    list: Option<String>,
    only_bhhh: bool,
}

impl Technique {
    pub(crate) fn set(&mut self, arg: Option<&str>) -> Result<(), SessionError> {
        let list = arg
            .ok_or_else(|| SessionError::runtime(198, "option technique not allowed"))?
            .trim()
            .to_ascii_lowercase();
        if self.list.is_some() {
            return Err(SessionError::runtime(
                198,
                "option technique() may not be specified more than once",
            ));
        }
        let invalid = |rc| SessionError::runtime(rc, format!("technique({list}) invalid"));
        let mut methods = Vec::new();
        let mut iterations = 0.0;
        let mut expect_method = true;
        for token in list.split_whitespace() {
            if matches!(token, "nr" | "bfgs" | "dfp" | "bhhh") {
                methods.push(token);
                expect_method = false;
                continue;
            }
            let number = parse_stata_float(token).ok_or_else(|| invalid(198))?;
            if expect_method || number.fract() != 0.0 {
                return Err(invalid(7));
            }
            if number < 0.0 {
                return Err(invalid(125));
            }
            iterations = number;
            expect_method = true;
        }
        self.only_bhhh = methods == ["bhhh"] && iterations == 0.0;
        self.list = Some(list);
        Ok(())
    }

    /// Panel likelihoods have no score for each observation, so Stata refuses `bhhh`.
    pub(crate) fn refuse_bhhh(&self) -> Result<(), SessionError> {
        if self.name().contains("bhhh") {
            let rc = if self.only_bhhh { 111 } else { 198 };
            return Err(SessionError::runtime(rc, "technique(bhhh) not allowed"));
        }
        Ok(())
    }

    pub(crate) fn vce(
        &self,
        explicit: Option<VceSpec>,
        weight_kind: Option<WeightKind>,
    ) -> Option<VceSpec> {
        let opg = self.only_bhhh && weight_kind != Some(WeightKind::Probability);
        explicit.or(opg.then_some(VceSpec::Opg))
    }

    /// The text of `e(technique)`.
    pub(crate) fn name(&self) -> &str {
        self.list
            .as_deref()
            .filter(|l| !l.is_empty())
            .unwrap_or("nr")
    }
}

/// Display-only / maximisation options every ML estimator accepts and ignores.
#[must_use]
pub(crate) fn is_ignorable_ml_option(lower: &str) -> bool {
    matches!(
        lower,
        "nolo"
            | "nolog"
            | "lo"
            | "log"
            | "nolrtest"
            | "nodots"
            | "trace"
            | "gradient"
            | "showstep"
            | "hessian"
            | "showtolerance"
            | "difficult"
    ) || abbrev(lower, "noheader", 5)
        // `base` alone may be the `base()` of `mlogit`.
        || (lower != "base" && crate::estimation::result::is_table_option(lower, false))
        || lower.starts_with("cformat")
        || lower.starts_with("pformat")
        || lower.starts_with("sformat")
        || lower.starts_with("fvwrap")
        || lower.starts_with("fvwrapon")
        || abbrev(lower, "ltolerance", 4)
        || abbrev(lower, "tolerance", 3)
        || abbrev(lower, "nrtolerance", 5)
        || abbrev(lower, "technique", 4)
}

// ---------------------------------------------------------------------------------------------
// Model data
// ---------------------------------------------------------------------------------------------

/// Estimation data shared by the v2 estimators.
pub(crate) struct ModelData {
    pub depvar: String,
    pub sample: SampleIndexMap,
    pub expanded: ExpandedDesignMatrix,
    pub parsed_rhs: ParsedTermList,
    /// Outcome on the kept rows.
    pub y: Vec<f64>,
    /// Raw weights on the kept rows (`1.0` without weights).
    pub w: Vec<f64>,
    pub weight: Option<WeightSpec>,
}

/// What [`build_model_data`] needs to know about the command.
pub(crate) struct ModelDataSpec<'a> {
    /// Equation name of the regressor stripes (`depvar` when `true`, empty otherwise).
    pub eq_is_depvar: bool,
    pub include_constant: bool,
    /// Additional numeric variables that must be non-missing (offset, exposure, ...).
    pub extra_numeric: &'a [String],
    /// Additional variables of any type that must be non-missing (cluster, strata, ...).
    pub extra_any: &'a [String],
    /// Allowed weight kinds (others are `_rc = 101`).
    pub allowed_weights: &'a [WeightKind],
    /// Weight kinds Stata accepts but this engine does not (`_rc = 199`).
    pub deferred_weights: &'a [WeightKind],
    /// Whether the command has a dependent variable at all.
    pub has_depvar: bool,
}

/// Parse `depvar [indepvars] [if] [in] [weight]`, build the listwise-deleted estimation sample
/// and the factor-variable design.
pub(crate) fn build_model_data(
    session: &mut StataSession,
    main_raw: &str,
    spec: &ModelDataSpec<'_>,
) -> Result<ModelData, SessionError> {
    let default_weight = spec
        .allowed_weights
        .first()
        .copied()
        .unwrap_or(WeightKind::Analytic);
    let (body, weight) = extract_weight_clause_with_default(main_raw, default_weight)?;
    if let Some(w) = &weight {
        if spec.deferred_weights.contains(&w.kind) {
            return Err(SessionError::not_implemented(format!(
                "{} not implemented for this estimator",
                w.kind.stata_name()
            )));
        }
        if !spec.allowed_weights.contains(&w.kind) {
            return Err(SessionError::runtime(
                101,
                format!("{} not allowed", w.kind.stata_name()),
            ));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let varlist = varlist_raw.trim();
    let (depvar, rhs_raw) = if spec.has_depvar {
        if varlist.is_empty() {
            return Err(SessionError::runtime(100, "varlist required"));
        }
        let (dep_raw, rhs) = crate::estimation::factor::split_first_var_token(varlist)?;
        let dep_raw = if dep_raw.contains(['*', '?', '~']) {
            let expanded = expand_plain_wildcards(session.dataset(), &dep_raw)?;
            expanded
                .split_whitespace()
                .next()
                .unwrap_or(&dep_raw)
                .to_string()
        } else {
            dep_raw
        };
        let depvar =
            crate::estimation::factor::strip_depvar_continuous_ops(session.dataset(), &dep_raw)?;
        if !is_ts_column_name(&depvar) {
            // Resolve an unambiguous abbreviation of the dependent variable.
            let resolved = crate::commands::resolve_varlist(session.dataset(), &depvar, false)
                .ok()
                .and_then(|v| v.into_iter().next());
            (resolved.unwrap_or(depvar), rhs.to_string())
        } else {
            (depvar, rhs.to_string())
        }
    } else {
        (String::new(), varlist.to_string())
    };
    let rhs_expanded = expand_plain_wildcards(session.dataset(), &rhs_raw)?;
    let parsed_rhs = parse_factor_varlist(&rhs_expanded)?;
    let mut ts_terms = Vec::new();
    if spec.has_depvar {
        ts_terms.push(depvar.clone());
    }
    ts_terms.extend(parsed_rhs.referenced_variables());
    materialize_ts_columns(session, &ts_terms)?;

    let mut required_numeric_vars = Vec::new();
    if spec.has_depvar {
        required_numeric_vars.push(depvar.clone());
    }
    required_numeric_vars.extend(parsed_rhs.referenced_variables());
    required_numeric_vars.extend(spec.extra_numeric.iter().cloned());
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars,
            required_any_type_vars: spec.extra_any.to_vec(),
            weight: weight.clone(),
        },
    )?;
    if sample.n_kept() == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let eq = if spec.eq_is_depvar {
        depvar.as_str()
    } else {
        ""
    };
    let expanded = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_rhs,
        eq,
        spec.include_constant,
    )?;
    let y = if spec.has_depvar {
        extract_numeric_vec(session.dataset(), &depvar, sample.kept_rows())?
    } else {
        vec![0.0; sample.n_kept()]
    };
    let w = sample
        .weights()
        .map_or_else(|| vec![1.0; sample.n_kept()], <[f64]>::to_vec);
    Ok(ModelData {
        depvar,
        sample,
        expanded,
        parsed_rhs,
        y,
        w,
        weight,
    })
}

/// Numeric values of `var` on the kept rows.
pub(crate) fn kept_values(
    session: &StataSession,
    var: &str,
    sample: &SampleIndexMap,
) -> Result<Vec<f64>, SessionError> {
    extract_numeric_vec(session.dataset(), var, sample.kept_rows())
}

/// Relative tolerance of Stata's pre-estimation collinearity screen (black-box StataNow/SE 19.5,
/// `poisson`, `glm`, `logit`, `probit`, `ologit`, `mlogit`, `stcox`, `newey`): a regressor is
/// omitted once its squared residual on the constant and the earlier kept regressors is at most
/// `1e-9` of its own raw sum of squares. With `x = c + _n` (`_N = 200`) the boundary sits
/// between `SSdev / SSraw = 0.99e-9` (omitted) and `1.01e-9` (kept): `1e5 + _n` is kept and
/// `1e7 + _n` is omitted. The ratio is invariant to the units of each regressor.
pub(crate) const COLLINEAR_TOL: f64 = 1e-9;

/// The place of a column in Stata's screen for collinear terms when any term has a factor.
///
/// Black-box (StataNow/SE 19.5, all estimators): the variables come first, then the interactions
/// without a factor, and then the others by their number of factors, where all that is continuous
/// counts as one. Ties stay in list order. So `i.f##i.g did` omits a cell and not `did`.
pub(crate) fn screen_class(column: &FittedColumnSpec) -> usize {
    let is_factor = |c: &FittedComponent| matches!(c, FittedComponent::FactorLevel { .. });
    screen_place(column.components.iter().map(is_factor))
}

/// [`screen_class`] of a term, told for each of its variables whether it is a factor.
pub(crate) fn screen_place(is_factor: impl ExactSizeIterator<Item = bool>) -> usize {
    let all = is_factor.len();
    match is_factor.filter(|is| *is).count() {
        _ if all < 2 => 0,
        0 => 1,
        factors => factors + usize::from(factors < all),
    }
}

/// Sequential collinearity screen, in the order of [`screen_class`], on the rows `rows` of the design:
/// the constant column (when present) and, with `implicit_constant`, an implicit intercept
/// enter the basis first; any later column whose weighted squared residual norm is at most
/// [`COLLINEAR_TOL`] of its own squared norm is marked omitted. Returns the kept active
/// columns in stripe order.
pub(crate) fn screen_collinear(
    expanded: &mut ExpandedDesignMatrix,
    rows: &[usize],
    w: &[f64],
    implicit_constant: bool,
) -> Vec<usize> {
    screen_collinear_with_threads(expanded, rows, w, implicit_constant, 1)
}

pub(crate) fn screen_collinear_with_threads(
    expanded: &mut ExpandedDesignMatrix,
    rows: &[usize],
    w: &[f64],
    implicit_constant: bool,
    threads: usize,
) -> Vec<usize> {
    let cons_idx = expanded
        .spec
        .include_constant
        .then(|| expanded.spec.n_cols() - 1);
    let mut non_cons_order: Vec<usize> = expanded
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|&i| Some(i) != cons_idx)
        .collect();
    non_cons_order.sort_by_key(|&c| screen_class(&expanded.spec.columns[c]));
    let has_constant = cons_idx.is_some() || implicit_constant;
    let x_cols: Vec<&[f64]> = non_cons_order
        .iter()
        .map(|&c| expanded.full_columns[c].as_slice())
        .collect();
    let identity_rows =
        rows.len() == expanded.n_rows && rows.iter().enumerate().all(|(k, &i)| k == i);
    let all_unit_w = if identity_rows {
        w.iter().all(|&wi| wi == 1.0)
    } else {
        rows.iter().all(|&i| w[i] == 1.0)
    };
    let cancel = CancelToken::new();
    let screened = crate::estimation::gram::screen_collinear_sequential(
        &x_cols,
        rows.len(),
        (!identity_rows).then_some(rows),
        (!all_unit_w).then_some(w),
        has_constant,
        false,
        COLLINEAR_TOL,
        threads,
        &cancel,
    )
    .expect("uncancellable collinearity screen");

    let mut kept_set = vec![false; non_cons_order.len()];
    for slot in screened.kept_slots {
        kept_set[slot] = true;
    }
    let mut kept: Vec<usize> = Vec::with_capacity(non_cons_order.len() + 1);
    if let Some(c) = cons_idx
        && screened.keep_constant
    {
        kept.push(c);
    }
    for (slot, &c) in non_cons_order.iter().enumerate() {
        if kept_set[slot] {
            kept.push(c);
        } else {
            expanded.spec.mark_collinear_omitted(c);
        }
    }
    expanded
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|c| kept.contains(c))
        .collect()
}

/// Row-major `n x p` regressor block of `cols` on `rows`.
#[must_use]
pub(crate) fn gather_x(
    expanded: &ExpandedDesignMatrix,
    rows: &[usize],
    cols: &[usize],
) -> Vec<f64> {
    // A few rows at a time, one column after the other: with hundreds of columns, a row alone would
    // read from hundreds of places in memory.
    const ROWS: usize = 16;
    let mut x = vec![0.0; rows.len() * cols.len()];
    let blocks = x.chunks_mut((ROWS * cols.len()).max(1));
    for (x, rows) in blocks.zip(rows.chunks(ROWS)) {
        for (k, &c) in cols.iter().enumerate() {
            let column = &expanded.full_columns[c];
            for (x, &i) in x[k..].iter_mut().step_by(cols.len()).zip(rows) {
                *x = column[i];
            }
        }
    }
    x
}

/// The values of `groups` in the order of their keys. Whoever adds them up needs this: the order of
/// a `HashMap` is another one in every run, and so would be the last digit of the sum. Black-box
/// (StataNow/SE 19.5; `_robust`, `ranktest`, `ivreg2`): Stata adds groups in the order of their keys
/// too, wherever their rows lie. Sorting the finished groups is cheaper than a `BTreeMap`.
pub(crate) fn in_key_order<K: Ord, V>(groups: HashMap<K, V>) -> impl Iterator<Item = V> {
    let mut groups: Vec<(K, V)> = groups.into_iter().collect();
    groups.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    groups.into_iter().map(|(_, value)| value)
}

/// The groups of equal numbers, counted by first appearance, and how many there are. `None` unless
/// all are whole numbers that lie close together: a table then finds the group of a row faster than
/// a map with one key per group.
pub(crate) fn whole_number_groups(numbers: &[f64]) -> Option<(Vec<usize>, usize)> {
    let low = numbers.iter().copied().fold(f64::INFINITY, f64::min);
    let high = numbers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if high - low > numbers.len() as f64 || numbers.iter().any(|v| v.fract() != 0.0) {
        return None;
    }
    // The group plus one, 0 for a number that has not appeared yet.
    let mut table = vec![0usize; (high - low) as usize + 1];
    let mut count = 0;
    let groups = numbers.iter().map(|v| {
        let group = &mut table[(v - low) as usize];
        if *group == 0 {
            count += 1;
            *group = count;
        }
        *group - 1
    });
    Some((groups.collect(), count))
}

/// Cluster group index per solver observation (`rows` index the kept sample), and the group
/// count.
pub(crate) fn cluster_groups(
    session: &StataSession,
    var: &str,
    sample: &SampleIndexMap,
    rows: &[usize],
) -> Result<(Vec<usize>, usize), SessionError> {
    let col = session
        .dataset()
        .variable(var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
    let kept = sample.kept_rows();
    let data = col.data();
    if data.is_numeric() {
        let numbers = rows.iter().map(|&i| match data.get_num(kept[i]) {
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        });
        let numbers: Option<Vec<f64>> = numbers.collect();
        if let Some(numbers) = numbers {
            let (groups, first) = number_groups(&numbers);
            return Ok((groups, first.len()));
        }
    } else if rows.iter().all(|&i| kept[i] < data.len()) {
        let bytes = |&i: &usize| data.str_bytes_at(kept[i]).unwrap_or_default();
        if let Some(groups) = number_texts(rows.iter().map(bytes)) {
            return Ok(groups);
        }
    }
    let mut map: BTreeMap<FeKeyAtom, usize> = BTreeMap::new();
    let mut ids = Vec::with_capacity(rows.len());
    for &i in rows {
        let val = col
            .data()
            .get(kept[i])
            .ok_or_else(|| SessionError::runtime(459, "cluster variable row out of range"))?;
        let key = FeKeyAtom::from_stata_value(&val).unwrap_or(FeKeyAtom::Str(String::new()));
        let next = map.len();
        ids.push(*map.entry(key).or_insert(next));
    }
    Ok((ids, map.len()))
}

// ---------------------------------------------------------------------------------------------
// Dense linear algebra (row-major)
// ---------------------------------------------------------------------------------------------

/// `A^{-1}` for a square `n x n` matrix by Gauss–Jordan with partial pivoting (`None` when
/// numerically singular).
#[must_use]
pub(crate) fn invert(a: &[f64], n: usize) -> Option<Vec<f64>> {
    // Small matrices do not repay the bookkeeping of a block.
    if n < 64 {
        gauss_jordan::<1>(a, n)
    } else {
        Arch::new().dispatch(BlockInverse { a, n })
    }
}

struct BlockInverse<'a> {
    a: &'a [f64],
    n: usize,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for BlockInverse<'_> {
    type Output = Option<Vec<f64>>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Self::Output {
        if self.n >= MANY_PIVOTS && !stands_in() {
            gauss_jordan_waiting::<64>(self.a, self.n)
        } else {
            gauss_jordan::<4>(self.a, self.n)
        }
    }
}

/// [`invert`], one pass over the matrix for `B` pivots.
///
/// Every cell takes the same operations in the same order for every `B`: they decide the last bits.
#[inline(always)]
fn gauss_jordan<const B: usize>(a: &[f64], n: usize) -> Option<Vec<f64>> {
    // The pivots so far turned the columns left of `col` into columns of the inverse; the others
    // are what is left of `a`.
    let mut m = a.to_vec();
    // Column `c` of `m` becomes column `order[c]` of the inverse.
    let mut order: Vec<usize> = (0..n).collect();
    // The columns of the inverse to come are still columns of the identity, but the pivots so far
    // can have turned the zeros of a row into -0.0.
    let mut zeros = vec![0.0; n];
    let scale = (0..n)
        .map(|i| m[i * n + i].abs())
        .fold(0.0f64, f64::max)
        .max(f64::MIN_POSITIVE);
    // Outside the columns `start..end`, row `r` still lacks `-= factors[r][k] * pivots[k]`.
    let mut pivots = vec![0.0; B * n];
    let mut factors = vec![[0.0; B]; n];
    for start in (0..n).step_by(B) {
        let end = (start + B).min(n);
        for col in start..end {
            let pivot = (col..n).max_by(|&x, &y| {
                m[x * n + col]
                    .abs()
                    .partial_cmp(&m[y * n + col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })?;
            if m[pivot * n + col].abs() <= 1e-14 * scale || !m[pivot * n + col].is_finite() {
                return None;
            }
            if pivot != col {
                for j in 0..n {
                    m.swap(pivot * n + j, col * n + j);
                }
                order.swap(pivot, col);
                zeros.swap(pivot, col);
                factors.swap(pivot, col);
            }
            let row = &mut m[col * n..][..n];
            subtract_pivots(row, &factors[col], &pivots, start..end);
            factors[col] = [0.0; B];
            let pv = std::mem::replace(&mut row[col], 1.0);
            zeros[col] /= pv;
            let zero = zeros[col];
            let k = col - start;
            let pivot_row = &mut pivots[k * n..][..n];
            for (dst, src) in pivot_row.iter_mut().zip(row) {
                *src /= pv;
                *dst = *src;
            }
            for (r, row) in m.chunks_exact_mut(n).enumerate() {
                if r == col {
                    continue;
                }
                let f = std::mem::replace(&mut row[col], zeros[r]);
                if f != 0.0 {
                    zeros[r] -= f * zero;
                    factors[r][k] = f;
                    for (dst, &v) in row[start..end].iter_mut().zip(&pivot_row[start..end]) {
                        *dst -= f * v;
                    }
                }
            }
        }
        for (row, factors) in m.chunks_exact_mut(n).zip(&mut factors) {
            subtract_pivots(row, factors, &pivots, start..end);
            *factors = [0.0; B];
        }
    }
    let mut unordered = vec![0.0; n];
    for r in 0..n {
        let row = &mut m[r * n..][..n];
        unordered.copy_from_slice(row);
        for (&c, &v) in order.iter().zip(&unordered) {
            row[c] = v;
        }
    }
    Some(m)
}

/// [`gauss_jordan`] for a matrix that does not fit the cache: `B` pivots wait, and one pass over the
/// matrix takes them out. There have to be at least `8 B` columns.
#[inline(always)]
fn gauss_jordan_waiting<const B: usize>(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    // Row `order[i]` of `m` is row `i` after the exchanges so far: the rows stay where they are.
    let mut order: Vec<usize> = (0..n).collect();
    let mut zeros = vec![0.0; n];
    let scale = (0..n)
        .map(|i| m[i * n + i].abs())
        .fold(0.0f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let mut waiting = Waiting::new(n);
    let (mut row, mut factors) = (vec![0.0; n], vec![0.0; n]);
    // The columns of the next `B` pivots, which no step waits for.
    let mut block: Vec<[f64; B]> = m.chunks_exact(n).map(first_cells).collect();
    for start in (0..n).step_by(B) {
        let end = (start + B).min(n);
        for col in start..end {
            let k = col - start;
            let size = |i: usize| block[order[i]][k].abs();
            let at = (col..n).max_by(|&x, &y| {
                let order = size(x).partial_cmp(&size(y));
                order.unwrap_or(std::cmp::Ordering::Equal)
            })?;
            let p = order[at];
            let pv = block[p][k];
            if pv.abs() <= 1e-14 * scale || !pv.is_finite() {
                return None;
            }
            order.swap(at, col);
            let old_row = &mut m[p * n..][..n];
            row.copy_from_slice(old_row);
            waiting.subtract_from_row(p, &mut row);
            waiting.forget_row(p);
            block[p][k] = 1.0;
            row[start..end].copy_from_slice(&block[p][..end - start]);
            for x in &mut row {
                *x /= pv;
            }
            old_row.copy_from_slice(&row);
            let pivot: [f64; B] = first_cells(&row[start..end]);
            block[p] = pivot;
            zeros[p] /= pv;
            let zero = zeros[p];
            for (r, (cells, factor)) in block.iter_mut().zip(&mut factors).enumerate() {
                *factor = 0.0;
                if r == p {
                    continue;
                }
                let f = std::mem::replace(&mut cells[k], zeros[r]);
                if f != 0.0 {
                    zeros[r] -= f * zero;
                    *factor = f;
                    for (cell, v) in cells.iter_mut().zip(&pivot) {
                        *cell -= f * v;
                    }
                }
            }
            waiting.push(&row, &factors);
        }
        waiting.subtract_from_matrix(
            &mut m,
            #[inline(always)]
            |first, rows| {
                for (row, cells) in rows.chunks_exact_mut(n).zip(&mut block[first..]) {
                    row[start..end].copy_from_slice(&cells[..end - start]);
                    *cells = first_cells(&row[end..]);
                }
            },
        );
    }
    for cells in m.chunks_exact_mut(n) {
        row.copy_from_slice(cells);
        for (&c, &v) in order.iter().zip(&row) {
            cells[c] = v;
        }
    }
    for i in 0..n {
        // Where the exchanges before this one have put the row
        let mut from = order[i];
        while from < i {
            from = order[from];
        }
        if from > i {
            let (above, below) = m.split_at_mut(from * n);
            above[i * n..][..n].swap_with_slice(&mut below[..n]);
        }
    }
    Some(m)
}

/// The first `B` cells of a row, with zeros where it ends before.
#[inline(always)]
fn first_cells<const B: usize>(row: &[f64]) -> [f64; B] {
    let mut cells = [0.0; B];
    let count = row.len().min(B);
    cells[..count].copy_from_slice(&row[..count]);
    cells
}

/// `row -= factors[0] * pivots[0]`, then `row -= factors[1] * pivots[1]`, ..., without the columns
/// `done` and without the factors that are zero.
#[inline(always)]
fn subtract_pivots(row: &mut [f64], factors: &[f64], pivots: &[f64], done: Range<usize>) {
    let n = row.len();
    for columns in [0..done.start, done.end..n] {
        let pivot = |k: usize| &pivots[k * n..][columns.clone()];
        let row = &mut row[columns.clone()];
        if let &[f0, f1, f2, f3] = factors
            && !factors.contains(&0.0)
        {
            let rows = (pivot(0).iter().zip(pivot(1))).zip(pivot(2).iter().zip(pivot(3)));
            for (dst, ((v0, v1), (v2, v3))) in row.iter_mut().zip(rows) {
                *dst = *dst - f0 * v0 - f1 * v1 - f2 * v2 - f3 * v3;
            }
            continue;
        }
        for (k, &f) in factors.iter().enumerate().filter(|(_, f)| **f != 0.0) {
            for (dst, &v) in row.iter_mut().zip(pivot(k)) {
                *dst -= f * v;
            }
        }
    }
}

/// Symmetric inverse: Gauss–Jordan on the Jacobi-equilibrated matrix `D A D`
/// (`D = diag(|a_ii|)^{-1/2}`), rescaled back and symmetrised. The equilibration makes the
/// singularity test invariant to the units of each row/column (a shifted or rescaled regressor,
/// e.g. `x = 100000 + _n`, no longer reads as singular next to the constant).
#[must_use]
pub(crate) fn invert_sym(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let s: Vec<f64> = (0..n)
        .map(|i| {
            let d = a[i * n + i].abs();
            if d > 0.0 && d.is_finite() {
                1.0 / d.sqrt()
            } else {
                1.0
            }
        })
        .collect();
    let scaled: Vec<f64> = (0..n * n)
        .map(|idx| a[idx] * s[idx / n] * s[idx % n])
        .collect();
    let mut inv = invert(&scaled, n)?;
    for (idx, v) in inv.iter_mut().enumerate() {
        *v *= s[idx / n] * s[idx % n];
    }
    symmetrize(&mut inv, n);
    Some(inv)
}

/// Average `A` with its transpose in place.
pub(crate) fn symmetrize(a: &mut [f64], n: usize) {
    for r in 0..n {
        for c in 0..r {
            let v = 0.5 * (a[r * n + c] + a[c * n + r]);
            a[r * n + c] = v;
            a[c * n + r] = v;
        }
    }
}

/// `A (n x m) * B (m x p)`.
#[must_use]
pub(crate) fn matmul(a: &[f64], b: &[f64], n: usize, m: usize, p: usize) -> Vec<f64> {
    if n == 0 || p == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0; n * p];
    if m == 0 {
        return out;
    }
    if n.saturating_mul(m).saturating_mul(p) >= 512 && n >= 4 && m >= 4 && p >= 4 {
        // Row-major `A (n x m)` is memory-identical to col-major `A^T (m x n)`,
        // row-major `B (m x p)` to col-major `B^T (p x m)`, and row-major `Out (n x p)`
        // to col-major `Out^T (p x n) = B^T * A^T` — zero-copy AVX2/AVX-512 GEMM.
        let bt = faer::MatRef::from_column_major_slice(&b[..m * p], p, m);
        let at = faer::MatRef::from_column_major_slice(&a[..n * m], m, n);
        let out_t = faer::MatMut::from_column_major_slice_mut(&mut out, p, n);
        faer::linalg::matmul::matmul(out_t, faer::Accum::Replace, bt, at, 1.0, faer::Par::Seq);
        return out;
    }
    for i in 0..n {
        for k in 0..m {
            let aik = a[i * m + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..p {
                out[i * p + j] += aik * b[k * p + j];
            }
        }
    }
    out
}

/// `A' (A is n x m)`.
#[must_use]
pub(crate) fn transpose(a: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..n {
        for j in 0..m {
            out[j * n + i] = a[i * m + j];
        }
    }
    out
}

/// `A v` for square `A`.
#[must_use]
pub(crate) fn mat_vec(a: &[f64], v: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (0..n).map(|j| a[i * n + j] * v[j]).sum())
        .collect()
}

/// First cells of the tiles of width `W` that cover `0..n`; the last one overlaps its neighbour.
fn tile_starts<const W: usize>(n: usize) -> impl Iterator<Item = usize> {
    (0..n.div_ceil(W)).map(move |t| (t * W).min(n - W))
}

/// `X' diag(w) Z` for `p >= 4` and `q >= 4`, in tiles of cells that stay in registers while a block
/// of rows is added to them. Every cell sums `(w_i x_ia) z_ib` over all rows in order.
struct CrossTiles<'a> {
    x: &'a [f64],
    z: &'a [f64],
    w: &'a [f64],
    p: usize,
    q: usize,
    /// `Z` is `X` and all weights are 1: only the upper triangle is needed.
    symmetric: bool,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for CrossTiles<'_> {
    type Output = Vec<f64>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Vec<f64> {
        if self.q < 16 {
            self.sum::<4>()
        } else {
            self.sum::<8>()
        }
    }
}

impl CrossTiles<'_> {
    /// All cells from tiles of `4 x B`; the lower triangle is incomplete if `symmetric`.
    #[inline(always)]
    fn sum<const B: usize>(self) -> Vec<f64> {
        let (p, q) = (self.p, self.q);
        let tiles: Vec<(usize, usize)> = tile_starts::<4>(p)
            .flat_map(|a| tile_starts::<B>(q).map(move |b| (a, b)))
            .filter(|&(a, b)| !self.symmetric || b + B > a)
            .collect();
        let mut acc = vec![[[0.0; B]; 4]; tiles.len()];
        let mut wx: Vec<f64> = Vec::new();
        // Few enough rows for a block of `X` and `Z` to stay in the first-level cache.
        let rows = (2048 / p.max(q)).max(8);
        let blocks = self.x.chunks(rows * p).zip(self.z.chunks(rows * q));
        for ((mut x, z), w) in blocks.zip(self.w.chunks(rows)) {
            if !self.symmetric {
                wx.clear();
                for (xi, wi) in x.chunks_exact(p).zip(w) {
                    wx.extend(xi.iter().map(|v| wi * v));
                }
                x = &wx;
            }
            for (&(a, b), acc) in tiles.iter().zip(&mut acc) {
                let mut sums = *acc;
                for (xi, zi) in x.chunks_exact(p).zip(z.chunks_exact(q)) {
                    for (sums, f) in sums.iter_mut().zip(&xi[a..a + 4]) {
                        for (sum, zb) in sums.iter_mut().zip(&zi[b..b + B]) {
                            *sum += f * zb;
                        }
                    }
                }
                *acc = sums;
            }
        }
        let mut out = vec![0.0; p * q];
        for (&(a, b), acc) in tiles.iter().zip(&acc) {
            for (k, cells) in acc.iter().enumerate() {
                out[(a + k) * q + b..][..B].copy_from_slice(cells);
            }
        }
        out
    }
}

/// Copies the upper triangle of the `p x p` matrix `m` to the lower one.
pub(crate) fn mirror_upper(m: &mut [f64], p: usize) {
    for a in 0..p {
        for b in 0..a {
            m[a * p + b] = m[b * p + a];
        }
    }
}

/// Weighted cross product `X' diag(w) Z` for row-major `X (n x p)`, `Z (n x q)`.
///
/// Every cell is the sum of `(w_i x_ia) z_ib` over the rows in order, skipping rows where
/// `w_i x_ia` is zero.
#[must_use]
pub(crate) fn cross(x: &[f64], z: &[f64], w: &[f64], n: usize, p: usize, q: usize) -> Vec<f64> {
    let (x, z, w) = (&x[..n * p], &z[..n * q], &w[..n]);
    // The tiles do not skip zeros. That pays unless there are few rows, or many columns with more
    // than three zeros per nonzero value, which about 64 rows from all over the data show.
    let dense = || {
        let rows = x.chunks_exact(p).step_by(n.div_ceil(64));
        let cells = rows.len() * p;
        4 * rows.flatten().filter(|v| **v != 0.0).count() >= cells
    };
    if n >= 32 && p >= 4 && q >= 4 && (p < 24 || dense()) {
        let symmetric = std::ptr::eq(x, z) && p == q && w.iter().all(|&wi| wi == 1.0);
        let mut out = Arch::new().dispatch(CrossTiles {
            x,
            z,
            w,
            p,
            q,
            symmetric,
        });
        // A sum that starts at 0.0 is never -0.0, so adding a zero product does not change it, and
        // a finite sum proves that none of the products that should be skipped was NaN.
        if out.iter().all(|v| v.is_finite()) {
            if symmetric {
                mirror_upper(&mut out, p);
            }
            return out;
        }
    }
    let mut out = vec![0.0; p * q];
    let all_finite = |v: &[f64]| v.iter().fold(true, |ok, e| ok & e.is_finite());
    // A sum that starts at 0.0 is never -0.0, so adding a zero product does not change it. With
    // finite data the skips are therefore optional and four rows can be added per pass.
    let blocked = q >= 4 && all_finite(x) && all_finite(z);
    // Unit weights make cells (a, b) and (b, a) of `X'X` sums of the same products.
    let symmetric = blocked && std::ptr::eq(x, z) && p == q && w.iter().all(|&wi| wi == 1.0);
    let in_blocks = if blocked { n - n % 4 } else { 0 };
    for i in (0..in_blocks).step_by(4) {
        let row = |k: usize| &z[(i + k) * q..(i + k + 1) * q];
        let (z0, z1, z2, z3) = (row(0), row(1), row(2), row(3));
        for a in 0..p {
            let f = |k: usize| w[i + k] * x[(i + k) * p + a];
            let (f0, f1, f2, f3) = (f(0), f(1), f(2), f(3));
            if f0 == 0.0 && f1 == 0.0 && f2 == 0.0 && f3 == 0.0 {
                continue;
            }
            let from = if symmetric { a } else { 0 };
            let cells = out[a * q + from..(a + 1) * q].iter_mut();
            let rows = z0[from..].iter().zip(&z1[from..]);
            let rows = rows.zip(z2[from..].iter().zip(&z3[from..]));
            for (cell, ((b0, b1), (b2, b3))) in cells.zip(rows) {
                *cell = *cell + f0 * b0 + f1 * b1 + f2 * b2 + f3 * b3;
            }
        }
    }
    for i in in_blocks..n {
        let wi = w[i];
        if wi == 0.0 {
            continue;
        }
        let xi = &x[i * p..(i + 1) * p];
        let zi = &z[i * q..(i + 1) * q];
        for a in 0..p {
            let f = wi * xi[a];
            if f == 0.0 {
                continue;
            }
            for (cell, zb) in out[a * q..(a + 1) * q].iter_mut().zip(zi) {
                *cell += f * zb;
            }
        }
    }
    if symmetric {
        mirror_upper(&mut out, p);
    }
    out
}

/// Weighted `X' diag(w) v`.
#[must_use]
pub(crate) fn cross_vec(x: &[f64], v: &[f64], w: &[f64], n: usize, p: usize) -> Vec<f64> {
    let mut out = vec![0.0; p];
    for i in 0..n {
        let f = w[i] * v[i];
        if f == 0.0 {
            continue;
        }
        for a in 0..p {
            out[a] += f * x[i * p + a];
        }
    }
    out
}

/// Eigen-decomposition of a symmetric `n x n` matrix via scale-normalized `faer`
/// `self_adjoint_eigen` (with cyclic Jacobi fallback for non-finite inputs):
/// `(eigenvalues, eigenvectors row-major with eigenvector k in column k)`.
#[must_use]
pub(crate) fn sym_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n < 12 {
        return sym_eigen_jacobi(a, n);
    }
    let mut scale = 0.0f64;
    let mut all_finite = true;
    for r in 0..n {
        let diag = a[r * n + r];
        if !diag.is_finite() {
            all_finite = false;
            break;
        }
        scale = scale.max(diag.abs());
        for c in 0..r {
            let v = 0.5 * a[r * n + c] + 0.5 * a[c * n + r];
            if !v.is_finite() {
                all_finite = false;
                break;
            }
            scale = scale.max(v.abs());
        }
        if !all_finite {
            break;
        }
    }
    if all_finite && scale == 0.0 {
        let mut v = vec![0.0; n * n];
        for i in 0..n {
            v[i * n + i] = 1.0;
        }
        return (vec![0.0; n], v);
    }
    if all_finite && scale.is_finite() && scale > 0.0 {
        let fa = faer::Mat::<f64>::from_fn(n, n, |r, c| {
            if r == c {
                a[r * n + r] / scale
            } else if r > c {
                0.5 * (a[r * n + c] / scale) + 0.5 * (a[c * n + r] / scale)
            } else {
                0.0
            }
        });
        if let Ok(eig) = rustata_mata::dense::symmetric_eigen(fa.as_ref()) {
            let s = eig.S().column_vector();
            let u = eig.U();
            let vals: Vec<f64> = (0..n).map(|k| s[k] * scale).collect();
            let mut vecs = vec![0.0; n * n];
            for r in 0..n {
                for k in 0..n {
                    vecs[r * n + k] = u[(r, k)];
                }
            }
            return (vals, vecs);
        }
    }
    sym_eigen_jacobi(a, n)
}

#[must_use]
fn sym_eigen_jacobi(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|r| (0..n).filter(move |&c| c != r).map(move |c| (r, c)))
            .map(|(r, c)| m[r * n + c] * m[r * n + c])
            .sum();
        let total: f64 = m.iter().map(|x| x * x).sum();
        if off <= 1e-30 * total.max(f64::MIN_POSITIVE) {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p * n + k];
                    let mqk = m[q * n + k];
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| m[i * n + i]).collect(), v)
}

/// Generalised (Moore–Penrose) inverse of a symmetric PSD matrix and its numerical rank
/// (eigenvalues below `1e-12 *` the largest are treated as zero), computed in correlation
/// coordinates so the rank is scale invariant.
#[must_use]
pub(crate) fn sym_ginv(a: &[f64], n: usize) -> (Vec<f64>, usize) {
    if n == 0 {
        return (Vec::new(), 0);
    }
    let d: Vec<f64> = (0..n)
        .map(|i| {
            let v = a[i * n + i];
            if v > 0.0 && v.is_finite() {
                v.sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let mut corr = vec![0.0; n * n];
    for r in 0..n {
        if d[r] == 0.0 {
            continue;
        }
        let inv_dr = 1.0 / d[r];
        for c in 0..n {
            if d[c] > 0.0 {
                corr[r * n + c] = a[r * n + c] * inv_dr / d[c];
            }
        }
    }
    let (vals, vecs) = sym_eigen(&corr, n);
    let max = vals.iter().copied().fold(0.0f64, f64::max);
    let active: Vec<(usize, f64)> = vals
        .iter()
        .enumerate()
        .filter_map(|(k, &lam)| (max > 0.0 && lam > 1e-12 * max).then_some((k, lam)))
        .collect();
    // One below zero is rounding, and there may be some above zero of that size.
    let is_clear = |lam: &f64| lam.abs() <= 1e-14 * max || *lam >= 1e-10 * max;
    if !(vals.iter().all(is_clear) && variance_rounding() <= 3e-13 * max) {
        doubt();
    }
    let rank = active.len();
    let mut out = vec![0.0; n * n];
    if rank == 0 {
        return (out, 0);
    }
    if n >= 8 {
        // Compute scale-free correlation-space Moore–Penrose inverse `G_corr = U * U^T`
        // before dividing by `d[r]` and `d[c]` separately so extreme diagonal scales cannot
        // overflow/underflow `U * U^T` or `d[r] * d[c]`.
        let u_mat = faer::Mat::<f64>::from_fn(n, rank, |r, j| {
            let (k, lam) = active[j];
            vecs[r * n + k] / lam.sqrt()
        });
        let mut out_mat = faer::Mat::<f64>::zeros(n, n);
        faer::linalg::matmul::triangular::matmul(
            out_mat.as_mut(),
            faer::linalg::matmul::triangular::BlockStructure::TriangularUpper,
            faer::Accum::Replace,
            u_mat.as_ref(),
            faer::linalg::matmul::triangular::BlockStructure::Rectangular,
            u_mat.as_ref().transpose(),
            faer::linalg::matmul::triangular::BlockStructure::Rectangular,
            1.0,
            faer::Par::Seq,
        );
        for r in 0..n {
            if d[r] > 0.0 {
                out[r * n + r] = (out_mat[(r, r)] / d[r]) / d[r];
                for c in (r + 1)..n {
                    let v = if d[c] > 0.0 {
                        (out_mat[(r, c)] / d[r]) / d[c]
                    } else {
                        0.0
                    };
                    out[r * n + c] = v;
                    out[c * n + r] = v;
                }
            }
        }
        return (out, rank);
    }
    for &(k, lam) in &active {
        let inv_lam = 1.0 / lam;
        for r in 0..n {
            let vr = vecs[r * n + k] * inv_lam;
            for c in r..n {
                out[r * n + c] += vr * vecs[c * n + k];
            }
        }
    }
    for r in 0..n {
        if d[r] > 0.0 {
            out[r * n + r] = (out[r * n + r] / d[r]) / d[r];
            for c in (r + 1)..n {
                let v = if d[c] > 0.0 {
                    (out[r * n + c] / d[r]) / d[c]
                } else {
                    0.0
                };
                out[r * n + c] = v;
                out[c * n + r] = v;
            }
        } else {
            out[r * n + r] = 0.0;
            for c in (r + 1)..n {
                out[r * n + c] = 0.0;
                out[c * n + r] = 0.0;
            }
        }
    }
    (out, rank)
}

/// Wald statistic `b_S' V_SS^- b_S` on the coefficient subset `idx` and its rank.
#[must_use]
pub(crate) fn wald(b: &[f64], v: &[f64], p: usize, idx: &[usize]) -> (f64, usize) {
    let q = idx.len();
    if q == 0 {
        return (f64::NAN, 0);
    }
    if has_used_blocks()
        && let Some(statistic) = wald_of_full_rank(b, v, p, idx)
    {
        return (statistic, q);
    }
    let sub: Vec<f64> = idx
        .iter()
        .flat_map(|&r| idx.iter().map(move |&c| v[r * p + c]))
        .collect();
    let bs: Vec<f64> = idx.iter().map(|&i| b[i]).collect();
    let (g, rank) = sym_ginv(&sub, q);
    let gb = mat_vec(&g, &bs, q);
    (bs.iter().zip(&gb).map(|(a, c)| a * c).sum(), rank)
}

/// Up to this size [`sym_invsym_pivoted`] sweeps one pivot at a time.
const SWEEP_ONE_BY_ONE: usize = 80;

/// The most pivots that [`PivotedSweep`] subtracts from the matrix in one pass: one bit of `u32`
/// for each.
const SWEEP_PIVOTS: usize = 32;

/// Cells of a row that [`PivotedSweep`] keeps in registers.
const SWEEP_CELLS: usize = 32;

/// The sweeps of [`sym_invsym_pivoted`] for larger matrices. Every cell takes the same steps in the
/// same order as with one pivot at a time, but most cells wait until several pivots are known. Only
/// the diagonal, which decides on the next pivot, and the columns of the waiting pivots do not.
struct PivotedSweep<'a> {
    /// The `n x n` matrix. The cells below the diagonal are not used.
    m: &'a mut [f64],
    n: usize,
    /// What a cell of the diagonal has to exceed to become a pivot.
    floor: &'a [f64],
    swept: &'a mut [bool],
}

/// The pivots that still have to be subtracted from most cells of [`PivotedSweep`].
struct WaitingPivots {
    /// Their places, in the order in which they were chosen.
    at: Vec<usize>,
    /// For each of them the column when it was chosen, that divided by the pivot, and the column as
    /// it is now.
    columns: Vec<f64>,
    factors: Vec<f64>,
    current: Vec<f64>,
    /// Whether subtracting a factor times zero changes no cell: none was -0.0, and all factors are
    /// finite.
    zeros_do_nothing: bool,
}

/// Whether `v` is neither -0.0 nor infinite or NaN.
#[inline(always)]
fn is_plain(v: f64) -> bool {
    v.is_finite() & (v.to_bits() != (-0.0f64).to_bits())
}

/// The step of a pivot with the column `p`, which is `f` times the pivot, for the cells `(i, k)` of
/// column `k` except the one on the diagonal. The rows of the matrix above the diagonal decide
/// which steps are left out: those with a zero in `p`.
#[inline(always)]
fn sweep_column(cells: &mut [f64], k: usize, p: &[f64], f: &[f64]) {
    let r = p[k];
    for ((cell, p), f) in cells[..k].iter_mut().zip(&p[..k]).zip(&f[..k]) {
        let less = *cell - f * r;
        *cell = if *p == 0.0 { *cell } else { less };
    }
    if r != 0.0 {
        for (cell, p) in cells[k + 1..].iter_mut().zip(&p[k + 1..]) {
            *cell -= f[k] * p;
        }
    }
}

/// Some cells of the waiting pivots' columns, each in one piece of the cache.
#[repr(align(64))]
struct SweepTile([[f64; SWEEP_CELLS]; SWEEP_PIVOTS]);

/// `cells -= f_j p_j` for the pivots `j` in `steps`, one after the other.
#[inline(always)]
fn sweep_cells(
    cells: &mut [f64; SWEEP_CELLS],
    f: &[f64; SWEEP_PIVOTS],
    p: &SweepTile,
    steps: impl Iterator<Item = usize>,
) {
    // A copy that stays in registers.
    let mut sums = *cells;
    for j in steps {
        for (sum, p) in sums.iter_mut().zip(&p.0[j % SWEEP_PIVOTS]) {
            *sum -= f[j % SWEEP_PIVOTS] * p;
        }
    }
    *cells = sums;
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for PivotedSweep<'_> {
    type Output = (usize, bool);

    /// The number of pivots, and whether one was close to its floor.
    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> (usize, bool) {
        let Self { m, n, floor, swept } = self;
        let most = (n / 8).clamp(1, SWEEP_PIVOTS);
        let mut diagonal: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
        let mut waiting = WaitingPivots {
            at: Vec::with_capacity(most),
            columns: vec![0.0; most * n],
            factors: vec![0.0; most * n],
            current: vec![0.0; most * n],
            zeros_do_nothing: m[..n * n].iter().fold(true, |all, &v| all & is_plain(v)),
        };
        let (mut rank, mut is_close) = (0, false);
        loop {
            let mut best: Option<usize> = None;
            let mut d = 0.0f64;
            for (k, &cell) in diagonal.iter().enumerate() {
                if cell > d && cell > floor[k] && cell < f64::INFINITY && !swept[k] {
                    d = cell;
                    best = Some(k);
                }
            }
            if best.is_none() || waiting.at.len() == most {
                waiting.subtract_from(m, n);
            }
            let Some(k) = best else {
                break;
            };
            swept[k] = true;
            rank += 1;
            is_close |= d < CLOSE * floor[k];

            let all = waiting.at.len() * n;
            let (columns, column) = waiting.columns.split_at_mut(all);
            let (factors, f) = waiting.factors.split_at_mut(all);
            let (current, now) = waiting.current.split_at_mut(all);
            let (column, f) = (&mut column[..n], &mut f[..n]);
            for (i, cell) in column[..k].iter_mut().enumerate() {
                *cell = m[i * n + k];
            }
            column[k..].copy_from_slice(&m[k * n + k..(k + 1) * n]);
            for (p, f) in columns.chunks_exact(n).zip(factors.chunks_exact(n)) {
                if p[k] != 0.0 || !waiting.zeros_do_nothing {
                    sweep_column(column, k, p, f);
                }
            }
            for (&w, current) in waiting.at.iter().zip(current.chunks_exact(n)) {
                column[w] = current[k];
            }
            column[k] = d;

            for (f, p) in f.iter_mut().zip(&*column) {
                *f = p / d;
            }
            waiting.zeros_do_nothing &= f.iter().fold(true, |all, &f| all & is_plain(f));
            for (&w, current) in waiting.at.iter().zip(current.chunks_exact_mut(n)) {
                if column[w] != 0.0 || !waiting.zeros_do_nothing {
                    sweep_column(current, w, column, f);
                }
                current[k] = f[w];
            }
            now[..n].copy_from_slice(f);
            for ((cell, p), f) in diagonal.iter_mut().zip(&*column).zip(&*f) {
                let less = *cell - f * p;
                *cell = if *p == 0.0 { *cell } else { less };
            }
            diagonal[k] = -1.0 / d;
            waiting.at.push(k);
        }
        for (i, d) in diagonal.iter().enumerate() {
            m[i * n + i] = *d;
        }
        (rank, is_close)
    }
}

impl WaitingPivots {
    /// Subtracts the pivots from the cells above the diagonal of `m`, one after the other in each
    /// cell, and puts their own rows and columns in place.
    #[inline(always)]
    fn subtract_from(&mut self, m: &mut [f64], n: usize) {
        let count = self.at.len();
        // For each row the pivots with a nonzero cell there, and its factors.
        let mut nonzero = vec![0u32; n];
        let mut by_row = vec![[0.0; SWEEP_PIVOTS]; n];
        let pivots = self
            .columns
            .chunks_exact(n)
            .zip(self.factors.chunks_exact(n));
        for (j, (column, f)) in pivots.take(count).enumerate() {
            for (bits, p) in nonzero.iter_mut().zip(column) {
                *bits |= u32::from(*p != 0.0) << j;
            }
            for (row, f) in by_row.iter_mut().zip(f) {
                row[j] = *f;
            }
        }
        let mut tile = SweepTile([[0.0; SWEEP_CELLS]; SWEEP_PIVOTS]);
        for start in (0..n).step_by(SWEEP_CELLS) {
            let end = (start + SWEEP_CELLS).min(n);
            for (cells, column) in tile.0.iter_mut().zip(self.columns.chunks_exact(n)) {
                cells[..end - start].copy_from_slice(&column[start..end]);
            }
            let here = if self.zeros_do_nothing {
                nonzero[start..end].iter().fold(0, |all, bits| all | bits)
            } else {
                u32::MAX
            };
            for i in 0..end {
                let mut left = nonzero[i] & here;
                if left == 0 {
                    continue;
                }
                let row = &mut m[i * n + start..i * n + end];
                let mut short = [0.0; SWEEP_CELLS];
                let is_short = row.len() < SWEEP_CELLS;
                let cells = if is_short {
                    short[..row.len()].copy_from_slice(row);
                    &mut short
                } else {
                    row.first_chunk_mut().expect("a whole tile")
                };
                if left.count_ones() as usize == count {
                    sweep_cells(cells, &by_row[i], &tile, 0..count);
                } else {
                    let steps = std::iter::from_fn(|| {
                        let j = left.trailing_zeros() as usize;
                        left &= left.wrapping_sub(1);
                        (j < SWEEP_PIVOTS).then_some(j)
                    });
                    sweep_cells(cells, &by_row[i], &tile, steps);
                }
                if is_short {
                    m[i * n + start..i * n + end].copy_from_slice(&short[..end - start]);
                }
            }
        }
        for (&w, current) in self.at.iter().zip(self.current.chunks_exact(n)) {
            for (i, cell) in current[..w].iter().enumerate() {
                m[i * n + w] = *cell;
            }
            m[w * n + w + 1..(w + 1) * n].copy_from_slice(&current[w + 1..]);
        }
        self.at.clear();
    }
}

/// From this many columns on, many pivots go through the curvature of the optimizer together: it no
/// longer fits the cache.
const MANY_PIVOTS: usize = 1_000;

/// The sweeps for the optimizer of `glm` and `ml`: [`sweep_all_by_rows`], faster for large matrices.
pub(crate) fn sweep_many_by_rows(
    m: &mut [f64],
    n: usize,
    next: &mut dyn FnMut(&[f64]) -> Option<usize>,
) {
    let is_large = n >= MANY_PIVOTS && !stands_in();
    let sweep = [sweep_all_by_rows, sweep_waiting][usize::from(is_large)];
    sweep(m, n, next);
}

/// [`sweep_all_by_rows`], where the pivots wait for each other, in the other triangle: for the pivot `k`
/// with the diagonal `d`, a step there is `(a[i,k] / d) a[k,j]` and here `a[i,k] (a[k,j] / d)`. In a
/// symmetric matrix that is the step of the cell `[j,i]` there.
fn sweep_waiting(m: &mut [f64], n: usize, next: &mut dyn FnMut(&[f64]) -> Option<usize>) {
    let mut sweeps = Sweep::new(m, n, Leaves::MinusInverse, Order::LargestFirst);
    while let Some(k) = next(sweeps.diagonal()) {
        sweeps.pivot(k);
    }
    sweeps.finish();
}

/// How many times its floor a pivot may be, or the other way round, for the last digits to matter.
pub(crate) const CLOSE: f64 = 1e2;

/// Stata-compatible `invsym()` generalized inverse of a symmetric PSD `n x n` matrix via
/// complete diagonal pivoting (largest remaining positive diagonal first; ties broken by
/// smallest index). Black-box StataNow/SE 19.5 thresholds: a pivot `k` is swept only when
/// `orig[k] > 1e-19`, `m[k, k] > 1e-19`, and `m[k, k] > 1e-9 * orig[k]`. Unswept rows and
/// columns are zeroed in the output (never producing negative diagonal entries). Returns
/// `(inv, rank)`.
#[must_use]
pub(crate) fn sym_invsym_pivoted(a: &[f64], n: usize) -> (Vec<f64>, usize) {
    invsym_pivoted(a, n, SWEEP_ONE_BY_ONE)
}

/// [`sym_invsym_pivoted`], which sweeps one pivot at a time up to the size `one_by_one`.
fn invsym_pivoted(a: &[f64], n: usize, one_by_one: usize) -> (Vec<f64>, usize) {
    const ABS_TOL: f64 = 1e-19;
    const REL_TOL: f64 = 1e-9;
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut m = a.to_vec();
    symmetrize(&mut m, n);
    let orig: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    let mut swept = vec![false; n];
    let (mut rank, mut is_close) = (0usize, false);
    let mut left = n;
    if n > one_by_one {
        let floor = |&o: &f64| match o.is_finite() && o > ABS_TOL {
            true => ABS_TOL.max(REL_TOL * o),
            false => f64::INFINITY,
        };
        (rank, is_close) = Arch::new().dispatch(PivotedSweep {
            m: &mut m,
            n,
            floor: &orig.iter().map(floor).collect::<Vec<f64>>(),
            swept: &mut swept,
        });
        left = 0;
    }
    let mut row_k = vec![0.0; n];
    for _ in 0..left {
        let mut best_k: Option<usize> = None;
        let mut best_d = 0.0f64;
        for k in 0..n {
            if swept[k] {
                continue;
            }
            let o = orig[k];
            let d = m[k * n + k];
            if o.is_finite()
                && d.is_finite()
                && o > ABS_TOL
                && d > ABS_TOL
                && d > REL_TOL * o
                && d > best_d
            {
                best_d = d;
                best_k = Some(k);
            }
        }
        let Some(k) = best_k else { break };
        let d = m[k * n + k];
        is_close |= d < CLOSE * ABS_TOL || d < CLOSE * REL_TOL * orig[k];
        swept[k] = true;
        rank += 1;
        // Materialize symmetric pivot row `k` from upper triangle so the rank-1 update sweeps
        // contiguous upper-triangle slices with zero aliasing and half the flops.
        for (r, rk) in row_k.iter_mut().enumerate().take(k) {
            *rk = m[r * n + k];
        }
        row_k[k..n].copy_from_slice(&m[k * n + k..k * n + n]);
        for (i, &aik) in row_k.iter().enumerate() {
            if i == k || aik == 0.0 {
                continue;
            }
            let f = aik / d;
            let row_i = &mut m[i * n..(i + 1) * n];
            for (dst, &rk) in row_i[i..n].iter_mut().zip(&row_k[i..n]) {
                *dst -= f * rk;
            }
        }
        for (i, &rk) in row_k.iter().enumerate().take(k) {
            m[i * n + k] = rk / d;
        }
        for (dst, &rk) in m[k * n + k + 1..(k + 1) * n]
            .iter_mut()
            .zip(&row_k[k + 1..n])
        {
            *dst = rk / d;
        }
        m[k * n + k] = -1.0 / d;
    }
    // What is left of a column may nearly have been enough.
    let is_clear = |k: usize| {
        let (d, o) = (m[k * n + k], orig[k]);
        swept[k] || d.abs() <= REL_TOL * o / CLOSE || d.abs().max(o) <= ABS_TOL / CLOSE
    };
    if is_close || !(0..n).all(is_clear) {
        doubt();
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        if !swept[i] {
            continue;
        }
        out[i * n + i] = -m[i * n + i];
        for j in (i + 1)..n {
            if swept[j] {
                let v = -m[i * n + j];
                out[i * n + j] = v;
                out[j * n + i] = v;
            }
        }
    }
    (out, rank)
}

/// Stata-compatible Wald statistic `b_S' invsym(V_SS) b_S` on coefficient subset `idx` using
/// [`sym_invsym_pivoted`], returning `(f64::NAN, 0)` when `V_SS` has rank 0.
#[must_use]
pub(crate) fn wald_invsym(b: &[f64], v: &[f64], p: usize, idx: &[usize]) -> (f64, usize) {
    let q = idx.len();
    if q == 0 {
        return (f64::NAN, 0);
    }
    let sub: Vec<f64> = idx
        .iter()
        .flat_map(|&r| idx.iter().map(move |&c| v[r * p + c]))
        .collect();
    let (inv, rank) = sym_invsym_pivoted(&sub, q);
    if rank == 0 {
        return (f64::NAN, 0);
    }
    let bs: Vec<f64> = idx.iter().map(|&i| b[i]).collect();
    let gb = mat_vec(&inv, &bs, q);
    (bs.iter().zip(&gb).map(|(a, c)| a * c).sum(), rank)
}

/// Upper-tail chi-squared probability (missing for `df <= 0` or non-finite statistics).
#[must_use]
pub(crate) fn chi2_tail(df: f64, stat: f64) -> f64 {
    if df > 0.0 && stat.is_finite() {
        ChiSquared::new(df).map_or(f64::NAN, |d| d.sf(stat.max(0.0)))
    } else {
        f64::NAN
    }
}

/// Upper-tail F probability.
#[must_use]
pub(crate) fn f_tail(df1: f64, df2: f64, stat: f64) -> f64 {
    if df1 > 0.0 && df2 > 0.0 && stat.is_finite() {
        statrs::distribution::FisherSnedecor::new(df1, df2)
            .map_or(f64::NAN, |d| d.sf(stat.max(0.0)))
    } else {
        f64::NAN
    }
}

// ---------------------------------------------------------------------------------------------
// Newton–Raphson maximisation
// ---------------------------------------------------------------------------------------------

/// Log likelihood, gradient and negative Hessian at a parameter vector.
pub(crate) struct MlDerivs {
    pub ll: f64,
    pub grad: Vec<f64>,
    /// Negative Hessian (`p x p`, row-major).
    pub neg_h: Vec<f64>,
}

/// A twice-differentiable log likelihood.
pub(crate) trait MlProblem {
    fn dim(&self) -> usize;
    fn loglik(&self, b: &[f64]) -> f64;
    fn derivs(&self, b: &[f64]) -> MlDerivs;

    /// Whether the information has products with `1 - p` for probabilities `p`.
    fn has_probabilities(&self) -> bool {
        false
    }
}

pub(crate) struct MlFit {
    pub b: Vec<f64>,
    pub derivs: MlDerivs,
    pub converged: bool,
    /// Iterations counted the way Stata's `ml` counts them (`e(ic)`).
    pub iterations: usize,
}

/// The inverse of an information matrix for a variance, with the blocks in which it was found: the
/// sandwich also takes `p^3` operations for `p` coefficients without them.
pub(crate) struct Bread {
    cells: Vec<f64>,
    blocks: Option<SparseInverse>,
}

impl From<Vec<f64>> for Bread {
    fn from(cells: Vec<f64>) -> Self {
        Self {
            cells,
            blocks: None,
        }
    }
}

impl From<SparseInverse> for Bread {
    fn from(blocks: SparseInverse) -> Self {
        Self {
            cells: blocks.cells(),
            blocks: Some(blocks),
        }
    }
}

impl std::ops::Deref for Bread {
    type Target = Vec<f64>;

    fn deref(&self) -> &Vec<f64> {
        &self.cells
    }
}

impl Bread {
    /// `None` if [`invert_sym`] finds the information `a` singular.
    pub(crate) fn of_information(a: &[f64], n: usize) -> Option<Self> {
        match SparseInverse::of(a, n) {
            Some(blocks) => Some(blocks.into()),
            None => invert_sym(a, n).map(Self::from),
        }
    }

    pub(crate) fn into_cells(self) -> Vec<f64> {
        self.cells
    }
}

/// [`scale_invariant_rank_row_major`] of a variance, or `None` if it is not certain to be this one.
///
/// [`scale_invariant_rank_row_major`]: crate::estimation::fixreg_bridge::scale_invariant_rank_row_major
pub(crate) fn certain_rank(v: &[f64], p: usize) -> Option<usize> {
    const SHARE: f64 = 1e-11;
    let correlations = correlations(v, p, &(0..p).collect::<Vec<_>>())?;
    if has_full_rank(&correlations) {
        return Some(p);
    }
    let columns = correlations.col_iter();
    let cells: Vec<f64> = columns.flat_map(|c| c.iter().copied()).collect();
    let rounding = variance_rounding();
    // The largest eigenvalue is at least the sum of their squares divided by their sum.
    let at_least = cells.iter().map(|c| c * c).sum::<f64>() / p as f64;
    // Few clusters.
    if rounding <= 0.3 * SHARE * at_least
        && let Some(rank) = rank_of_few_eigenvalues(&cells, p, SHARE)
    {
        return Some(rank);
    }
    let values = correlations.self_adjoint_eigenvalues(faer::Side::Lower);
    clear_upper_avx_state();
    let values = values.ok()?;
    let limit = SHARE * values.iter().copied().fold(0.0, f64::max);
    // The rounding of the decomposition itself.
    let of_values = 4.0 * (p as f64).sqrt() * f64::EPSILON * limit / SHARE;
    let near = of_values + rounding;
    // Singular values, which count there, have no sign.
    let is_clear = |value: &f64| (value.abs() - limit).abs() > near;
    (limit > 0.0 && values.iter().all(is_clear))
        .then(|| values.iter().filter(|value| value.abs() > limit).count())
}

/// The rank that [`sym_invsym_pivoted`] finds.
pub(crate) fn rank_of_pivots(v: &[f64], p: usize) -> usize {
    // A pivot has to be more than 1e-9 of its variance and more than 1e-19. With full rank each is more
    // than 1e-10 of it times 256 or more.
    let has_all = || {
        let least = (0..p).map(|i| v[i * p + i]).fold(f64::INFINITY, f64::min);
        let correlations = correlations(v, p, &(0..p).collect::<Vec<_>>());
        least * 1e-10 * p as f64 > 1e-18 && correlations.is_some_and(|c| has_full_rank(&c))
    };
    if has_used_blocks() {
        if has_all() {
            return p;
        }
        if variance_rounding() > 1e-10 {
            doubt();
        }
    }
    sym_invsym_pivoted(v, p).1
}

/// `v_rc / sqrt(v_rr v_cc)` for the coefficients `idx`. `None` if one has no variance.
fn correlations(v: &[f64], p: usize, idx: &[usize]) -> Option<faer::Mat<f64>> {
    let scale: Vec<f64> = idx.iter().map(|&i| v[i * p + i].sqrt()).collect();
    if !scale.iter().all(|s| (1e-14..f64::INFINITY).contains(s)) {
        return None;
    }
    let q = idx.len();
    Some(faer::Mat::from_fn(q, q, |r, c| {
        if r == c {
            1.0
        } else {
            v[idx[r] * p + idx[c]] / (scale[r] * scale[c])
        }
    }))
}

/// Whether all eigenvalues of the `correlations` are larger than 1e-10 times their number, the largest
/// that one of them can be. The counts of the rank want more than 1e-11 of the largest one, or less.
///
/// They are if that can be taken from the diagonal and a Cholesky decomposition is still possible.
fn has_full_rank(correlations: &faer::Mat<f64>) -> bool {
    let mut shifted = correlations.clone();
    for i in 0..shifted.nrows() {
        shifted[(i, i)] -= 1e-10 * correlations.nrows() as f64;
    }
    let is_positive = shifted.llt(faer::Side::Lower).is_ok();
    clear_upper_avx_state();
    is_positive
}

/// The statistic of [`wald`] without eigenvalues, or `None` if the rank may be lower than `idx.len()`.
fn wald_of_full_rank(b: &[f64], v: &[f64], p: usize, idx: &[usize]) -> Option<f64> {
    use faer::prelude::Solve;

    let correlations = correlations(v, p, idx)?;
    if !has_full_rank(&correlations) {
        return None;
    }
    let of_unit = |r: usize| b[idx[r]] / v[idx[r] * p + idx[r]].sqrt();
    let b = faer::Mat::from_fn(idx.len(), 1, |r, _| of_unit(r));
    let solved = correlations.llt(faer::Side::Lower).ok()?.solve(&b);
    clear_upper_avx_state();
    let products = (0..idx.len()).map(|r| b[(r, 0)] * solved[(r, 0)]);
    let statistic: f64 = products.sum();
    statistic.is_finite().then_some(statistic)
}

/// `factor A^-1 M A^-1` for the inverse `A^-1` of an information matrix.
pub(crate) trait Sandwich {
    fn cells(&self) -> &[f64];

    /// Each cell of the symmetric `meat` is a sum of `count` products.
    fn around(&self, meat: &[f64], p: usize, factor: f64, count: usize) -> Vec<f64>;
}

impl Sandwich for [f64] {
    fn cells(&self) -> &[f64] {
        self
    }

    fn around(&self, meat: &[f64], p: usize, factor: f64, _count: usize) -> Vec<f64> {
        let mut v = products_around(self, meat, p, factor);
        symmetrize(&mut v, p);
        v
    }
}

impl Sandwich for Vec<f64> {
    fn cells(&self) -> &[f64] {
        self
    }

    fn around(&self, meat: &[f64], p: usize, factor: f64, count: usize) -> Vec<f64> {
        self[..].around(meat, p, factor, count)
    }
}

/// `factor B M B` as the products of all cells give it, not symmetric in the last digits.
fn products_around(bread: &[f64], meat: &[f64], p: usize, factor: f64) -> Vec<f64> {
    let tmp = matmul(bread, meat, p, p, p);
    let mut v = matmul(&tmp, bread, p, p, p);
    for x in &mut v {
        *x *= factor;
    }
    v
}

/// How many times larger than each variance in `v = factor B M B` the products are that add up to it, at
/// most. They cancel if the scores of a cluster nearly add up to zero.
fn cancellation(v: &[f64], bread: &[f64], meat: &[f64], p: usize, factor: f64) -> Vec<f64> {
    let sizes: Vec<f64> = (0..p).map(|i| meat[i * p + i].abs().sqrt()).collect();
    let of_row = |(i, row): (usize, &[f64])| {
        let products = row.iter().zip(&sizes).map(|(b, size)| b.abs() * size);
        factor * products.sum::<f64>().powi(2) / v[i * p + i]
    };
    bread.chunks_exact(p).enumerate().map(of_row).collect()
}

/// The largest share of a standard error in `v = B M B` that may be nothing but the rounding of the `scores`.
/// They add up to nearly zero in every cluster if the dummies of the clusters are in the model.
fn score_rounding(v: &[f64], bread: &[f64], scores: &DesignRows<'_>, w: &[f64], p: usize) -> f64 {
    let mut squares = vec![0.0; p];
    let mut add = |c: usize, score: f64| squares[c] += score * score;
    for (i, &wi) in w.iter().enumerate() {
        match scores.nonzero_row(i, wi) {
            Some((cols, row)) => (cols.iter().zip(row)).for_each(|(&c, s)| add(c as usize, wi * s)),
            None => (scores.row(i).iter().enumerate()).for_each(|(c, s)| add(c, wi * s)),
        }
    }
    let share = |(i, row): (usize, &[f64])| {
        let size: f64 = row.iter().zip(&squares).map(|(b, s)| b * b * s).sum();
        1e-16 * (size / v[i * p + i]).sqrt()
    };
    let shares = bread.chunks_exact(p).enumerate().map(share);
    shares.fold(0.0, |most, share| {
        if share.is_nan() {
            f64::INFINITY
        } else {
            share.max(most)
        }
    })
}

/// Leaves the command without blocks if most of the clusters are made of whole groups of rows, each group
/// with a dummy among the `k` columns `x` of all rows of the `sample`.
///
/// The scores of such a cluster add up to nearly zero. What is left is rounding and what the last step has
/// missed, and with some commands that counts for the rank of the variance so often that they would mostly
/// have to start again.
pub(crate) fn reject_blocks_for_groups(
    session: &StataSession,
    vce: &VceSpec,
    sample: &SampleIndexMap,
    k: usize,
    x: &DesignRows<'_>,
) {
    let rows: Vec<usize> = (0..sample.n_kept()).collect();
    if let VceSpec::Cluster(cv) = vce
        && k >= MIN_LISTED
        // The command reports an error itself.
        && let Ok((ids, clusters)) = cluster_groups(session, cv, sample, &rows)
        && clusters_are_groups(x, k, &ids, clusters)
    {
        reject_blocks();
    }
}

fn clusters_are_groups(x: &DesignRows<'_>, k: usize, ids: &[usize], clusters: usize) -> bool {
    const SEVERAL: usize = usize::MAX;
    // The cluster in which a column is not zero.
    let mut only: Vec<Option<usize>> = vec![None; k];
    // The columns of each row that had one cluster until then.
    let (mut own, mut ends) = (Vec::new(), Vec::with_capacity(ids.len()));
    let (mut is_whole, mut whole) = (vec![true; clusters], clusters);
    for (i, &id) in ids.iter().enumerate() {
        let start = own.len();
        let mut note = |c: usize| {
            if only[c].is_none_or(|before| before == id) {
                only[c] = Some(id);
                own.push(c);
            } else {
                only[c] = Some(SEVERAL);
            }
        };
        if let Some(x) = x.all_entries() {
            let row = x[i * k..(i + 1) * k].iter().enumerate();
            row.filter(|(_, v)| **v != 0.0).for_each(|(c, _)| note(c));
        } else if let Some((cols, _)) = x.nonzero_row(i, 1.0) {
            cols.iter().for_each(|&c| note(c as usize));
        }
        // For other clusters this is mostly clear after a few rows of each.
        if own.len() == start && is_whole[id] {
            is_whole[id] = false;
            whole -= 1;
            if 2 * whole < clusters {
                return false;
            }
        }
        ends.push(own.len());
    }
    let mut start = 0;
    for (&id, &end) in ids.iter().zip(&ends) {
        is_whole[id] &= own[start..end].iter().any(|&c| only[c] == Some(id));
        start = end;
    }
    2 * is_whole.iter().filter(|&&is_whole| is_whole).count() >= clusters
}

/// Unit vectors at right angles to each other, for the few directions in which the correlations in `v` have
/// nearly all of their size. None if there are many. `scale` is one over the standard errors.
fn strong_directions(v: &[f64], scale: &[f64], p: usize) -> Vec<Vec<f64>> {
    let correlations: Vec<f64> = (0..p * p)
        .map(|at| v[at] * scale[at / p] * scale[at % p])
        .collect();
    let mut directions: Vec<Vec<f64>> = Vec::new();
    for mut x in narrow_factor(&correlations, p, 64, |left, _| left <= 1e-6).unwrap_or_default() {
        for _ in 0..2 {
            leave_out(&mut x, &directions);
            let length = x.iter().map(|x| x * x).sum::<f64>().sqrt();
            x.iter_mut().for_each(|x| *x /= length);
        }
        directions.push(x);
    }
    directions
}

fn leave_out(x: &mut [f64], directions: &[Vec<f64>]) {
    for direction in directions {
        let share: f64 = x.iter().zip(direction).map(|(x, d)| x * d).sum();
        x.iter_mut()
            .zip(direction)
            .for_each(|(x, d)| *x -= share * d);
    }
}

/// How far rounding can have moved an eigenvalue of the correlations in the variance `v = factor B M B`,
/// where a cell of `M` is a sum of `count` products and `products` are those of [`products_around`].
///
/// Where the scores of some columns add up to zero, as those of all dummies and the constant do, large
/// numbers cancel, and the eigenvalue of that direction is nothing but rounding. How large that is
/// differs by many powers of ten. So this tries out what changes of `M` in its last digits do. The rounding
/// of the two products after it shows in how far they are from symmetric. What either does to eigenvalues
/// that are large anyway does not count.
fn sandwich_rounding(
    v: &[f64],
    bread: &[f64],
    meat: &[f64],
    p: usize,
    factor: f64,
    count: usize,
    products: &[f64],
) -> f64 {
    let scale: Vec<f64> = (0..p).map(|i| 1.0 / v[i * p + i].sqrt()).collect();
    let scaled = |x: &[f64]| -> Vec<f64> { x.iter().zip(&scale).map(|(x, s)| x * s).collect() };
    let by_bread = |x: &[f64]| {
        let mut out = vec![0.0; p];
        for (row, x) in bread.chunks_exact(p).zip(x) {
            out.iter_mut().zip(row).for_each(|(out, b)| *out += b * x);
        }
        out
    };
    // Longer sums round more. The other products do too, so there is a least size.
    let unit = f64::EPSILON * (count as f64 / 256.0).sqrt().max(0.5);
    let sizes: Vec<f64> = (0..p).map(|i| meat[i * p + i].abs().sqrt()).collect();
    // `x` times a symmetric matrix of random changes, the same ones for the same seed.
    let by_change = |x: &[f64], seed: u64| {
        let mut out = vec![0.0; p];
        let mut random = seed;
        for r in 0..p {
            let mut sum = 0.0;
            for c in r..p {
                if meat[r * p + c] != 0.0 {
                    random = (random.wrapping_mul(6_364_136_223_846_793_005))
                        .wrapping_add(1_442_695_040_888_963_407);
                    // Between -2 and 2.
                    let times = random.cast_signed() as f64 / (1_u64 << 62) as f64;
                    let change = times * unit * sizes[r] * sizes[c];
                    sum += change * x[c];
                    if r != c {
                        out[c] += change * x[r];
                    }
                }
            }
            out[r] += sum;
        }
        out
    };
    // `x` times half the difference between the products and their transpose.
    let by_asymmetry = |x: &[f64]| {
        let mut out = vec![0.0; p];
        for (r, row) in products.chunks_exact(p).enumerate() {
            out[r] += 0.5 * row.iter().zip(x).map(|(cell, x)| cell * x).sum::<f64>();
            let half = 0.5 * x[r];
            out.iter_mut()
                .zip(row)
                .for_each(|(out, cell)| *out -= half * cell);
        }
        out
    };
    let strong = strong_directions(v, &scale, p);
    // The largest absolute eigenvalue, or a bit less.
    let largest = |times: &dyn Fn(&[f64]) -> Vec<f64>| {
        let mut x: Vec<f64> = (0..p).map(|i| 1.0 + (i % 7) as f64).collect();
        leave_out(&mut x, &strong);
        let mut length = f64::NAN;
        for _ in 0..8 {
            length = x.iter().map(|x| x * x).sum::<f64>().sqrt();
            // Symmetric products, or no direction left.
            if length == 0.0 {
                break;
            }
            x.iter_mut().for_each(|x| *x /= length);
            x = scaled(&times(&scaled(&x)));
            leave_out(&mut x, &strong);
            length = x.iter().map(|x| x * x).sum::<f64>().sqrt();
        }
        length
    };
    let of_meat = [1, 2, 3].map(|seed| {
        let times = |x: &[f64]| by_bread(&by_change(&by_bread(x), seed));
        factor * largest(&times)
    });
    let of_products = largest(&by_asymmetry);
    if of_meat.iter().any(|trial| trial.is_nan()) || of_products.is_nan() {
        return f64::INFINITY;
    }
    // These are samples of what rounding may do.
    3.0 * (of_meat.into_iter().fold(0.0, f64::max) + of_products)
}

impl Sandwich for Bread {
    fn cells(&self) -> &[f64] {
        &self.cells
    }

    fn around(&self, meat: &[f64], p: usize, factor: f64, count: usize) -> Vec<f64> {
        match &self.blocks {
            Some(blocks) => {
                let v = blocks.sandwich(meat, factor);
                let times = cancellation(&v, &self.cells, meat, p, factor);
                // A variance may be nothing but rounding, and its correlations are noise. Not true for a
                // missing value either.
                if !times.iter().all(|t| (0.0..=1e9).contains(t)) {
                    doubt();
                }
                let all: Vec<usize> = (0..p).collect();
                if correlations(&v, p, &all).is_some_and(|c| has_full_rank(&c)) {
                    return v;
                }
                // Rounding can count for a lower rank, that of the products of all cells.
                let mut of_cells = products_around(&self.cells, meat, p, factor);
                note_variance_rounding(sandwich_rounding(
                    &v,
                    &self.cells,
                    meat,
                    p,
                    factor,
                    count,
                    &of_cells,
                ));
                symmetrize(&mut of_cells, p);
                of_cells
            }
            None => self.cells.around(meat, p, factor, count),
        }
    }
}

/// The inverse of an information matrix for the steps of Newton's method.
pub(crate) enum InverseInformation {
    Cells(Vec<f64>),
    Blocks(SparseInverse),
}

impl InverseInformation {
    /// `None` if [`invert_sym`] finds the matrix singular.
    pub(crate) fn of(a: &[f64], n: usize) -> Option<Self> {
        match SparseInverse::of(a, n) {
            Some(blocks) => Some(Self::Blocks(blocks)),
            None => invert_sym(a, n).map(Self::Cells),
        }
    }

    pub(crate) fn times(&self, v: &[f64]) -> Vec<f64> {
        match self {
            Self::Cells(cells) => mat_vec(cells, v, v.len()),
            Self::Blocks(blocks) => blocks.times(v),
        }
    }

    /// [`Self::of`] for the information of a `problem`.
    fn of_problem(problem: &dyn MlProblem, d: &MlDerivs, p: usize) -> Option<Self> {
        let inverse = Self::of(&d.neg_h, p);
        if let Some(Self::Blocks(blocks)) = &inverse
            && problem.has_probabilities()
            && blocks.may_be_rounding()
        {
            doubt();
        }
        inverse
    }
}

/// `inv` is the inverse of `d.neg_h`.
fn newton_step(d: &MlDerivs, inv: Option<&InverseInformation>, p: usize) -> Vec<f64> {
    if let Some(inv) = inv {
        let step = inv.times(&d.grad);
        // Only an ascent direction is usable.
        let slope: f64 = step.iter().zip(&d.grad).map(|(a, b)| a * b).sum();
        if slope >= 0.0 && step.iter().all(|s| s.is_finite()) {
            return step;
        }
    }
    // Non-concave region: scaled steepest ascent.
    let diag: Vec<f64> = (0..p).map(|i| d.neg_h[i * p + i].abs().max(1e-8)).collect();
    d.grad.iter().zip(&diag).map(|(g, h)| g / h).collect()
}

/// [`maximize_as_ml`] with the default tolerances. After convergence a few uncounted polishing
/// steps drive the gradient to rounding level.
pub(crate) fn maximize(
    problem: &dyn MlProblem,
    b0: Vec<f64>,
    max_iter: usize,
    cancel: &CancelToken,
) -> Result<MlFit, SessionError> {
    let p = problem.dim();
    let _cells = small_model(p);
    let mut fit = maximize_as_ml(problem, b0, max_iter, &MlTolerances::DEFAULT, cancel)?;
    if fit.converged {
        // Polishing steps (not counted in `e(ic)`).
        for _ in 0..4 {
            let Some(inv) = InverseInformation::of_problem(problem, &fit.derivs, p) else {
                break;
            };
            let (b, cur) = (&fit.b, &fit.derivs);
            let step = inv.times(&cur.grad);
            let b_new: Vec<f64> = b.iter().zip(&step).map(|(x, s)| x + s).collect();
            let next = problem.derivs(&b_new);
            if !(next.ll.is_finite() && next.ll >= cur.ll - 1e-10 * cur.ll.abs().max(1.0)) {
                break;
            }
            let rel = b_new
                .iter()
                .zip(b)
                .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
                .fold(0.0, f64::max);
            fit.b = b_new;
            fit.derivs = next;
            if rel < 1e-15 {
                break;
            }
        }
    }
    Ok(fit)
}

/// Maximise `problem` from `b0` with Newton–Raphson, step halving on a decreasing log
/// likelihood and Stata `ml` forward stepping after an improving full step; convergence is
/// Stata's: `ltolerance()` or `tolerance()`, together with `nrtolerance()`.
///
/// The step that meets the tolerances is the last one, as in Stata. The coefficient of a perfectly
/// predicted level would go on growing by one per step.
pub(crate) fn maximize_as_ml(
    problem: &dyn MlProblem,
    b0: Vec<f64>,
    max_iter: usize,
    tolerances: &MlTolerances,
    cancel: &CancelToken,
) -> Result<MlFit, SessionError> {
    let p = problem.dim();
    let _cells = small_model(p);
    tolerances.reject_blocks_if_tight();
    let mut decisions = Decisions::default();
    let mut drift = Drift::new(problem.has_probabilities());
    let mut b = b0;
    let mut cur = problem.derivs(&b);
    if !cur.ll.is_finite() {
        return Err(SessionError::runtime(1400, "initial values not feasible"));
    }
    let mut cur_inv = InverseInformation::of_problem(problem, &cur, p);
    let mut converged = false;
    let mut iterations = 0usize;
    for it in 1..=max_iter {
        cancel.check()?;
        let step = newton_step(&cur, cur_inv.as_ref(), p);
        let mut scale = 1.0;
        let mut b_new: Vec<f64>;
        let mut ll_new;
        let mut halvings = 0usize;
        loop {
            b_new = b.iter().zip(&step).map(|(x, s)| x + scale * s).collect();
            ll_new = problem.loglik(&b_new);
            if ll_new.is_finite()
                && decisions.is_no_loss(ll_new, cur.ll, 1e-12 * cur.ll.abs().max(1.0))
            {
                break;
            }
            halvings += 1;
            if halvings > 60 {
                break;
            }
            scale *= 0.5;
        }
        if halvings == 0 && ll_new.is_finite() {
            let mut increment = 0.125;
            let mut best_scale = 1.0;
            for _ in 0..60 {
                let trial_scale = best_scale + increment;
                let trial: Vec<f64> = b
                    .iter()
                    .zip(&step)
                    .map(|(x, s)| x + trial_scale * s)
                    .collect();
                let ll_trial = problem.loglik(&trial);
                // At the top the sums only differ by rounding. Stata keeps the full step there.
                let rounding = 4.0 * f64::EPSILON * ll_new.abs();
                if !(ll_trial.is_finite() && decisions.is_gain(ll_trial, ll_new + rounding)) {
                    break;
                }
                best_scale = trial_scale;
                b_new = trial;
                ll_new = ll_trial;
                increment *= 2.0;
            }
            scale = best_scale;
        }
        if !ll_new.is_finite() {
            break;
        }
        let next = problem.derivs(&b_new);
        drift.step((&b, &cur.neg_h), (&b_new, &next.neg_h), scale);
        iterations = it;
        // A loss within rounding is no change, so that a tolerance of zero can be met.
        let gain = (next.ll - cur.ll).max(0.0) / (cur.ll.abs() + 1.0);
        let change = b_new
            .iter()
            .zip(&b)
            .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
            .fold(0.0, f64::max);
        let is_small = decisions.is_at_most(gain, tolerances.likelihood)
            || decisions.is_at_most(change, tolerances.coefficients);
        let next_inv = InverseInformation::of_problem(problem, &next, p);
        converged = is_small && {
            let g = &next.grad;
            // Black-box Stata 19.5: a coefficient so far out that its information is lost to rounding
            // does not count.
            let v = match &next_inv {
                Some(inv) => inv.times(g),
                None => mat_vec(&sym_invsym_pivoted(&next.neg_h, p).0, g, p),
            };
            let size = g.iter().zip(&v).map(|(a, c)| a * c).sum::<f64>().abs();
            decisions.is_below(size, tolerances.scaled_gradient)
        };
        settled()?;
        b = b_new;
        cur = next;
        cur_inv = next_inv;
        if converged {
            break;
        }
    }
    Ok(MlFit {
        b,
        derivs: cur,
        converged,
        iterations,
    })
}

// ---------------------------------------------------------------------------------------------
// Variance
// ---------------------------------------------------------------------------------------------

/// Sandwich variance `c * bread * meat * bread` from per-observation (unweighted) scores
/// `scores` (`n x p`). Without clusters `meat = sum c_i s_i s_i'` with `c_i = w_i` for
/// frequency weights and `w_i^2` otherwise, and `c = N / (N - 1)` (`N` the frequency-weighted
/// count); with clusters `meat = sum_g u_g u_g'`, `u_g = sum_{i in g} w_i s_i` and
/// `c = G / (G - 1)` (`0` for a single cluster).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sandwich(
    bread: &(impl Sandwich + ?Sized),
    p: usize,
    scores: &[f64],
    w: &[f64],
    weight_kind: Option<WeightKind>,
    clusters: Option<(&[usize], usize)>,
    n_eff: f64,
) -> Vec<f64> {
    // With hundreds of dummies most of the scores are zero.
    let scores = if p >= 256 {
        DesignRows::of(scores, w.len(), p, 1)
    } else {
        DesignRows::all(scores, w.len(), p)
    };
    sandwich_rows(bread, p, &scores, w, weight_kind, clusters, n_eff)
}

/// [`sandwich`] with scores that may leave out their zeros.
pub(crate) fn sandwich_rows(
    bread: &(impl Sandwich + ?Sized),
    p: usize,
    scores: &DesignRows<'_>,
    w: &[f64],
    weight_kind: Option<WeightKind>,
    clusters: Option<(&[usize], usize)>,
    n_eff: f64,
) -> Vec<f64> {
    let meat;
    let factor = match clusters {
        Some((ids, g)) => {
            let mut sums = vec![0.0; g * p];
            for (i, &wi) in w.iter().enumerate() {
                let dst = &mut sums[ids[i] * p..(ids[i] + 1) * p];
                scores.add_row(i, wi, 1.0, dst);
            }
            // Hundreds of dummies have a value in few of the clusters each.
            let sums = if p >= 256 && scores.leaves_out_zeros() {
                DesignRows::of(&sums, g, p, 1)
            } else {
                DesignRows::all(&sums, g, p)
            };
            meat = sums.weighted_xtx(&vec![1.0; g]);
            let gf = g as f64;
            if g <= 1 { 0.0 } else { gf / (gf - 1.0) }
        }
        None => {
            let fw = weight_kind == Some(WeightKind::Frequency);
            let ci_w: Vec<f64> = if fw {
                w.to_vec()
            } else {
                w.iter().map(|&wi| wi * wi).collect()
            };
            meat = scores.weighted_xtx(&ci_w);
            if n_eff > 1.0 {
                n_eff / (n_eff - 1.0)
            } else {
                0.0
            }
        }
    };
    let count = clusters.map_or(w.len(), |(_, g)| g);
    let v = bread.around(&meat, p, factor, count);
    if clusters.is_some() && has_used_blocks() {
        let share = score_rounding(&v, bread.cells(), scores, w, p);
        // The correlations of such a coefficient are noise.
        if share > 1e-6 {
            doubt();
        }
        // The root of an eigenvalue moves by that much, and the limit is at most 1e-11 times their number.
        let root = (1e-11 * p as f64).sqrt();
        note_variance_rounding(variance_rounding() + 2.0 * root * share);
    }
    v
}

/// Outer-product-of-gradients variance `(sum c_i s_i s_i')^{-1}`.
pub(crate) fn opg_variance(
    p: usize,
    scores: &DesignRows<'_>,
    w: &[f64],
    weight_kind: Option<WeightKind>,
) -> Option<Vec<f64>> {
    let ci_w: Vec<f64> = if weight_kind == Some(WeightKind::Frequency) {
        w.to_vec()
    } else {
        w.iter().map(|&wi| wi * wi).collect()
    };
    Bread::of_information(&scores.weighted_xtx(&ci_w), p).map(Bread::into_cells)
}

// ---------------------------------------------------------------------------------------------
// Result assembly
// ---------------------------------------------------------------------------------------------

/// Insert a numeric `e()` scalar (non-finite values become missing `.`).
pub(crate) fn put(map: &mut BTreeMap<String, StataScalar>, key: &str, v: f64) {
    map.insert(
        key.to_string(),
        if v.is_finite() {
            StataScalar::from_f64(v)
        } else {
            StataScalar::Missing(StataMissing::Dot)
        },
    );
}

/// Insert string `e()` macros.
pub(crate) fn put_macros(map: &mut BTreeMap<String, String>, pairs: &[(&str, &str)]) {
    for (k, v) in pairs {
        map.insert((*k).to_string(), (*v).to_string());
    }
}

/// `e(wtype)` / `e(wexp)`.
pub(crate) fn put_weight_macros(map: &mut BTreeMap<String, String>, weight: Option<&WeightSpec>) {
    if let Some(w) = weight {
        map.insert("wtype".to_string(), w.kind.stata_name().to_string());
        map.insert("wexp".to_string(), w.stata_wexp());
    }
}

/// Scatter a solver-space `b` / `V` into the full stripe layout.
#[must_use]
pub(crate) fn embed(b: &[f64], v: &[f64], cols: &[usize], k_total: usize) -> (Vec<f64>, Vec<f64>) {
    let p = cols.len();
    let mut b_full = vec![0.0; k_total];
    let mut v_full = vec![0.0; k_total * k_total];
    for (a, &ca) in cols.iter().enumerate() {
        b_full[ca] = b[a];
        for (c, &cc) in cols.iter().enumerate() {
            v_full[ca * k_total + cc] = v[a * p + c];
        }
    }
    (b_full, v_full)
}

/// A `1 x k` row matrix with `c1..ck` column stripes and an `r1` row stripe.
#[must_use]
pub(crate) fn row_matrix(values: &[f64]) -> StataMatrix {
    StataMatrix::new(
        1,
        values.len(),
        vec![(String::new(), "r1".to_string())],
        (1..=values.len())
            .map(|i| (String::new(), format!("c{i}")))
            .collect(),
        values
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
    )
}

/// Effective observation count: the frequency-weight sum with `[fw]`, else the row count.
#[must_use]
pub(crate) fn effective_n(w: &[f64], rows: &[usize], kind: Option<WeightKind>) -> f64 {
    if kind == Some(WeightKind::Frequency) {
        rows.iter().map(|&i| w[i]).sum()
    } else {
        rows.len() as f64
    }
}

/// Text of a number the way Stata writes a category value into a label or stripe (`1`, `2.5`,
/// `-3`).
#[must_use]
pub(crate) fn fmt_value(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v}");
        s
    }
}

// ---------------------------------------------------------------------------------------------
// Jackknife VCE helpers (shared by `regress`, `probit`, `logit`, `logistic`)
// ---------------------------------------------------------------------------------------------

/// Base-estimator VCE mode selected under `vce(jackknife)` (from forwarded `vce(...)` layers or
/// standalone `hc2`/`hc3` on `regress`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JackknifeBaseVce {
    /// Default base VCE (`Ols` for `regress`, `Oim` for binary MLE; upgrades to `Robust` under `[pw]`).
    Default,
    /// Explicit `vce(ols)` (on `regress`) or `vce(oim)` (on binary MLE); rejects `[pw]` with `r(198)`.
    ExplicitModel,
    /// Explicit `vce(robust)`.
    Robust,
    /// Explicit `vce(hc2)` or standalone `hc2` (regress only).
    Hc2,
    /// Explicit `vce(hc3)` or standalone `hc3` (regress only; explicit `vce(hc3)` rejects `[pw]`).
    Hc3,
}

/// Parsed `vce(jackknife [, mse cluster(varlist) ...])` specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JackknifeOpts {
    pub mse: bool,
    /// Zero, one, or more cluster variable names from inner `vce(jackknife, cluster(...))`
    /// (resolved before sample construction).
    pub cluster: Vec<String>,
    /// Optional cluster variable token(s) supplied via `vce(jackknife) vce() vce(cluster ...)`
    /// (resolved via `resolve_vce_cluster_var`, clearing `e()` on resolution failure).
    pub vce_cluster: Option<Vec<String>>,
    /// Standalone `cluster(...)` specified alongside a `vce(cluster ...)` in the `vce()` chain
    /// (reconciled post-resolution: matching var succeeds, differing var returns `r(100)`).
    pub standalone_cluster: Option<String>,
    /// Outer `cluster(cvar)` or forwarded base `vce(cluster cvar)` combined with `vce(jackknife)`:
    /// when `Some(cvar)`, the base estimator itself runs clustered on `cvar` (excluding missing
    /// `cvar` rows from `e(sample)` and posting cluster-robust `e(V_modelbased)` and
    /// `log pseudolikelihood`). When `None`, inner `vce(jackknife, cluster(...))` leaves
    /// `e(sample)` unclustered and rejects missing cluster values on `e(sample)` with `r(459)`.
    pub base_cluster: Option<String>,
    /// True when `base_cluster` came from a forwarded `vce(cluster ...)` layer (uses
    /// `resolve_vce_cluster_var` and clears `e()` on error) rather than standalone `cluster(...)`.
    pub base_cluster_from_vce: bool,
    /// True when `base_cluster` applies only to the base estimator (`e(sample)` / `e(V_modelbased)`)
    /// without overriding `jk.cluster` (e.g., `regress` `cluster() cluster() cluster(cl)`,
    /// `logistic` `vce(jackknife) vce()^3 vce(cluster cl)`, or `vce(jackknife) vce() vce(cluster a) vce(cluster b)`).
    pub base_cluster_only: bool,
    /// Base-estimator VCE mode forwarded to the inner estimation command.
    pub base_vce: JackknifeBaseVce,
    /// True on `regress` when `base_vce` (`Hc2`/`Hc3`) came strictly from standalone `hc2`/`hc3`
    /// with no explicit `vce(...)` (so `[pw]` overrides it to `Robust` instead of keeping `Hc2`
    /// or rejecting `Hc3`).
    pub base_bare_hc_only: bool,
    /// True on `regress` when an explicit forwarded `vce(ols)` or `vce(hc3)` was specified under
    /// `vce(jackknife)` (even if standalone `hc2` later overrides `base_vce`), so `[pw]` rejects
    /// it with `r(198)` just like non-jackknife `regress`.
    pub base_explicit_pw_forbid: bool,
    /// Optional base-forwarded inner `vce(jackknife ...)` (e.g. `vce(jackknife)^3` or
    /// `vce(jackknife) vce() vce(jackknife, ...)`): base `e(V_modelbased)` is the inner jackknife
    /// `e(V)`, while outer jackknife replicates refit only `e(b)`.
    pub base_jackknife: Option<Box<JackknifeOpts>>,
    /// True when inner `logistic` peeled a leading empty `vce()` before an inner `vce(jackknife)`
    /// (e.g. `logistic ..., vce(jackknife) vce()^3 vce(jackknife, cluster(cl_g2))`), so an inner
    /// `PreRep` failure posts `e(cmd) = "logit"`.
    pub base_logistic_peeled_empty: bool,
    /// Deferred base-command option error (`(rc, msg)`) checked only after outer varlist,
    /// `e(sample)` (`if 0 -> r(2000)`), and inner cluster lookups pass (clears `e()`).
    pub deferred_base_err: Option<(i32, String)>,
}

impl JackknifeOpts {
    /// Innermost `JackknifeOpts` in a nested `base_jackknife` chain (or `self` if depth 1).
    pub(crate) fn leaf(&self) -> &Self {
        let mut cur = self;
        while let Some(inner) = cur.base_jackknife.as_deref() {
            cur = inner;
        }
        cur
    }

    /// Mutable reference to the innermost `JackknifeOpts` in a nested `base_jackknife` chain.
    pub(crate) fn leaf_mut(&mut self) -> &mut Self {
        let mut cur = self;
        while cur.base_jackknife.is_some() {
            cur = cur.base_jackknife.as_deref_mut().expect("checked is_some");
        }
        cur
    }

    /// Whether `self` or any nested `base_jackknife` layer requested `mse`.
    pub(crate) fn any_mse(&self) -> bool {
        let mut cur = Some(self);
        while let Some(node) = cur {
            if node.mse {
                return true;
            }
            cur = node.base_jackknife.as_deref();
        }
        false
    }

    /// Flatten a nested `base_jackknife` chain into `[outermost, ..., innermost]` with each
    /// element's `base_jackknife` cleared to `None`.
    pub(crate) fn into_chain(self) -> Vec<Self> {
        let mut out = Vec::new();
        let mut cur = Some(self);
        while let Some(mut node) = cur {
            let next = node.base_jackknife.take().map(|b| *b);
            out.push(node);
            cur = next;
        }
        out
    }

    /// Rebuild a nested `base_jackknife` chain from a non-empty `[outermost, ..., innermost]` vec.
    pub(crate) fn from_chain(chain: Vec<Self>) -> Self {
        let mut iter = chain.into_iter().rev();
        let mut acc = iter.next().expect("non-empty jackknife chain");
        for mut parent in iter {
            parent.base_jackknife = Some(Box::new(acc));
            acc = parent;
        }
        acc
    }
}

/// Validate Stata `syntax varlist [if] [in] [weight]` checks that run before `_vce_parse`:
/// - `if` / `in` row-selection parsing, variable lookup (`r(111)`), type mismatch (`r(109)`), and
///   `in` bounds (`r(198)`), without rejecting an empty sample (`if 0`).
/// - `[weight=exp]` expression parsing, variable lookup (`r(111)`), and numeric type (`r(109)`),
///   without rejecting negative/non-integer values (`r(401)`/`r(402)`).
///
/// The check draws no random numbers: the sample of `regress y x if runiform() < .5` comes from the
/// first draws of the stream.
pub(crate) fn validate_syntax_if_in_weight(
    session: &StataSession,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    weight: Option<&WeightSpec>,
) -> Result<(), SessionError> {
    session.without_drawing(|| check_syntax_if_in_weight(session, if_expr, in_range, weight))
}

fn check_syntax_if_in_weight(
    session: &StataSession,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    weight: Option<&WeightSpec>,
) -> Result<(), SessionError> {
    if if_expr.is_some() {
        let _ = crate::commands::eval_row_selection(session, if_expr, None)?;
    }
    if in_range.is_some() {
        let _ = crate::commands::eval_row_selection(session, None, in_range)?;
    }
    if let Some(w) = weight {
        let ast = crate::runtime::expr::parse_expr(&w.expr)?;
        let row = (session.dataset().n_obs() > 0).then_some(0);
        let _ = crate::runtime::expr::eval_expr(&ast, session, row)?.as_num()?;
    }
    Ok(())
}

/// Position of the last `.` at parenthesis depth 0 in `s`.
fn last_top_level_dot_pos(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut last = None;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => last = Some(idx),
            _ => {}
        }
    }
    last
}

/// If `s` has no top-level `#` and ends with a parenthesized group whose matching top-level
/// `(` is at index `open_idx` (`(a b)` or `<prefix>.(a b)`, including prefixes with balanced
/// parenthesized TS/factor arguments like `o.L(1/2).(a b)`), return `Some(open_idx)`.
fn outer_var_group_open_paren(s: &str) -> Option<usize> {
    if !s.ends_with(')') {
        return None;
    }
    let mut depth = 0usize;
    let mut last_open_at_zero: Option<usize> = None;
    let mut closed_last_at_end = false;
    for (idx, ch) in s.char_indices() {
        match ch {
            '#' if depth == 0 => return None,
            '(' => {
                if depth == 0 {
                    last_open_at_zero = Some(idx);
                    closed_last_at_end = false;
                }
                depth += 1;
            }
            ')' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
                if depth == 0 && idx + 1 == s.len() {
                    closed_last_at_end = true;
                }
            }
            _ => {}
        }
    }
    if depth != 0 || !closed_last_at_end {
        return None;
    }
    let oi = last_open_at_zero?;
    if oi == 0 || s.as_bytes()[oi - 1] == b'.' {
        Some(oi)
    } else {
        None
    }
}

/// Split `s` on `.` at parenthesis depth 0.
fn split_top_level_dots(s: &str) -> Vec<&str> {
    let mut segs = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => {
                segs.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    segs.push(&s[start..]);
    segs
}

/// Parse a dot-separated operator prefix strictly as continuous / bare-omit / time-series
/// operators (`c`, bare `o`, and `L`/`F`/`D`/`S` with optional order digits or balanced
/// `(numlist)`). Returns `Some((cleaned_without_bare_o, had_bare_o))` only when the *entire*
/// prefix consists exclusively of those operators, and `None` if any segment contains a
/// categorical/level factor operator (`i`, `b`, `n`, leading digit, `o1`, `o(1 2)`, etc.) or
/// malformed syntax.
fn parse_cont_ts_prefix(prefix_ops: &str) -> Option<(String, bool)> {
    if prefix_ops.is_empty() {
        return None;
    }
    let segs = split_top_level_dots(prefix_ops);
    let mut had_bare_o = false;
    let mut kept_segs: Vec<String> = Vec::with_capacity(segs.len());
    for seg in segs {
        if seg.is_empty() {
            return None;
        }
        let bytes = seg.as_bytes();
        let mut i = 0usize;
        let mut cleaned_seg = String::with_capacity(seg.len());
        while i < bytes.len() {
            match bytes[i] {
                b'c' | b'C' => {
                    cleaned_seg.push(bytes[i] as char);
                    i += 1;
                }
                b'o' | b'O' => {
                    if matches!(bytes.get(i + 1), Some(b'('))
                        || bytes.get(i + 1).is_some_and(u8::is_ascii_digit)
                    {
                        return None;
                    }
                    had_bare_o = true;
                    i += 1;
                }
                b'l' | b'L' | b'f' | b'F' | b'd' | b'D' | b's' | b'S' => {
                    cleaned_seg.push(bytes[i] as char);
                    i += 1;
                    if bytes.get(i) == Some(&b'(') {
                        let start = i;
                        let mut depth = 0usize;
                        let mut matched = false;
                        while i < bytes.len() {
                            match bytes[i] {
                                b'(' => depth += 1,
                                b')' => {
                                    depth -= 1;
                                    i += 1;
                                    if depth == 0 {
                                        matched = true;
                                        break;
                                    }
                                    continue;
                                }
                                _ => {}
                            }
                            i += 1;
                        }
                        if !matched {
                            return None;
                        }
                        cleaned_seg.push_str(&seg[start..i]);
                    } else {
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            cleaned_seg.push(bytes[i] as char);
                            i += 1;
                        }
                    }
                }
                _ => return None,
            }
        }
        if !cleaned_seg.is_empty() {
            kept_segs.push(cleaned_seg);
        }
    }
    Some((kept_segs.join("."), had_bare_o))
}

/// True when any top-level dot segment of `ops` contains a time-series operator (`L`/`F`/`D`/`S`).
fn ops_has_ts(ops: &str) -> bool {
    for seg in split_top_level_dots(ops) {
        if let Some((cleaned, _)) = parse_cont_ts_prefix(seg) {
            let mut depth = 0usize;
            for ch in cleaned.chars() {
                match ch {
                    '(' => depth += 1,
                    ')' => depth = depth.saturating_sub(1),
                    c if depth == 0 && matches!(c.to_ascii_lowercase(), 'l' | 'f' | 'd' | 's') => {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// True when `ops` is a pure continuous/TS prefix whose first non-TS operator segment carries
/// bare `o` without `c` (`o`, `o.L`, `L.o`, `o.c`, `oL2`), which yields `r(101)` rather than
/// `r(198)` on leading operated wildcards/ranges under `vce(jackknife)`.
fn ops_leads_with_bare_o(ops: &str) -> bool {
    if parse_cont_ts_prefix(ops).is_none() {
        return false;
    }
    for seg in split_top_level_dots(ops) {
        let Some((cleaned, had_o)) = parse_cont_ts_prefix(seg) else {
            return false;
        };
        let mut depth = 0usize;
        let mut seg_has_c = false;
        for ch in cleaned.chars() {
            match ch {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                'c' | 'C' if depth == 0 => {
                    seg_has_c = true;
                    break;
                }
                _ => {}
            }
        }
        if seg_has_c {
            return false;
        }
        if had_o {
            return true;
        }
    }
    false
}

/// True when `piece` is a dotted multi-variable parenthesized group (`c.(a b)`, `o.(a b)`,
/// `L.(a b)`), which Stata 19.5 rejects with `r(132)` in `depvar` position under `vce(jackknife)`.
fn is_dotted_multi_var_group(piece: &str) -> bool {
    let Some(oi) = outer_var_group_open_paren(piece) else {
        return false;
    };
    if oi == 0 {
        return false;
    }
    let inner = piece[oi + 1..piece.len() - 1].trim();
    inner.contains(char::is_whitespace)
}

/// Normalize dot-separated bare-`o` + single-level factor prefixes (`o.1`, `1.o`, `o.1.L`,
/// `L.o.1`, `1.o.L`) into compact omitted-level form (`1o`, `1o.L`) so `parse_factor_varlist`
/// emits Stata's `1o.<var>` / `1oL.<var>` omitted columns rather than rejecting the dotted form.
fn normalize_dotted_level_omit(prefix_ops: &str) -> Option<String> {
    let segs = split_top_level_dots(prefix_ops);
    if segs.len() < 2 {
        return None;
    }
    let mut level_seg: Option<&str> = None;
    let mut had_o = false;
    let mut ts_segs: Vec<String> = Vec::new();
    for seg in segs {
        if seg.is_empty() {
            return None;
        }
        if seg.bytes().all(|b| b.is_ascii_digit()) {
            if level_seg.is_some() {
                return None;
            }
            level_seg = Some(seg);
            continue;
        }
        let (cleaned, seg_had_o) = parse_cont_ts_prefix(seg)?;
        let mut depth = 0usize;
        for ch in cleaned.chars() {
            match ch {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                'c' | 'C' if depth == 0 => return None,
                _ => {}
            }
        }
        had_o |= seg_had_o;
        if !cleaned.is_empty() {
            ts_segs.push(cleaned);
        }
    }
    if !had_o {
        return None;
    }
    let lvl = level_seg?;
    let mut out = Vec::with_capacity(1 + ts_segs.len());
    out.push(format!("{lvl}o"));
    out.extend(ts_segs);
    Some(out.join("."))
}

/// Strip bare continuous/TS `o.` on a member inside a dotted continuous/TS variable group
/// (`c.(o.z1 z2)`, `L.(c.o.x co.t)`, `o.(o.z1 z2)`), preserving factor-level omits (`c.(1o.g1)`).
fn strip_bare_o_inside_cont_group(member: &str) -> (String, bool) {
    if let Some(oi) = outer_var_group_open_paren(member) {
        if oi == 0 {
            let inner = &member[1..member.len() - 1];
            if let Ok(sub) = crate::estimation::factor::split_varlist_tokens(inner) {
                let mut changed = false;
                let mut out = Vec::with_capacity(sub.len());
                for s in sub {
                    let (ns, ch) = strip_bare_o_inside_cont_group(&s);
                    changed |= ch;
                    out.push(ns);
                }
                if changed {
                    return (format!("({})", out.join(" ")), true);
                }
            }
            return (member.to_string(), false);
        }
        return match strip_bare_o_on_var_group(member) {
            Cow::Borrowed(_) => (member.to_string(), false),
            Cow::Owned(s) => (s, true),
        };
    }
    if !member.contains('#')
        && let Some(dot) = last_top_level_dot_pos(member)
    {
        let (m_ops, m_var) = (&member[..dot], &member[dot + 1..]);
        if let Some((cleaned_m_ops, true)) = parse_cont_ts_prefix(m_ops) {
            let rewritten = if cleaned_m_ops.is_empty() {
                m_var.to_string()
            } else {
                format!("{cleaned_m_ops}.{m_var}")
            };
            return (rewritten, true);
        }
        if let Some(norm) = normalize_dotted_level_omit(m_ops) {
            return (format!("{norm}.{m_var}"), true);
        }
    }
    (member.to_string(), false)
}

/// The outcome under `vce(jackknife)`, which Stata 19.5 refuses for a bare `o.` in front of a group
/// too: `o.(y)` counts as `o.y` here, and as `y` in a list of covariates. So does `(o.(y) x)`, where
/// the first name is the outcome.
fn parse_jackknife_outcome(piece: &str) -> Result<ParsedTermList, SessionError> {
    let mut parsed = parse_factor_varlist(piece)?;
    let first = parsed.terms.first_mut().map(|term| &mut term.atoms[..]);
    if let Some([crate::estimation::factor::FactorAtom::Continuous { omitted, .. }]) = first
        && is_first_omitted(piece)
    {
        *omitted = true;
    }
    Ok(parsed)
}

/// Whether the first name in the nested groups has a bare `o.` before it or before a group around it.
fn is_first_omitted(piece: &str) -> bool {
    let first = (outer_var_group_open_paren(piece) == Some(0))
        .then(|| {
            crate::estimation::factor::split_varlist_tokens(&piece[1..piece.len() - 1])
                .ok()?
                .into_iter()
                .next()
        })
        .flatten();
    match first {
        Some(first) => is_first_omitted(first.trim()),
        None => strip_bare_o_inside_cont_group(piece).1,
    }
}

/// Black-box Stata 19.5 (`fvexpand`): when the *entire* dotted prefix before `.(...)` consists
/// strictly of continuous/TS operators (`o`, `c`, `L`/`F`/`D`/`S` with optional order digits or
/// `(numlist)`), bare `o.` on the group prefix and on inner continuous/TS members is stripped
/// (`o.(x z)`, `oL2.(z1 z2)`, `o.L(1/2).(z1 z2)`, `c.(o.z1 z2)`, `L.(c.o.x co.t)`), while
/// categorical/level prefixes (`o.i.(g1 g2)`, `o.ib2.(g1 g2)`, `o(1 2).(g1 g2)`), inner level
/// omits (`c.(1o.g1)`), and unprefixed groups (`(o.yb x1)`) remain untouched, and dot-separated
/// level omits (`o.1.(g1 g2)`, `1.o.(g1 g2)`, `o.1.g1`) normalize to omitted-level `1o.*`.
fn strip_bare_o_on_var_group(piece: &str) -> Cow<'_, str> {
    if let Some(oi) = outer_var_group_open_paren(piece) {
        if oi == 0 {
            return Cow::Borrowed(piece);
        }
        let prefix_ops = &piece[..oi - 1];
        if let Some(norm) = normalize_dotted_level_omit(prefix_ops) {
            return Cow::Owned(format!("{norm}.{}", &piece[oi..]));
        }
        let Some((cleaned_prefix, prefix_had_o)) = parse_cont_ts_prefix(prefix_ops) else {
            return Cow::Borrowed(piece);
        };
        let inner = &piece[oi + 1..piece.len() - 1];
        // Products keep it: `o.(c.x#c.z)` is `co.x#co.z`. The parser knows the rest.
        if inner.contains('#') {
            return Cow::Borrowed(piece);
        }
        let mut inner_changed = false;
        let new_inner = match crate::estimation::factor::split_varlist_tokens(inner) {
            Ok(members) => {
                let mut out = Vec::with_capacity(members.len());
                for m in members {
                    let (nm, ch) = strip_bare_o_inside_cont_group(&m);
                    inner_changed |= ch;
                    out.push(nm);
                }
                out.join(" ")
            }
            Err(_) => inner.to_string(),
        };
        if !prefix_had_o && !inner_changed {
            return Cow::Borrowed(piece);
        }
        return if cleaned_prefix.is_empty() {
            Cow::Owned(format!("({new_inner})"))
        } else {
            Cow::Owned(format!("{cleaned_prefix}.({new_inner})"))
        };
    }
    if !piece.contains('#')
        && let Some(dot) = last_top_level_dot_pos(piece)
    {
        let (ops, tail) = (&piece[..dot], &piece[dot + 1..]);
        if let Some(norm) = normalize_dotted_level_omit(ops) {
            return Cow::Owned(format!("{norm}.{tail}"));
        }
    }
    Cow::Borrowed(piece)
}

/// Resolve a single variable name/abbreviation to its column index in `dataset` (no wildcards).
fn resolve_range_endpoint_index(
    dataset: &crate::dataset::StataDataset,
    raw: &str,
) -> Result<usize, SessionError> {
    if raw.is_empty() || raw.contains(['*', '?', '~', '(', ')', '.', '#']) {
        return Err(SessionError::runtime(
            111,
            format!("variable {raw} not found"),
        ));
    }
    let vars = dataset.variables();
    if let Some(pos) = vars.iter().position(|v| v.name == raw) {
        return Ok(pos);
    }
    let mut found: Option<usize> = None;
    for (idx, v) in vars.iter().enumerate() {
        if v.name.starts_with(raw) {
            if found.is_some() {
                return Err(SessionError::runtime(
                    111,
                    format!("{raw} ambiguous abbreviation"),
                ));
            }
            found = Some(idx);
        }
    }
    found.ok_or_else(|| SessionError::runtime(111, format!("variable {raw} not found")))
}

/// Resolve a forward variable range `a-b`, rejecting missing endpoints or reversed order with
/// `r(111)` (Stata 19.5 rejects reversed ranges such as `(yb-x)` or `L.z2-z1` under
/// `vce(jackknife)`).
fn resolve_forward_range(
    dataset: &crate::dataset::StataDataset,
    range_tok: &str,
) -> Result<Vec<String>, SessionError> {
    let Some((start_name, end_name)) = range_tok.split_once('-') else {
        return crate::commands::resolve_varlist(dataset, range_tok, false);
    };
    if start_name.is_empty() || end_name.is_empty() || end_name.contains('-') {
        return Err(SessionError::runtime(
            111,
            format!("variable {range_tok} not found"),
        ));
    }
    let s_idx = resolve_range_endpoint_index(dataset, start_name)?;
    let e_idx = resolve_range_endpoint_index(dataset, end_name)?;
    if s_idx > e_idx {
        return Err(SessionError::runtime(
            111,
            format!("variables {range_tok} out of order"),
        ));
    }
    Ok(dataset.variables()[s_idx..=e_idx]
        .iter()
        .map(|v| v.name.clone())
        .collect())
}

/// Validate an operated `_all`, wildcard (`*`/`?`/`~`), or `-` range in the leading (`depvar`)
/// token under `vce(jackknife)` against Stata 19.5's exact precedence (`r(111)` / `r(109)` /
/// `r(101)` / `r(198)`), preserving prior `e()`.
fn validate_jackknife_leading_operated_pattern(
    dataset: &crate::dataset::StataDataset,
    ops: &str,
    tail: &str,
) -> Result<(), SessionError> {
    let is_cat_factor = parse_cont_ts_prefix(ops).is_none();
    let has_ts = ops_has_ts(ops);
    let op_err = || {
        if ops_leads_with_bare_o(ops) {
            SessionError::runtime(101, "omit operator not allowed on dependent variable")
        } else {
            SessionError::syntax("dependent variable may not contain factor operators")
        }
    };
    if tail == "_all" {
        let has_str = dataset
            .variables()
            .iter()
            .any(|v| !v.storage_type().is_numeric());
        if (is_cat_factor || has_ts) && has_str {
            return Err(SessionError::type_mismatch(
                "factor-variable may not be a string variable",
            ));
        }
        if is_cat_factor {
            return Err(SessionError::syntax(
                "dependent variable may not contain factor operators",
            ));
        }
        return Err(SessionError::runtime(111, "variable _all not found"));
    }
    if tail.contains(['*', '?', '~']) {
        let matches = crate::commands::resolve_varlist(dataset, tail, false)?;
        if matches.len() == 1 {
            let vname = &matches[0];
            if dataset
                .variable(vname)
                .is_some_and(|v| !v.storage_type().is_numeric())
            {
                return Err(SessionError::type_mismatch(format!(
                    "factor-variable {vname} may not be a string variable"
                )));
            }
            if has_ts && dataset.ts_var().is_none() {
                return Err(SessionError::runtime(111, "time variable not set"));
            }
            return Err(op_err());
        }
        let any_str = matches.iter().any(|v| {
            dataset
                .variable(v)
                .is_some_and(|col| !col.storage_type().is_numeric())
        });
        if (is_cat_factor || has_ts) && any_str {
            return Err(SessionError::type_mismatch(
                "factor-variable may not be a string variable",
            ));
        }
        if is_cat_factor {
            return Err(SessionError::syntax(
                "dependent variable may not contain factor operators",
            ));
        }
        return Err(SessionError::runtime(
            111,
            format!("variable {tail} not found"),
        ));
    }
    if tail.contains('-') {
        let vars = resolve_forward_range(dataset, tail)?;
        if let Some(first) = vars.first()
            && dataset
                .variable(first)
                .is_some_and(|col| !col.storage_type().is_numeric())
        {
            return Err(SessionError::type_mismatch(format!(
                "factor-variable {first} may not be a string variable"
            )));
        }
        let any_str = vars.iter().any(|v| {
            dataset
                .variable(v)
                .is_some_and(|col| !col.storage_type().is_numeric())
        });
        if (is_cat_factor || has_ts) && any_str {
            return Err(SessionError::type_mismatch(
                "factor-variable may not be a string variable",
            ));
        }
        if has_ts && dataset.ts_var().is_none() {
            return Err(SessionError::runtime(111, "time variable not set"));
        }
        return Err(op_err());
    }
    Ok(())
}

/// Validate the raw leading (`depvar`-position) token under `vce(jackknife)` before `_all` /
/// wildcard / range expansion:
/// - Unoperated leading ranges (`z2-z1`, `(yb-x)`): enforce forward dataset order (`r(111)`).
/// - Dotted multi-var groups (`c.(nosuch z2)`, `i.(s1 x)`, `c.(u nosuch)`): validate the first
///   member (`r(111)` missing, `r(109)` categorical op on string), then fail with `r(132)`.
/// - Leading operated `_all`, wildcards (`L.z*`, `L.uniq_*`, `o.uniq_*`), and ranges (`L.z1-z3`,
///   `c.(u-x)`): reject with Stata 19.5's exact `r(111)` / `r(109)` / `r(101)` / `r(198)`.
fn validate_jackknife_leading_raw_token(
    dataset: &crate::dataset::StataDataset,
    raw_tok: &str,
) -> Result<(), SessionError> {
    if raw_tok.contains('#') {
        return Ok(());
    }
    // Unoperated plain range `a-b`.
    if !raw_tok.contains(['.', '(', ')']) && raw_tok.contains('-') {
        let _ = resolve_forward_range(dataset, raw_tok)?;
        return Ok(());
    }
    // Outer parenthesized group: `( ... )` or `<ops>.( ... )`.
    if let Some(oi) = outer_var_group_open_paren(raw_tok) {
        let inner = raw_tok[oi + 1..raw_tok.len() - 1].trim();
        let members = crate::estimation::factor::split_varlist_tokens(inner)?;
        if oi == 0 {
            for m in members {
                if !m.contains(['.', '#', '(', ')']) && m.contains('-') {
                    let _ = resolve_forward_range(dataset, &m)?;
                }
            }
            return Ok(());
        }
        let ops = &raw_tok[..oi - 1];
        if members.len() >= 2 {
            let m1 = &members[0];
            let is_cat_factor = parse_cont_ts_prefix(ops).is_none();
            if m1 == "_all" {
                return validate_jackknife_leading_operated_pattern(dataset, ops, "_all");
            }
            if !m1.contains(['(', ')', '#']) && m1.contains(['*', '?', '~']) {
                let matches = crate::commands::resolve_varlist(dataset, m1, false)?;
                if is_cat_factor
                    && matches.first().is_some_and(|v| {
                        dataset
                            .variable(v)
                            .is_some_and(|col| !col.storage_type().is_numeric())
                    })
                {
                    return Err(SessionError::type_mismatch(
                        "factor-variable may not be a string variable",
                    ));
                }
                return Err(SessionError::runtime(132, "too many '(' or '['"));
            }
            if !m1.contains(['(', ')', '#', '.']) && m1.contains('-') {
                let vars = resolve_forward_range(dataset, m1)?;
                if is_cat_factor
                    && vars.first().is_some_and(|v| {
                        dataset
                            .variable(v)
                            .is_some_and(|col| !col.storage_type().is_numeric())
                    })
                {
                    return Err(SessionError::type_mismatch(
                        "factor-variable may not be a string variable",
                    ));
                }
                return Err(SessionError::runtime(132, "too many '(' or '['"));
            }
            let var_part = match last_top_level_dot_pos(m1) {
                Some(dot) => &m1[dot + 1..],
                None => m1.as_str(),
            };
            let resolved = crate::estimation::factor::resolve_term_abbrevs(dataset, var_part);
            let Some(col) = dataset.variable(&resolved) else {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {var_part} not found"),
                ));
            };
            if is_cat_factor && !col.storage_type().is_numeric() {
                return Err(SessionError::type_mismatch(format!(
                    "factor-variable {resolved} may not be a string variable"
                )));
            }
            return Err(SessionError::runtime(132, "too many '(' or '['"));
        }
        if members.len() == 1 {
            let tail = &members[0];
            if tail == "_all"
                || (!tail.contains(['(', ')', '#', '.']) && tail.contains(['*', '?', '~', '-']))
            {
                return validate_jackknife_leading_operated_pattern(dataset, ops, tail);
            }
        }
        return Ok(());
    }
    // Dotted non-group `<ops>.<tail>`.
    if let Some(dot) = last_top_level_dot_pos(raw_tok) {
        let (ops, tail) = (&raw_tok[..dot], &raw_tok[dot + 1..]);
        if tail == "_all" || (!tail.contains(['(', ')']) && tail.contains(['*', '?', '~', '-'])) {
            return validate_jackknife_leading_operated_pattern(dataset, ops, tail);
        }
    }
    Ok(())
}

/// Expand `_all` anywhere in a varlist token (`_all`, `o._all`, `c._all`, `L._all`, `o.(_all)`,
/// `c.(_all)`, `i.g#c._all`) against `dataset`, leaving tokens that do not contain standalone
/// `_all` untouched.
fn expand_all_in_token(
    dataset: &crate::dataset::StataDataset,
    tok: &str,
) -> Result<String, SessionError> {
    if !tok.contains("_all") {
        return Ok(tok.to_string());
    }
    if tok == "_all" {
        return Ok(crate::commands::resolve_varlist(dataset, "_all", false)?.join(" "));
    }
    // Check for top-level `#` / `##` interactions first.
    let mut has_top_hash = false;
    let mut depth = 0usize;
    for ch in tok.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '#' if depth == 0 => {
                has_top_hash = true;
                break;
            }
            _ => {}
        }
    }
    if has_top_hash {
        let bytes = tok.as_bytes();
        let mut out = String::with_capacity(tok.len());
        let mut start = 0usize;
        let mut i = 0usize;
        let mut d = 0usize;
        let expand_comp = |comp: &str, buf: &mut String| -> Result<(), SessionError> {
            if comp == "_all" {
                let vars = crate::commands::resolve_varlist(dataset, "_all", false)?;
                if vars.len() == 1 {
                    buf.push_str(&vars[0]);
                } else {
                    buf.push_str(&format!("({})", vars.join(" ")));
                }
                return Ok(());
            }
            if let Some(dot) = last_top_level_dot_pos(comp)
                && &comp[dot + 1..] == "_all"
            {
                let ops = &comp[..dot];
                let vars = crate::commands::resolve_varlist(dataset, "_all", false)?;
                if vars.len() == 1 {
                    buf.push_str(&format!("{ops}.{}", vars[0]));
                } else {
                    buf.push_str(&format!("{ops}.({})", vars.join(" ")));
                }
                return Ok(());
            }
            buf.push_str(&expand_all_in_token(dataset, comp)?);
            Ok(())
        };
        while i < bytes.len() {
            match bytes[i] {
                b'(' => {
                    d += 1;
                    i += 1;
                }
                b')' => {
                    d = d.saturating_sub(1);
                    i += 1;
                }
                b'#' if d == 0 => {
                    expand_comp(&tok[start..i], &mut out)?;
                    if bytes.get(i + 1) == Some(&b'#') {
                        out.push_str("##");
                        i += 2;
                    } else {
                        out.push('#');
                        i += 1;
                    }
                    start = i;
                }
                _ => i += 1,
            }
        }
        expand_comp(&tok[start..], &mut out)?;
        return Ok(out);
    }
    if let Some(oi) = outer_var_group_open_paren(tok) {
        let prefix = &tok[..oi];
        let inner = &tok[oi + 1..tok.len() - 1];
        let mut expanded_members = Vec::new();
        for m in crate::estimation::factor::split_varlist_tokens(inner)? {
            expanded_members.push(expand_all_in_token(dataset, &m)?);
        }
        return Ok(format!("{prefix}({})", expanded_members.join(" ")));
    }
    if let Some(dot) = last_top_level_dot_pos(tok)
        && &tok[dot + 1..] == "_all"
    {
        let ops = &tok[..dot];
        let vars = crate::commands::resolve_varlist(dataset, "_all", false)?;
        return Ok(vars
            .into_iter()
            .map(|v| format!("{ops}.{v}"))
            .collect::<Vec<_>>()
            .join(" "));
    }
    Ok(tok.to_string())
}

/// Output of [`parse_and_validate_varlist_ltr`] / [`parse_and_validate_varlist_ltr_no_ts`].
pub(crate) struct ParsedVarlistLtr {
    pub(crate) dep_term: crate::estimation::factor::InteractionTerm,
    pub(crate) rhs: ParsedTermList,
    pub(crate) all_vars: Vec<String>,
}

/// Extract `(canonical_depvar, depvar_omitted)` from the leading `dep_term` popped by
/// [`parse_and_validate_varlist_ltr`] / [`parse_and_validate_varlist_ltr_no_ts`].
///
/// - Rejects interactions (`#`) and categorical factor atoms (`i.`, `1.`, `ib*.`) with `r(198)`.
/// - Under `vce(jackknife)`: rejects explicit `c.` (`c.y`, `c.L.y`, `co.y`) with `r(198)` and
///   bare `o.` (`o.y`, `o.L.y`, `o.(y)`) with `r(101)`, while accepting plain and TS-operated
///   continuous variables (`y`, `L.y`, `L(1).y`, `(y x)`).
/// - Outside `vce(jackknife)`: accepts bare `o.` as `depvar_omitted = true` when
///   `allow_omitted_dep` is true (`regress`), and rejects it with `r(101)` otherwise (`probit` /
///   `logit` / `logistic`).
pub(crate) fn extract_depvar_from_term(
    term: &crate::estimation::factor::InteractionTerm,
    is_jackknife: bool,
    allow_omitted_dep: bool,
) -> Result<(String, bool), SessionError> {
    if term.atoms.len() != 1 {
        return Err(SessionError::syntax(
            "dependent variable may not contain factor operators",
        ));
    }
    match &term.atoms[0] {
        crate::estimation::factor::FactorAtom::Continuous {
            var,
            explicit_c,
            omitted,
        } => {
            let canon = crate::dataset::ts_ops::canonical_term(var);
            if is_jackknife && *explicit_c {
                return Err(SessionError::syntax(
                    "dependent variable may not contain factor operators",
                ));
            }
            if *omitted {
                if !is_jackknife && allow_omitted_dep {
                    return Ok((canon, true));
                }
                return Err(SessionError::runtime(
                    101,
                    format!("omit operator not allowed on dependent variable `{canon}`"),
                ));
            }
            Ok((canon, false))
        }
        crate::estimation::factor::FactorAtom::Factor { .. }
        | crate::estimation::factor::FactorAtom::SingleLevel { .. } => Err(SessionError::syntax(
            "dependent variable may not contain factor operators",
        )),
    }
}

/// Left-to-right parse, wildcard/range/`_all` expansion, TS materialization, existence check
/// (`r(111)`), and string-type validation (`r(109)`) for `regress` / `probit` / `logit` /
/// `logistic` varlists.
///
/// Expands full-varlist wildcards, ranges, operated `_all`, parenthesized groups (`c.(y x1)`,
/// `o.(y x1)`, `L.(y x1)`, `(y x1)`), and TS numlists (`L(0/2).y`, `L(1/2).y`, `o.L(1).y`)
/// BEFORE popping the first expanded [`InteractionTerm`] as `dep_term` and shifting any remaining
/// expanded terms onto `rhs`.
pub(crate) fn parse_and_validate_varlist_ltr(
    session: &mut StataSession,
    varlist: &str,
    is_jackknife: bool,
) -> Result<ParsedVarlistLtr, SessionError> {
    let raw_tokens = crate::estimation::factor::split_varlist_tokens(varlist)?;
    if raw_tokens.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let mut dep_term: Option<crate::estimation::factor::InteractionTerm> = None;
    let mut rhs_terms = Vec::new();
    let mut all_vars = Vec::new();
    let mut seen_vars = std::collections::HashSet::new();
    for (raw_idx, raw_tok) in raw_tokens.into_iter().enumerate() {
        if is_jackknife && raw_idx == 0 {
            validate_jackknife_leading_raw_token(session.dataset(), &raw_tok)?;
        }
        let tok_all = expand_all_in_token(session.dataset(), &raw_tok)?;
        let expanded = expand_plain_wildcards(session.dataset(), &tok_all)?;
        let pieces = crate::estimation::factor::split_varlist_tokens(&expanded)?;
        for piece in pieces {
            if is_jackknife && dep_term.is_none() && is_dotted_multi_var_group(&piece) {
                return Err(SessionError::runtime(132, "too many '(' or '['"));
            }
            let parsed = if is_jackknife && dep_term.is_none() {
                parse_jackknife_outcome(&piece)?
            } else {
                parse_factor_varlist(&strip_bare_o_on_var_group(&piece))?
            };
            let refs = parsed.referenced_variables();
            materialize_ts_columns(session, &refs)?;
            let is_dep_piece = dep_term.is_none();
            let check_op_string_dep =
                is_jackknife && is_dep_piece && piece.contains('.') && !piece.contains('#');
            for (t_idx, term) in parsed.terms.iter().enumerate() {
                let op_str_dep = check_op_string_dep && t_idx == 0;
                for atom in &term.atoms {
                    let var = atom.var_name();
                    let Some(col) = session.dataset().variable(var) else {
                        return Err(SessionError::runtime(
                            111,
                            format!("variable {var} not found"),
                        ));
                    };
                    if (atom.is_factor() || op_str_dep) && !col.storage_type().is_numeric() {
                        return Err(SessionError::type_mismatch(format!(
                            "factor-variable {var} may not be a string variable"
                        )));
                    }
                    if seen_vars.insert(var.to_string()) {
                        all_vars.push(var.to_string());
                    }
                }
            }
            for term in parsed.terms {
                if dep_term.is_none() {
                    dep_term = Some(term);
                } else {
                    rhs_terms.push(term);
                }
            }
        }
    }
    let Some(dep_term) = dep_term else {
        return Err(SessionError::runtime(100, "varlist required"));
    };
    Ok(ParsedVarlistLtr {
        dep_term,
        rhs: ParsedTermList { terms: rhs_terms },
        all_vars,
    })
}

/// Immutable non-TS counterpart to [`parse_and_validate_varlist_ltr`] for `try_compile_regress_plan`:
/// returns `Ok(None)` as soon as any token references a time-series column so the caller falls back
/// to full TS-materializing execution.
pub(crate) fn parse_and_validate_varlist_ltr_no_ts(
    dataset: &crate::dataset::StataDataset,
    varlist: &str,
    is_jackknife: bool,
) -> Result<Option<ParsedVarlistLtr>, SessionError> {
    let raw_tokens = crate::estimation::factor::split_varlist_tokens(varlist)?;
    if raw_tokens.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let mut dep_term: Option<crate::estimation::factor::InteractionTerm> = None;
    let mut rhs_terms = Vec::new();
    let mut all_vars = Vec::new();
    let mut seen_vars = std::collections::HashSet::new();
    for (raw_idx, raw_tok) in raw_tokens.into_iter().enumerate() {
        if is_jackknife && raw_idx == 0 {
            validate_jackknife_leading_raw_token(dataset, &raw_tok)?;
        }
        let tok_all = expand_all_in_token(dataset, &raw_tok)?;
        let expanded = expand_plain_wildcards(dataset, &tok_all)?;
        let pieces = crate::estimation::factor::split_varlist_tokens(&expanded)?;
        for piece in pieces {
            if is_jackknife && dep_term.is_none() && is_dotted_multi_var_group(&piece) {
                return Err(SessionError::runtime(132, "too many '(' or '['"));
            }
            let parsed = if is_jackknife && dep_term.is_none() {
                parse_jackknife_outcome(&piece)?
            } else {
                parse_factor_varlist(&strip_bare_o_on_var_group(&piece))?
            };
            let refs = parsed.referenced_variables();
            if refs.iter().any(|v| is_ts_column_name(v)) {
                return Ok(None);
            }
            let is_dep_piece = dep_term.is_none();
            let check_op_string_dep =
                is_jackknife && is_dep_piece && piece.contains('.') && !piece.contains('#');
            for (t_idx, term) in parsed.terms.iter().enumerate() {
                let op_str_dep = check_op_string_dep && t_idx == 0;
                for atom in &term.atoms {
                    let var = atom.var_name();
                    let Some(col) = dataset.variable(var) else {
                        return Err(SessionError::runtime(
                            111,
                            format!("variable {var} not found"),
                        ));
                    };
                    if (atom.is_factor() || op_str_dep) && !col.storage_type().is_numeric() {
                        return Err(SessionError::type_mismatch(format!(
                            "factor-variable {var} may not be a string variable"
                        )));
                    }
                    if seen_vars.insert(var.to_string()) {
                        all_vars.push(var.to_string());
                    }
                }
            }
            for term in parsed.terms {
                if dep_term.is_none() {
                    dep_term = Some(term);
                } else {
                    rhs_terms.push(term);
                }
            }
        }
    }
    let Some(dep_term) = dep_term else {
        return Err(SessionError::runtime(100, "varlist required"));
    };
    Ok(Some(ParsedVarlistLtr {
        dep_term,
        rhs: ParsedTermList { terms: rhs_terms },
        all_vars,
    }))
}

/// Command family for Stata's multi-`vce()` layer peeling (`regress`, `probit`/`logit`, `logistic`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VceCmdKind {
    Regress,
    ProbitOrLogit,
    Logistic,
}

/// Result of peeling one or more `vce(...)` options in command-line order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ParsedLayerVce {
    /// No `vce(...)` or empty `vce()` layer(s) only -> command default (`Ols` / `Oim`).
    Default,
    /// Explicit `vce(ols)` (`regress`) or `vce(oim)` (binary MLE).
    ExplicitModel,
    /// `vce(robust)`.
    Robust,
    /// `vce(hc2)` (`regress` only).
    Hc2,
    /// `vce(hc3)` (`regress` only).
    Hc3,
    /// `vce(hc2 <raw> [, dfadjust])` or `vce(hc3 ...)` (`regress` only).
    ClusterHc(ClusterHc),
    /// `vce(cluster <raw>)`.
    Cluster(String),
    /// Binary MLE `vce() vce(robust | cluster <raw>)` (`logistic` `vce()^2 ...`): defers `r(198)`
    /// (clearing `e()`) until after varlist, weight, cluster-var lookup, and sample checks.
    DeferredBinaryVceConflict(Option<String>),
    /// `vce(jackknife ...)` with any peeled jackknife/base VCE layers attached.
    Jackknife(JackknifeOpts),
}

/// Error returned by [`peel_vce_layers`] together with whether Stata 19.5 clears prior `e()`.
pub(crate) struct VceLayerError {
    pub err: SessionError,
    pub clear_e: bool,
}

/// Distinguishes pre-replication jackknife setup errors (missing cluster values `r(459)`,
/// `G < 3` `r(459)`, or varying `[fw]` within cluster `r(198)` — where Stata 19.5 leaves the
/// newly fitted base model active in `e()`) from post-replication failures (`n_reps == 0 ->
/// r(2000)`, `n_eff_jk < 2 -> r(459)`, or cancellation — where Stata 19.5 clears `e()`).
pub(crate) enum JackknifeError {
    PreRep(SessionError),
    PostRep(SessionError),
}

/// Summary produced by aggregating leave-one-out / leave-one-cluster-out jackknife replicates.
pub(crate) struct JackknifeSummary {
    /// Row-major `p x p` jackknife variance-covariance matrix.
    pub v: Vec<f64>,
    /// Pseudovalue mean `N * b_full - (N - 1) * b_bar` (or `b_bar` under `mse`) (`e(b_jk)`), length `p`.
    pub b_jk: Vec<f64>,
    /// Weighted replicate mean `b_bar`, length `p`.
    pub b_bar: Vec<f64>,
    /// Number of successful replications (`e(N_reps)`).
    pub n_reps: usize,
    /// Number of missing / failed replications (`e(N_misreps)`).
    pub n_misreps: usize,
    /// Residual degrees of freedom `N_eff_jk - 1` (`e(df_r)`).
    pub df_r: f64,
}

/// Normalize a raw `vce(...)` argument string for Stata 19.5's repeated-option equality check
/// (collapse consecutive ASCII whitespace while preserving punctuation and spelling, so
/// `vce(jackknife,  mse)` equals `vce(jackknife, mse)` while `vce(jackknife)` != `vce(jknife)`
/// and `vce(jackknife , mse)` != `vce(jackknife, mse)`).
pub(crate) fn normalize_vce_arg(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_plain_stata_ident(s: &str) -> bool {
    !s.is_empty()
        && !s.as_bytes()[0].is_ascii_digit()
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

enum VceClusterAtom {
    SingleVar(String),
    All,
    Range,
    Wildcard,
}

/// Validate a single varlist/factor/TS item containing only `[A-Za-z0-9_*?~-.]` (no `#`, no
/// non-varlist punctuation) left-to-right according to Stata 19.5's varlist lexer.
fn validate_non_hash_vce_cluster_item(
    dataset: &crate::dataset::StataDataset,
    s: &str,
) -> Result<VceClusterAtom, SessionError> {
    if s.is_empty() {
        return Err(SessionError::runtime(198, format!("invalid name {s}")));
    }
    if s.contains('-') {
        let parts: Vec<&str> = s.split('-').collect();
        let lhs = parts[0];
        if lhs.is_empty() || lhs == "_all" {
            return Err(SessionError::runtime(198, format!("invalid varlist {s}")));
        }
        if lhs.as_bytes().iter().skip(1).any(|&b| b == b'.') {
            return Err(SessionError::runtime(
                101,
                "factor-variable and time-series operators not allowed",
            ));
        }
        if lhs.contains('~') {
            if lhs == "~" {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {lhs} not found"),
                ));
            }
            let star_pat = lhs.replace('~', "*");
            let matches = crate::commands::resolve_varlist(dataset, &star_pat, false)?;
            if matches.len() != 1 {
                return Err(SessionError::runtime(
                    111,
                    format!("{lhs} ambiguous abbreviation"),
                ));
            }
            return Err(SessionError::runtime(198, format!("invalid varlist {s}")));
        }
        if lhs.contains('*') || lhs.contains('?') {
            let _ = crate::commands::resolve_varlist(dataset, lhs, false)?;
            return Err(SessionError::runtime(198, format!("invalid varlist {s}")));
        }
        if !is_plain_stata_ident(lhs) {
            return Err(SessionError::runtime(198, format!("invalid varlist {s}")));
        }
        // Left-to-right: resolve LHS before inspecting RHS syntax (so `nosuch-123`, `cl_-cl*`,
        // `nosuch-i.cl_b` return `r(111)` rather than `r(198)`).
        let lhs_matches = crate::commands::resolve_varlist(dataset, lhs, false)?;
        if lhs_matches.len() != 1 {
            return Err(SessionError::runtime(
                111,
                format!("variable {lhs} not found"),
            ));
        }
        let rhs = parts[1];
        if !is_plain_stata_ident(rhs) {
            return Err(SessionError::runtime(198, format!("invalid varlist {s}")));
        }
        let rhs_matches = crate::commands::resolve_varlist(dataset, rhs, false)?;
        if rhs_matches.len() != 1 {
            return Err(SessionError::runtime(
                111,
                format!("variable {rhs} not found"),
            ));
        }
        let lhs_idx = dataset
            .variables()
            .iter()
            .position(|v| v.name == lhs_matches[0]);
        let rhs_idx = dataset
            .variables()
            .iter()
            .position(|v| v.name == rhs_matches[0]);
        return match (lhs_idx, rhs_idx) {
            (Some(li), Some(ri)) if li <= ri => {
                if parts.len() > 2 {
                    Err(SessionError::runtime(198, format!("invalid varlist {s}")))
                } else {
                    Ok(VceClusterAtom::Range)
                }
            }
            _ => Err(SessionError::runtime(
                111,
                format!("variable {s} not found"),
            )),
        };
    }
    if s == "_all" {
        return Ok(VceClusterAtom::All);
    }
    if s == "~" {
        return Err(SessionError::runtime(
            111,
            format!("variable {s} not found"),
        ));
    }
    if s.as_bytes().iter().skip(1).any(|&b| b == b'.') {
        return Err(SessionError::runtime(
            101,
            "factor-variable and time-series operators not allowed",
        ));
    }
    if s.contains('~') {
        let star_pat = s.replace('~', "*");
        let matches = crate::commands::resolve_varlist(dataset, &star_pat, false)?;
        if matches.len() != 1 {
            return Err(SessionError::runtime(
                111,
                format!("{s} ambiguous abbreviation"),
            ));
        }
        return Ok(VceClusterAtom::Wildcard);
    }
    if s.contains('*') || s.contains('?') {
        let _ = crate::commands::resolve_varlist(dataset, s, false)?;
        return Ok(VceClusterAtom::Wildcard);
    }
    if s.as_bytes()[0].is_ascii_digit() || s.starts_with('.') {
        return Err(SessionError::runtime(198, format!("invalid name {s}")));
    }
    let matches = crate::commands::resolve_varlist(dataset, s, false)?;
    Ok(VceClusterAtom::SingleVar(
        matches.into_iter().next().unwrap_or_else(|| s.to_string()),
    ))
}

/// Resolve a `vce(cluster varname)` argument against `dataset` using Stata 19.5's left-to-right
/// varlist tokenization order:
/// 1. Split at the first non-varlist punctuation byte (`@`, `!`, `+`, `$`, etc.): validate the
///    preceding prefix first (`r(101)` / `r(111)` propagate), then fail on the punctuation byte
///    with `r(198)`.
/// 2. Split at the first `#`: validate the preceding prefix first (`r(101)` / `r(111)` / `r(198)`
///    propagate; empty or valid varlist prefixes hit `#` -> `r(101)`).
/// 3. Validate the remaining non-`#` item (LHS before RHS in `-` ranges, `_all` LHS -> `r(198)`,
///    `_all` RHS -> `r(111)`, `.` at index >= 1 -> `r(101)`). Only a single resolved variable
///    succeeds (`_all` -> `r(111)`, ranges -> `r(198)`, wildcards check leading prefix ambiguity
///    -> `r(111)` else `r(198)`).
pub(crate) fn resolve_vce_cluster_var(
    dataset: &crate::dataset::StataDataset,
    raw: &str,
) -> Result<String, SessionError> {
    if raw.is_empty() {
        return Err(SessionError::runtime(198, format!("invalid name {raw}")));
    }
    let bad_pos = raw.bytes().position(|b| {
        b.is_ascii()
            && !b.is_ascii_alphanumeric()
            && !matches!(b, b'_' | b'*' | b'?' | b'~' | b'-' | b'.' | b'#')
    });
    let segment = match bad_pos {
        Some(0) => return Err(SessionError::runtime(198, format!("invalid name {raw}"))),
        Some(k) => {
            let seg = &raw[..k];
            // Black-box Stata 19.5: parenthesized factor/TS operators (`ib(1).cl`, `L(1/2).cl`,
            // `nosuch(1)`, `cl(1)`, `123(1)`, `.(1)`, etc.) return `r(101)` whenever `(` follows
            // a non-empty prefix containing no `-` range and no `#`.
            if raw.as_bytes()[k] == b'(' && !seg.contains('-') && !seg.contains('#') {
                return Err(SessionError::runtime(
                    101,
                    "factor-variable and time-series operators not allowed",
                ));
            }
            seg
        }
        None => raw,
    };
    if let Some(hash_pos) = segment.find('#') {
        let prefix = &segment[..hash_pos];
        if !prefix.is_empty() {
            let _ = validate_non_hash_vce_cluster_item(dataset, prefix)?;
        }
        return Err(SessionError::runtime(
            101,
            "factor-variable and time-series operators not allowed",
        ));
    }
    let atom = validate_non_hash_vce_cluster_item(dataset, segment)?;
    if bad_pos.is_some() {
        return Err(SessionError::runtime(198, format!("invalid name {raw}")));
    }
    match atom {
        VceClusterAtom::SingleVar(name) => Ok(name),
        VceClusterAtom::All => Err(SessionError::runtime(
            111,
            format!("variable {raw} not found"),
        )),
        VceClusterAtom::Range => Err(SessionError::runtime(
            198,
            format!("vce(cluster {raw}) invalid"),
        )),
        VceClusterAtom::Wildcard => {
            let prefix_end = raw
                .bytes()
                .position(|b| b.is_ascii() && !b.is_ascii_alphanumeric() && b != b'_')
                .unwrap_or(raw.len());
            let prefix = &raw[..prefix_end];
            if !prefix.is_empty()
                && crate::commands::resolve_varlist(dataset, prefix, false).is_err()
            {
                return Err(SessionError::runtime(
                    111,
                    format!("{prefix} ambiguous abbreviation"),
                ));
            }
            Err(SessionError::runtime(
                198,
                format!("vce(cluster {raw}) invalid"),
            ))
        }
    }
}

fn strip_vce_empty_trailing_commas(arg: &str) -> Result<(&str, bool), SessionError> {
    let trimmed = arg.trim();
    if let Some((head, tail)) = trimmed.split_once(',') {
        let head = head.trim();
        if head.is_empty() {
            return Err(SessionError::runtime(
                199,
                "unrecognized command:  _vce_parse",
            ));
        }
        if !tail.bytes().all(|b| b == b',' || b.is_ascii_whitespace()) {
            return Err(SessionError::runtime(
                198,
                format!("vce({arg}) not allowed"),
            ));
        }
        Ok((head, true))
    } else {
        Ok((trimmed, false))
    }
}

/// `hc2 clustvar [, dfadjust]` or `hc3 ...`; `None` if neither a variable nor an option is there.
fn parse_cluster_hc(arg: &str) -> Result<Option<ClusterHc>, SessionError> {
    let (head, options) = arg.split_once(',').unwrap_or((arg, ""));
    let mut words = head.split_whitespace();
    let hc3 = match words.next() {
        Some("hc2") => false,
        Some("hc3") => true,
        _ => return Ok(None),
    };
    // Black-box Stata 19.5: only once, and `dfa` at the shortest.
    let dfadjust = match options.trim() {
        "" => false,
        word if word.len() >= 3 && "dfadjust".starts_with(word) => true,
        _ => return Err(SessionError::syntax(format!("vce({arg}) not allowed"))),
    };
    let var = words.next().unwrap_or_default().to_string();
    match words.next() {
        // `hc2 cl if` is r(101) in Stata.
        Some("if" | "in") => Err(SessionError::runtime(101, "if and in not allowed")),
        Some(_) => Err(SessionError::syntax("vce() takes one cluster variable")),
        None if var.is_empty() && dfadjust => Err(SessionError::not_implemented(
            "vce(hc2|hc3, dfadjust) without a cluster variable",
        )),
        None => Ok((!var.is_empty()).then_some(ClusterHc {
            var,
            hc3,
            dfadjust,
            is_repeated: false,
        })),
    }
}

fn parse_single_vce_arg(
    arg: &str,
    kind: VceCmdKind,
    cmd_label: &str,
) -> Result<ParsedLayerVce, SessionError> {
    if let Some(jk) = parse_jackknife_vce_arg(arg)? {
        return Ok(ParsedLayerVce::Jackknife(jk));
    }
    if kind == VceCmdKind::Regress
        && let Some(cluster_hc) = parse_cluster_hc(arg)?
    {
        return Ok(ParsedLayerVce::ClusterHc(cluster_hc));
    }
    let (head, had_empty_comma) = strip_vce_empty_trailing_commas(arg)?;
    let tokens: Vec<&str> = head.split_whitespace().collect();
    let Some(first) = tokens.first().map(|t| t.to_ascii_lowercase()) else {
        return Err(SessionError::syntax("vce() requires a variance type"));
    };
    match kind {
        VceCmdKind::Regress => {
            if first == "ols" {
                if had_empty_comma || tokens.len() != 1 {
                    return Err(SessionError::syntax("vce(ols) takes no arguments"));
                }
                return Ok(ParsedLayerVce::ExplicitModel);
            }
            if !first.is_empty() && "robust".starts_with(&first) {
                if had_empty_comma || tokens.len() != 1 {
                    return Err(SessionError::syntax("vce(robust) takes no arguments"));
                }
                return Ok(ParsedLayerVce::Robust);
            }
            if first == "hc2" {
                if tokens.len() != 1 {
                    return Err(SessionError::syntax("vce(hc2) takes no arguments"));
                }
                return Ok(ParsedLayerVce::Hc2);
            }
            if first == "hc3" {
                if tokens.len() != 1 {
                    return Err(SessionError::syntax("vce(hc3) takes no arguments"));
                }
                return Ok(ParsedLayerVce::Hc3);
            }
            if first.len() >= 2 && "cluster".starts_with(&first) {
                if tokens.len() == 1 && had_empty_comma {
                    return Err(SessionError::runtime(102, "too few variables specified"));
                }
                if tokens.len() < 2 {
                    return Err(SessionError::syntax(
                        "vce(cluster clustvar) expects exactly one cluster variable",
                    ));
                }
                return Ok(ParsedLayerVce::Cluster(tokens[1..].join(" ")));
            }
            if first == "conley" {
                return Err(SessionError::not_implemented("Conley VCE is not supported"));
            }
            Err(SessionError::syntax(format!(
                "vce({arg}) is not supported on {cmd_label}"
            )))
        }
        VceCmdKind::ProbitOrLogit | VceCmdKind::Logistic => {
            if first == "oim" && !had_empty_comma && tokens.len() == 1 {
                return Ok(ParsedLayerVce::ExplicitModel);
            }
            if !first.is_empty()
                && "robust".starts_with(&first)
                && !had_empty_comma
                && tokens.len() == 1
            {
                return Ok(ParsedLayerVce::Robust);
            }
            if first.len() >= 2 && "cluster".starts_with(&first) {
                if tokens.len() == 1 && had_empty_comma {
                    return Err(SessionError::runtime(102, "too few variables specified"));
                }
                if tokens.len() == 2 {
                    return Ok(ParsedLayerVce::Cluster(tokens[1].to_string()));
                }
            }
            if first == "conley" {
                return Err(SessionError::not_implemented("Conley VCE is not supported"));
            }
            Err(SessionError::runtime(
                198,
                format!("vce({arg}) not allowed on {cmd_label}"),
            ))
        }
    }
}

fn parse_jk_vce_cluster_tokens(arg: &str) -> Option<Vec<String>> {
    let Ok((head, _)) = strip_vce_empty_trailing_commas(arg) else {
        return None;
    };
    let tokens: Vec<&str> = head.split_whitespace().collect();
    if tokens.len() >= 2 {
        let first = tokens[0].to_ascii_lowercase();
        if first.len() >= 2 && "cluster".starts_with(&first) {
            return Some(tokens[1..].iter().map(|s| (*s).to_string()).collect());
        }
    }
    None
}

fn eval_base_vce_slice(
    mut rem: &[&str],
    mut kind: VceCmdKind,
    cmd_label: &str,
    in_jackknife: bool,
    allow_nested_jk_tail: bool,
) -> Result<(ParsedLayerVce, bool, bool), VceLayerError> {
    let make_err = |err: SessionError, clear_e: bool| VceLayerError {
        err,
        clear_e: clear_e || in_jackknife,
    };
    let mut base_cluster_only = false;
    let mut logistic_peeled_empty = false;
    if kind == VceCmdKind::Logistic && rem.first() == Some(&"") {
        rem = &rem[1..];
        base_cluster_only = true;
        logistic_peeled_empty = true;
        kind = VceCmdKind::ProbitOrLogit;
    }
    // Base-forwarded / repeated `vce(jackknife)`:
    // - After 2 empty separators (`allow_nested_jk_tail == true`), peel the full tail via
    //   `peel_vce_layers` (preserving `VceCmdKind::Logistic` when no empty `vce()` was peeled).
    // - After only 1 separator (`allow_nested_jk_tail == false`), Stata 19.5 allows one or more
    //   normalized-identical `vce(jackknife ...)` tokens with no intervening empty `vce()` or
    //   trailing option (`vce(jk)^5` -> rc 0; `vce(jk) vce() vce(jk) vce() vce(...)` -> `r(198)`).
    if in_jackknife
        && let Some(&head) = rem.first()
        && !head.is_empty()
    {
        let maybe_jk = parse_jackknife_vce_arg(head).map_err(|e| make_err(e, true))?;
        if maybe_jk.is_some() {
            if !allow_nested_jk_tail {
                let norm_head = normalize_vce_arg(head);
                let all_same_jk = rem
                    .iter()
                    .all(|s| !s.is_empty() && normalize_vce_arg(s) == norm_head);
                if !all_same_jk {
                    return Err(make_err(
                        SessionError::syntax("multiple vce specifications not allowed"),
                        true,
                    ));
                }
            }
            let inner =
                peel_vce_layers(rem, kind, cmd_label).map_err(|ve| make_err(ve.err, true))?;
            return Ok((inner, false, logistic_peeled_empty));
        }
    }
    match kind {
        VceCmdKind::Regress => match rem {
            [] | [""] => Ok((ParsedLayerVce::Default, false, false)),
            [x] if !x.is_empty() => {
                let parsed = parse_single_vce_arg(x, VceCmdKind::Regress, cmd_label)
                    .map_err(|e| make_err(e, false))?;
                Ok((parsed, false, false))
            }
            _ => Err(make_err(
                SessionError::syntax("multiple vce specifications not allowed"),
                false,
            )),
        },
        VceCmdKind::ProbitOrLogit | VceCmdKind::Logistic => match rem {
            [] | [""] | ["", ""] => Ok((ParsedLayerVce::Default, false, false)),
            ["", x] if !x.is_empty() => {
                match parse_single_vce_arg(x, VceCmdKind::ProbitOrLogit, cmd_label) {
                    Ok(ParsedLayerVce::ExplicitModel) => {
                        Ok((ParsedLayerVce::ExplicitModel, false, false))
                    }
                    Ok(ParsedLayerVce::Robust) if !in_jackknife => Ok((
                        ParsedLayerVce::DeferredBinaryVceConflict(None),
                        false,
                        false,
                    )),
                    Ok(ParsedLayerVce::Cluster(cv)) if !in_jackknife => Ok((
                        ParsedLayerVce::DeferredBinaryVceConflict(Some(cv)),
                        false,
                        false,
                    )),
                    Ok(ParsedLayerVce::Robust | ParsedLayerVce::Cluster(_)) => Err(make_err(
                        SessionError::syntax("multiple vce specifications not allowed"),
                        true,
                    )),
                    _ => Err(make_err(
                        SessionError::syntax("multiple vce specifications not allowed"),
                        false,
                    )),
                }
            }
            [x] if !x.is_empty() => {
                let parsed = parse_single_vce_arg(x, VceCmdKind::ProbitOrLogit, cmd_label)
                    .map_err(|e| make_err(e, false))?;
                let cl_only = base_cluster_only && matches!(parsed, ParsedLayerVce::Cluster(_));
                Ok((parsed, cl_only, logistic_peeled_empty))
            }
            _ => Err(make_err(
                SessionError::syntax("multiple vce specifications not allowed"),
                false,
            )),
        },
    }
}

/// Peel a sequence of raw trimmed `vce(...)` arguments according to Stata 19.5's layered wrapper
/// semantics for `regress`, `probit`/`logit`, and `logistic`.
pub(crate) fn peel_vce_layers(
    raw_vces: &[&str],
    kind: VceCmdKind,
    cmd_label: &str,
) -> Result<ParsedLayerVce, VceLayerError> {
    if raw_vces.is_empty() {
        return Ok(ParsedLayerVce::Default);
    }
    // `logistic` peels one leading empty `vce()` and dispatches the remainder to `logit`.
    let (mut rem, inner_kind) = if kind == VceCmdKind::Logistic && raw_vces[0].is_empty() {
        (&raw_vces[1..], VceCmdKind::ProbitOrLogit)
    } else {
        (raw_vces, kind)
    };
    if rem.is_empty() {
        return Ok(ParsedLayerVce::Default);
    }
    if !rem[0].is_empty() {
        let maybe_jk = parse_jackknife_vce_arg(rem[0]).map_err(|err| VceLayerError {
            err,
            clear_e: false,
        })?;
        if let Some(mut jk) = maybe_jk {
            let norm0 = normalize_vce_arg(rem[0]);
            rem = &rem[1..];
            if rem.is_empty() {
                return Ok(ParsedLayerVce::Jackknife(jk));
            }
            if rem[0].is_empty() || normalize_vce_arg(rem[0]) == norm0 {
                // Peel the 1st separator slot (empty `vce()` or identical repeated `vce(jackknife)`).
                rem = &rem[1..];
            } else {
                return Err(VceLayerError {
                    err: SessionError::syntax("multiple vce specifications not allowed"),
                    clear_e: false,
                });
            }
            if rem.is_empty() {
                return Ok(ParsedLayerVce::Jackknife(jk));
            }
            let base_res = if rem[0].is_empty() {
                // Peel 2nd empty `vce()` separating `jackknife` from base command.
                rem = &rem[1..];
                eval_base_vce_slice(rem, inner_kind, cmd_label, true, true)
            } else if let Some(vce_cl_tokens) = parse_jk_vce_cluster_tokens(rem[0]) {
                // `jackknife` consumes `vce(cluster ...)` itself (occupying its 2nd `vce()` slot);
                // any remaining `vce(...)` slice goes to the base command (including nested
                // `vce(jackknife)` tails, and with `base_cluster_only = true` if the base also
                // gets a `vce(cluster ...)`).
                rem = &rem[1..];
                jk.vce_cluster = Some(vce_cl_tokens);
                eval_base_vce_slice(rem, inner_kind, cmd_label, true, true).map(|(bp, _, lp)| {
                    let cl_only = matches!(bp, ParsedLayerVce::Cluster(_));
                    (bp, cl_only, lp)
                })
            } else {
                let max_oim_trailing = if inner_kind == VceCmdKind::Logistic {
                    2
                } else {
                    1
                };
                if inner_kind != VceCmdKind::Regress
                    && rem.len() >= 2
                    && rem.len() <= 1 + max_oim_trailing
                    && rem[0].eq_ignore_ascii_case("oim")
                    && rem[1..].iter().all(|s| s.is_empty())
                {
                    Ok((ParsedLayerVce::ExplicitModel, false, false))
                } else {
                    eval_base_vce_slice(rem, inner_kind, cmd_label, true, false)
                }
            };
            match base_res {
                Ok((base_parsed, base_cl_only, base_logistic_peeled)) => match base_parsed {
                    ParsedLayerVce::Default => jk.base_vce = JackknifeBaseVce::Default,
                    ParsedLayerVce::ExplicitModel => {
                        jk.base_vce = JackknifeBaseVce::ExplicitModel;
                        jk.base_explicit_pw_forbid = true;
                    }
                    ParsedLayerVce::Robust => jk.base_vce = JackknifeBaseVce::Robust,
                    ParsedLayerVce::Hc2 => jk.base_vce = JackknifeBaseVce::Hc2,
                    ParsedLayerVce::Hc3 => {
                        jk.base_vce = JackknifeBaseVce::Hc3;
                        jk.base_explicit_pw_forbid = true;
                    }
                    ParsedLayerVce::ClusterHc(_) => {
                        let text = "vce(jackknife) with vce(hc2|hc3 clustvar)".to_string();
                        jk.deferred_base_err = Some((199, text));
                    }
                    ParsedLayerVce::Cluster(cv) => {
                        jk.base_cluster = Some(cv);
                        jk.base_cluster_from_vce = true;
                        if base_cl_only {
                            jk.base_cluster_only = true;
                        }
                    }
                    ParsedLayerVce::Jackknife(inner_jk) => {
                        jk.base_logistic_peeled_empty = base_logistic_peeled;
                        jk.base_jackknife = Some(Box::new(inner_jk));
                    }
                    ParsedLayerVce::DeferredBinaryVceConflict(_) => {
                        jk.deferred_base_err =
                            Some((198, "multiple vce specifications not allowed".to_string()));
                    }
                },
                Err(ve) => {
                    // Base-command `vce()` syntax errors inside `vce(jackknife)` are deferred
                    // until after outer varlist, `if`/`in` sample (`r(2000)`), and inner-cluster
                    // checks pass (then clear `e()` and return the error).
                    jk.deferred_base_err = Some((ve.err.rc(), ve.err.to_string()));
                }
            }
            return Ok(ParsedLayerVce::Jackknife(jk));
        }
    }
    eval_base_vce_slice(rem, inner_kind, cmd_label, false, false).map(|(v, _, _)| v)
}

/// Expand wildcards/ranges (`cl*`, `cl?`, `uni~`, `c1-c3`, `_all`) and resolve abbreviations in
/// `vce(jackknife, cluster(...))` or standalone `cluster(...)`, validating that every resulting
/// variable exists in the dataset (`r(111)` if missing or if a `~` pattern matches 0 or 2+
/// variables).
pub(crate) fn expand_jackknife_clusters(
    dataset: &crate::dataset::StataDataset,
    raw_vars: &[String],
) -> Result<Vec<String>, SessionError> {
    if raw_vars.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut pending: Vec<&str> = Vec::new();
    let flush_pending =
        |pending: &mut Vec<&str>, out: &mut Vec<String>| -> Result<(), SessionError> {
            if pending.is_empty() {
                return Ok(());
            }
            let joined = pending.join(" ");
            pending.clear();
            let expanded = expand_plain_wildcards(dataset, &joined)?;
            for tok in expanded.split_whitespace() {
                let resolved = crate::estimation::factor::resolve_term_abbrevs(dataset, tok);
                if dataset.variable(&resolved).is_none() {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {resolved} not found"),
                    ));
                }
                out.push(resolved);
            }
            Ok(())
        };
    for raw_tok in raw_vars {
        if raw_tok == "_all" {
            flush_pending(&mut pending, &mut out)?;
            out.extend(crate::commands::resolve_varlist(dataset, "_all", false)?);
        } else if raw_tok.contains('~') {
            flush_pending(&mut pending, &mut out)?;
            // Stata `~` wildcard matches 0+ characters like `*`, but must match uniquely (1 var).
            let star_pat = raw_tok.replace('~', "*");
            let expanded = expand_plain_wildcards(dataset, &star_pat)?;
            let matches: Vec<&str> = expanded.split_whitespace().collect();
            if matches.len() != 1 || dataset.variable(matches[0]).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("{raw_tok} ambiguous or not found"),
                ));
            }
            out.push(matches[0].to_string());
        } else {
            pending.push(raw_tok.as_str());
        }
    }
    flush_pending(&mut pending, &mut out)?;
    Ok(out)
}

/// Resolve a base-forwarded `vce(cluster <tokens>)` argument left-to-right token by token so
/// operator/missing errors (`r(101)` / `r(111)` / `r(198)`) surface in Stata 19.5's exact order,
/// failing closed with `r(199)` when 2+ valid cluster variables request unimplemented multi-way
/// CGM base clustering.
fn resolve_base_vce_cluster_tokens(
    dataset: &crate::dataset::StataDataset,
    raw_bc: &str,
) -> Result<String, SessionError> {
    let mut resolved = Vec::new();
    for tok in raw_bc.split_whitespace() {
        resolved.push(resolve_vce_cluster_var(dataset, tok)?);
    }
    if resolved.is_empty() {
        return Err(SessionError::runtime(198, format!("invalid name {raw_bc}")));
    }
    if resolved.len() > 1 {
        return Err(SessionError::not_implemented(
            "multi-way vce(cluster ...) is not implemented",
        ));
    }
    Ok(resolved.remove(0))
}

/// Finalize a single [`JackknifeOpts`] layer's `cluster(...)`, `vce(cluster ...)`,
/// base-forwarded `vce(cluster ...)`, and already-expanded standalone `cluster(...)` variables
/// (`standalone_vars`) in Stata 19.5's exact precedence order (after outer sample checks):
/// 1. Expand `jk.cluster` (`r(111)` preserving `e()`).
/// 2. Resolve `jk.vce_cluster` (`r(111)`/`r(198)`/`r(101)` clearing `e()`), reconcile against
///    `standalone_vars` (`!=` -> `r(100)` preserving `e()`, `len != 1` -> `multi_var_rc` clearing
///    `e()`) and `jk.cluster` (`r(198)` preserving `e()`), then check any stage-2 `jk.base_cluster`
///    (`!=` -> `r(100)` clearing `e()`).
/// 3. Resolve/reconcile any remaining `jk.base_cluster` (base-forwarded `vce(cluster ...)` or
///    standalone `cluster(...)`, enforcing `base_arity_rc` on multi-var standalone `cluster(...)`).
///
/// Returns `Err((err, clear_e))`.
pub(crate) fn finalize_jackknife_clusters(
    dataset: &crate::dataset::StataDataset,
    jk: &mut JackknifeOpts,
    standalone_vars: Option<Vec<String>>,
    multi_var_rc: i32,
    base_arity_rc: i32,
) -> Result<(), (SessionError, bool)> {
    let mut inner = expand_jackknife_clusters(dataset, &jk.cluster).map_err(|e| (e, false))?;
    let reconcile_outer = |jk: &mut JackknifeOpts,
                           inner: Vec<String>,
                           bc: String|
     -> Result<(), (SessionError, bool)> {
        if jk.base_cluster_only {
            jk.cluster = inner;
        } else if inner.is_empty() {
            jk.cluster = vec![bc.clone()];
        } else if inner.len() == 1 && inner[0] == bc {
            jk.cluster = inner;
        } else {
            return Err((
                SessionError::syntax("multiple vce specifications not allowed"),
                false,
            ));
        }
        jk.base_cluster = Some(bc);
        Ok(())
    };

    if let Some(vce_cl_raw) = jk.vce_cluster.take() {
        let mut resolved_vce = Vec::with_capacity(vce_cl_raw.len());
        for tok in &vce_cl_raw {
            let var = resolve_vce_cluster_var(dataset, tok).map_err(|e| (e, true))?;
            resolved_vce.push(var);
        }
        if let Some(sc_vars) = standalone_vars {
            if sc_vars != resolved_vce {
                return Err((SessionError::runtime(100, "varlist required"), false));
            }
            if sc_vars.len() != 1 {
                return Err((
                    SessionError::runtime(
                        multi_var_rc,
                        if multi_var_rc == 103 {
                            "too many variables specified"
                        } else {
                            "multiple vce specifications not allowed"
                        },
                    ),
                    true,
                ));
            }
            if !inner.is_empty() && inner != sc_vars {
                return Err((
                    SessionError::syntax("multiple vce specifications not allowed"),
                    false,
                ));
            }
            if let Some(raw_bc) = jk.base_cluster.take() {
                let resolved_bc =
                    resolve_base_vce_cluster_tokens(dataset, &raw_bc).map_err(|e| (e, true))?;
                if resolved_bc != sc_vars[0] {
                    return Err((SessionError::runtime(100, "varlist required"), true));
                }
                jk.base_cluster_only = false;
                jk.base_cluster_from_vce = false;
                jk.cluster = vec![resolved_bc.clone()];
                jk.base_cluster = Some(resolved_bc);
                return Ok(());
            }
            let c = sc_vars.into_iter().next().expect("checked len == 1");
            jk.base_cluster_only = false;
            jk.base_cluster_from_vce = false;
            jk.cluster = vec![c.clone()];
            jk.base_cluster = Some(c);
            return Ok(());
        }
        if inner.is_empty() {
            inner = resolved_vce;
        } else if inner != resolved_vce {
            return Err((
                SessionError::syntax("multiple vce specifications not allowed"),
                false,
            ));
        }
        if let Some(raw_bc) = jk.base_cluster.take() {
            let resolved_bc =
                resolve_base_vce_cluster_tokens(dataset, &raw_bc).map_err(|e| (e, true))?;
            return reconcile_outer(jk, inner, resolved_bc);
        }
        jk.cluster = inner;
        jk.base_cluster = None;
        return Ok(());
    }

    if let Some(raw_bc) = jk.base_cluster.take() {
        if jk.base_cluster_from_vce {
            if let Some(sc_vars) = standalone_vars {
                if jk.base_cluster_only && !inner.is_empty() && inner != sc_vars {
                    return Err((
                        SessionError::syntax("multiple vce specifications not allowed"),
                        false,
                    ));
                }
                let resolved_bc =
                    resolve_base_vce_cluster_tokens(dataset, &raw_bc).map_err(|e| (e, true))?;
                if sc_vars.len() == 1 && sc_vars[0] == resolved_bc {
                    jk.base_cluster_only = false;
                    return reconcile_outer(jk, inner, resolved_bc);
                }
                return Err((
                    SessionError::runtime(100, "varlist required"),
                    jk.base_cluster_only,
                ));
            }
            let resolved_bc =
                resolve_base_vce_cluster_tokens(dataset, &raw_bc).map_err(|e| (e, true))?;
            return reconcile_outer(jk, inner, resolved_bc);
        }
        let sc_vars = standalone_vars.unwrap_or_default();
        if sc_vars.len() != 1 {
            return Err((
                SessionError::runtime(
                    base_arity_rc,
                    if base_arity_rc == 103 {
                        "too many variables specified"
                    } else {
                        "regress cluster() accepts a single cluster variable"
                    },
                ),
                true,
            ));
        }
        let bc = sc_vars.into_iter().next().expect("checked len == 1");
        return reconcile_outer(jk, inner, bc);
    }

    jk.cluster = inner;
    jk.base_cluster = None;
    Ok(())
}

/// Validate that frequency weights are constant within every cluster `0..g_count` and return
/// each cluster's constant frequency weight `fw_g` (`r(198)` if any cluster has varying `fw`).
pub(crate) fn validate_cluster_fweights(
    row_cluster: &[usize],
    g_count: usize,
    weights: &[f64],
) -> Result<Vec<f64>, SessionError> {
    let mut cluster_fw: Vec<Option<f64>> = vec![None; g_count];
    for (&g, &w) in row_cluster.iter().zip(weights.iter()) {
        match cluster_fw[g] {
            None => cluster_fw[g] = Some(w),
            Some(prev) if (prev - w).abs() == 0.0 => {}
            Some(_) => {
                return Err(SessionError::runtime(
                    198,
                    "weights must be constant within cluster",
                ));
            }
        }
    }
    Ok(cluster_fw.into_iter().map(|w| w.unwrap_or(1.0)).collect())
}

/// Parse the argument inside `vce(...)` as a `jackknife` specification.
///
/// Returns `Ok(None)` if the leading variance-type token does not abbreviate `jackknife` (`jack`..
/// `jackknife`, min 4 chars) or `jknife` (`jk`..`jknife`, min 2 chars), so the caller can fall
/// through to its other `vce()` parsers. Returns `Err(r(198))` for invalid jackknife suboptions.
pub(crate) fn parse_jackknife_vce_arg(arg: &str) -> Result<Option<JackknifeOpts>, SessionError> {
    let trimmed = arg.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let (head_raw, sub_raw) = match trimmed.find(',') {
        Some(idx) => (&trimmed[..idx], Some(&trimmed[idx + 1..])),
        None => (trimmed, None),
    };
    let head_tokens: Vec<&str> = head_raw.split_whitespace().collect();
    if head_tokens.is_empty() {
        return Ok(None);
    }
    let kind = head_tokens[0].to_ascii_lowercase();
    let is_jk = abbrev(&kind, "jackknife", 4) || abbrev(&kind, "jknife", 2);
    if !is_jk {
        return Ok(None);
    }
    if head_tokens.len() > 1 {
        return Err(SessionError::runtime(
            198,
            format!("vce({arg}) not allowed"),
        ));
    }

    let mut mse = false;
    let mut cluster: Vec<String> = Vec::new();
    let mut saw_cluster = false;
    let mut saw_idcluster = false;
    let mut saw_nodots = false;
    let mut saw_dots = false;
    let mut saw_noisily = false;

    if let Some(sub) = sub_raw {
        // Black-box Stata 19.5: extra top-level commas inside `vce(jackknife, ...)` suboptions
        // (`vce(jk,,)`, `vce(jk, mse,)`, `vce(jk, cluster(cl),)` ) are ignored; commas inside
        // parenthesized suboption arguments (`cluster(cl,)`) remain invalid.
        let mut depth = 0usize;
        let sub_clean: String = sub
            .chars()
            .map(|ch| match ch {
                '(' => {
                    depth += 1;
                    ch
                }
                ')' => {
                    depth = depth.saturating_sub(1);
                    ch
                }
                ',' if depth == 0 => ' ',
                _ => ch,
            })
            .collect();
        for opt in crate::runtime::ado_loader::split_option_tokens(&sub_clean) {
            let lower = opt.name.to_ascii_lowercase();
            let oarg = opt.arg.as_deref();
            if lower == "mse" && oarg.is_none() {
                mse = true;
            } else if abbrev(&lower, "cluster", 2) {
                let raw = oarg.map(str::trim).unwrap_or("");
                if raw.contains(',') {
                    return Err(SessionError::runtime(
                        198,
                        format!("option cluster({raw}) invalid"),
                    ));
                }
                let vars: Vec<String> = raw.split_whitespace().map(str::to_string).collect();
                if vars.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        "option cluster() requires a variable list",
                    ));
                }
                if saw_cluster {
                    return Err(SessionError::runtime(
                        198,
                        "option cluster() already specified",
                    ));
                }
                saw_cluster = true;
                cluster = vars;
            } else if abbrev(&lower, "idcluster", 3) {
                let raw = oarg.map(str::trim).unwrap_or("");
                if raw.is_empty() || raw.split_whitespace().count() != 1 {
                    return Err(SessionError::runtime(
                        198,
                        "option idcluster() requires a single variable name",
                    ));
                }
                saw_idcluster = true;
            } else if lower == "nodots" && oarg.is_none() {
                saw_nodots = true;
            } else if lower == "dots" {
                if let Some(raw_arg) = oarg {
                    let raw = raw_arg.trim();
                    let v: f64 = raw
                        .parse()
                        .map_err(|_| SessionError::runtime(198, format!("dots({raw}) invalid")))?;
                    if v < 0.0 || v.fract() != 0.0 || !v.is_finite() {
                        return Err(SessionError::runtime(198, format!("dots({raw}) invalid")));
                    }
                }
                saw_dots = true;
            } else if abbrev(&lower, "noisily", 3) && oarg.is_none() {
                saw_noisily = true;
            } else if (lower == "nolegend"
                || lower == "verbose"
                || lower == "force"
                || lower == "notable"
                || abbrev(&lower, "noheader", 4)
                || lower == "trace")
                && oarg.is_none()
            {
                // Valid Stata jackknife display / control suboptions.
            } else {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }
    }

    if saw_dots && saw_nodots {
        return Err(SessionError::runtime(
            198,
            "options nodots and dots() may not be combined",
        ));
    }
    if saw_dots && saw_noisily {
        return Err(SessionError::runtime(
            198,
            "options dots() and noisily may not be combined",
        ));
    }
    if saw_idcluster && cluster.is_empty() {
        return Err(SessionError::runtime(
            198,
            "option idcluster() requires option cluster()",
        ));
    }

    Ok(Some(JackknifeOpts {
        mse,
        cluster,
        vce_cluster: None,
        standalone_cluster: None,
        base_cluster: None,
        base_cluster_from_vce: false,
        base_cluster_only: false,
        base_vce: JackknifeBaseVce::Default,
        base_bare_hc_only: false,
        base_explicit_pw_forbid: false,
        base_jackknife: None,
        base_logistic_peeled_empty: false,
        deferred_base_err: None,
    }))
}

/// Group rows into dense cluster IDs `0..G` using one or more cluster variables (`cvars`).
/// `orig_rows` are 0-based dataset row indices for each active solver observation.
///
/// Black-box Stata 19.5: missing values (`.`..`.z` numeric or `""` string) in any cluster
/// variable on `e(sample)` are rejected with `r(459)` under `vce(jackknife, cluster(...))`.
pub(crate) fn multi_cluster_groups(
    session: &StataSession,
    cvars: &[String],
    orig_rows: &[usize],
) -> Result<(Vec<usize>, usize), SessionError> {
    let mut cols = Vec::with_capacity(cvars.len());
    for var in cvars {
        let col = session
            .dataset()
            .variable(var)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
        cols.push(col.data());
    }
    let mut map: BTreeMap<Vec<FeKeyAtom>, usize> = BTreeMap::new();
    let mut ids = Vec::with_capacity(orig_rows.len());
    for &row in orig_rows {
        let mut key = Vec::with_capacity(cols.len());
        for col in &cols {
            let val = col
                .get(row)
                .ok_or_else(|| SessionError::runtime(459, "cluster variable row out of range"))?;
            let Some(atom) = FeKeyAtom::from_stata_value(&val) else {
                return Err(SessionError::runtime(
                    459,
                    "missing values in cluster variable not allowed",
                ));
            };
            if matches!(&atom, FeKeyAtom::Str(s) if s.is_empty()) {
                return Err(SessionError::runtime(
                    459,
                    "missing values in cluster variable not allowed",
                ));
            }
            key.push(atom);
        }
        let next = map.len();
        ids.push(*map.entry(key).or_insert(next));
    }
    Ok((ids, map.len()))
}

/// Aggregate valid jackknife replicates `(b_r, multiplicity_m_r)` into `V_jk`, `b_jk`, `N_reps`,
/// `N_misreps`, and `df_r`. When `allow_single_rep` is true (Stata 19.5 `[pw]` without `mse`),
/// `n_eff_jk == 1.0` succeeds with `df_r = 0` and `V = 0` (and `apply_jackknife_weight_adjustment`
/// computes `b_jk = b_full - ((N - 1)/N) * b_bar`).
pub(crate) fn aggregate_jackknife(
    b_full: &[f64],
    reps: &[(Vec<f64>, f64)],
    n_attempted: usize,
    mse: bool,
    allow_single_rep: bool,
) -> Result<JackknifeSummary, SessionError> {
    let p = b_full.len();
    let n_reps = reps.len();
    let n_misreps = n_attempted.saturating_sub(n_reps);
    if n_reps == 0 {
        return Err(SessionError::runtime(
            2000,
            "insufficient observations to compute jackknife standard errors",
        ));
    }
    let n_eff_jk: f64 = reps.iter().map(|(_, m)| *m).sum();
    let min_eff = if allow_single_rep { 1.0 } else { 2.0 };
    if (!allow_single_rep && n_reps < 2) || !n_eff_jk.is_finite() || n_eff_jk < min_eff {
        return Err(SessionError::runtime(
            2000,
            "insufficient observations to compute jackknife standard errors",
        ));
    }

    let mut b_bar = vec![0.0; p];
    for (br, m) in reps {
        for a in 0..p {
            b_bar[a] += m * br[a];
        }
    }
    for v in &mut b_bar {
        *v /= n_eff_jk;
    }

    // Black-box Stata 19.5: `e(b_jk)` stores the pseudovalue mean `N*b - (N-1)*b_bar` when
    // `mse` is not specified, and the plain replicate mean `b_bar` when `mse` is specified.
    let b_jk: Vec<f64> = if mse {
        b_bar.clone()
    } else {
        (0..p)
            .map(|a| n_eff_jk * b_full[a] - (n_eff_jk - 1.0) * b_bar[a])
            .collect()
    };

    let center: &[f64] = if mse { b_full } else { &b_bar };
    let scale = (n_eff_jk - 1.0) / n_eff_jk;
    let mut v = vec![0.0; p * p];
    for (br, m) in reps {
        for a in 0..p {
            let da = br[a] - center[a];
            let mda = m * da;
            for c in 0..=a {
                v[a * p + c] += mda * (br[c] - center[c]);
            }
        }
    }
    for a in 0..p {
        for c in 0..=a {
            let val = scale * v[a * p + c];
            v[a * p + c] = val;
            v[c * p + a] = val;
        }
    }

    Ok(JackknifeSummary {
        v,
        b_jk,
        b_bar,
        n_reps,
        n_misreps,
        df_r: n_eff_jk - 1.0,
    })
}

/// Apply Stata 19.5's `[pw]` / `[iw]` missing-replicate scaling to a [`JackknifeSummary`]
/// produced with `V = ((R - 1)/R) * sum (b_r - c)(b_r - c)'` and `b_jk = R*b_full - (R - 1)*b_bar`
/// (or `b_bar` under `mse`), where `N = n_attempted` and `R = summary.n_reps`:
///
/// - **`[pw]` (unclustered and clustered, `regress` and `probit`/`logit`/`logistic`):**
///   - `V = ((N - 1)/N) * sum (b_r - c)(b_r - c)' = V * ((N - 1)/N) * (R / (R - 1))`
///   - `!mse`: `b_jk = R * b_full - R * ((N - 1)/N) * b_bar`; `mse`: `b_jk = b_bar`.
/// - **`[iw]` (unclustered and clustered, `probit`/`logit`/`logistic`):**
///   - `!mse`: `V = ((R - 1)/R) * ((N - 1)/N) * sum (b_r - b_bar)^2`,
///     `b_jk = R * b_full - (R - 1) * ((N - 1)/N) * b_bar`.
///   - `mse`: `V = ((N - 1)/N) * sum (b_r - b_full)^2`, `b_jk = b_bar`.
pub(crate) fn apply_jackknife_weight_adjustment(
    summary: &mut JackknifeSummary,
    b_full: &[f64],
    n_attempted: usize,
    weight_kind: Option<WeightKind>,
    mse: bool,
) {
    let n_att = n_attempted as f64;
    let r = summary.n_reps as f64;
    if !(n_att > 1.0 && r >= 1.0) {
        return;
    }
    let n_adj = (n_att - 1.0) / n_att;
    match weight_kind {
        Some(WeightKind::Probability) => {
            if summary.n_misreps == 0 {
                return;
            }
            if r > 1.0 {
                let v_adj = n_adj * (r / (r - 1.0));
                for v in &mut summary.v {
                    *v *= v_adj;
                }
            }
            if !mse {
                for (a, &bf) in b_full.iter().enumerate() {
                    summary.b_jk[a] = r * bf - r * n_adj * summary.b_bar[a];
                }
            }
        }
        Some(WeightKind::Importance) => {
            if r <= 1.0 {
                return;
            }
            if mse {
                let mse_adj = n_adj * (r / (r - 1.0));
                for v in &mut summary.v {
                    *v *= mse_adj;
                }
            } else {
                for v in &mut summary.v {
                    *v *= n_adj;
                }
                for (a, &bf) in b_full.iter().enumerate() {
                    summary.b_jk[a] = r * bf - (r - 1.0) * n_adj * summary.b_bar[a];
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::ml;
    use rustata_mata::opt_core;

    #[test]
    fn whole_number_groups_count_by_first_appearance() {
        let groups = |numbers: &[f64]| whole_number_groups(numbers);
        let some = |ids: &[usize], count| Some((ids.to_vec(), count));
        assert_eq!(groups(&[]), some(&[], 0));
        assert_eq!(groups(&[7.0, 7.0]), some(&[0, 0], 1));
        assert_eq!(
            groups(&[3.0, -2.0, 3.0, 0.0, -0.0, -2.0, 1.0]),
            some(&[0, 1, 0, 2, 2, 1, 3], 4)
        );
        let far = 2f64.powi(60);
        assert_eq!(groups(&[far, far + 256.0, far]), None);
        let near: Vec<f64> = (0..600).map(|i| far + 256.0 * f64::from(i % 3)).collect();
        let ids: Vec<usize> = (0..600).map(|i| i % 3).collect();
        assert_eq!(groups(&near), some(&ids, 3));
        assert_eq!(groups(&[1.0, 1.5, 2.0]), None);
        assert_eq!(groups(&[0.0, 1e300]), None);
    }

    #[test]
    fn cross_matches_the_row_by_row_sum_bit_for_bit() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state.is_multiple_of(4) {
                if state.is_multiple_of(8) { 0.0 } else { -0.0 }
            } else {
                ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 5.3
            }
        };
        let reference = |x: &[f64], z: &[f64], w: &[f64], n: usize, p: usize, q: usize| {
            let mut out = vec![0.0; p * q];
            for i in 0..n {
                for a in 0..p {
                    let f = w[i] * x[i * p + a];
                    if w[i] == 0.0 || f == 0.0 {
                        continue;
                    }
                    for b in 0..q {
                        out[a * q + b] += f * z[i * q + b];
                    }
                }
            }
            out
        };
        // Non-finite payloads are not part of the result.
        let bits = |v: &[f64]| -> Vec<u64> {
            let canon = |x: &f64| if x.is_nan() { u64::MAX } else { x.to_bits() };
            v.iter().map(canon).collect()
        };
        // From 32 rows and 4 columns on in tiles, unless many columns are mostly zero (p = 25).
        for n in [0, 1, 3, 4, 9, 30, 33, 300] {
            for (p, q) in [
                (1, 1),
                (3, 5),
                (5, 3),
                (4, 4),
                (7, 7),
                (6, 16),
                (18, 18),
                (25, 9),
            ] {
                let mut x: Vec<f64> = (0..n * p).map(|_| draw()).collect();
                let mut z: Vec<f64> = (0..n * q).map(|_| draw()).collect();
                if p == 25 {
                    x.iter_mut().skip(1).step_by(6).for_each(|v| *v = 0.7);
                    x.iter_mut().filter(|v| **v != 0.7).for_each(|v| *v *= 0.0);
                }
                let ones = vec![1.0; n];
                let w: Vec<f64> = (0..n).map(|_| draw()).collect();
                for bad in [None, Some(f64::NAN), Some(f64::INFINITY), Some(1e200)] {
                    if let Some(bad) = bad {
                        if n == 0 {
                            continue;
                        }
                        x[(n / 2) * p] = bad;
                        z[n * q - 1] = bad;
                    }
                    for weights in [&ones, &w] {
                        let want = reference(&x, &z, weights, n, p, q);
                        assert_eq!(bits(&cross(&x, &z, weights, n, p, q)), bits(&want));
                        let want = reference(&x, &x, weights, n, p, p);
                        assert_eq!(bits(&cross(&x, &x, weights, n, p, p)), bits(&want));
                    }
                }
            }
        }
    }

    #[test]
    fn jacobi_eigen_reconstructs_symmetric_matrix() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let (vals, vecs) = sym_eigen(&a, 3);
        for r in 0..3 {
            for c in 0..3 {
                let rec: f64 = (0..3)
                    .map(|k| vecs[r * 3 + k] * vals[k] * vecs[c * 3 + k])
                    .sum();
                assert!((rec - a[r * 3 + c]).abs() < 1e-12);
            }
        }
        let (g, rank) = sym_ginv(&a, 3);
        assert_eq!(rank, 3);
        let inv = invert_sym(&a, 3).unwrap();
        for (x, y) in g.iter().zip(&inv) {
            assert!((x - y).abs() < 1e-10);
        }
    }

    #[test]
    fn vce_parser_routes_unimplemented_types_to_199() {
        assert_eq!(parse_vce("robust").unwrap(), VceSpec::Robust);
        assert_eq!(parse_vce("cl g").unwrap(), VceSpec::Cluster("g".into()));
        assert_eq!(parse_vce("bootstrap").unwrap_err().rc(), 199);
        assert_eq!(parse_vce("cluster a b").unwrap_err().rc(), 199);
        assert_eq!(parse_vce("nonsense").unwrap_err().rc(), 198);
        assert_eq!(
            parse_vce("hac bartlett 3").unwrap(),
            VceSpec::Hac {
                kernel: "bartlett".into(),
                lags: Some(3)
            }
        );
    }

    #[test]
    fn sym_invsym_pivoted_selects_largest_remaining_pivot_and_zeroes_nullspace() {
        // Rank-1 outer product of [1, 2, 3]: largest diagonal is index 2 (9.0).
        let v = [1.0, 2.0, 3.0];
        let mut m = vec![0.0; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = v[r] * v[c];
            }
        }
        let (inv, rk) = sym_invsym_pivoted(&m, 3);
        assert_eq!(rk, 1);
        assert_eq!(inv[0], 0.0);
        assert_eq!(inv[4], 0.0);
        assert!((inv[8] - 1.0 / 9.0).abs() < 1e-14);

        // Negative or below-1e-19 diagonals are never inverted.
        let (inv_neg, rk_neg) = sym_invsym_pivoted(&[2.0, 0.0, 0.0, -1.0], 2);
        assert_eq!(rk_neg, 1);
        assert!((inv_neg[0] - 0.5).abs() < 1e-14);
        assert_eq!(inv_neg[3], 0.0);

        let (inv_tiny, rk_tiny) = sym_invsym_pivoted(&[1.0, 0.0, 0.0, 1e-20], 2);
        assert_eq!(rk_tiny, 1);
        assert_eq!(inv_tiny[3], 0.0);
    }

    #[test]
    fn sweeps_of_many_pivots_match_one_pivot_at_a_time_bit_by_bit() {
        // Numbers from 0 to 1 without a pattern that a sweep could show.
        let noise = |k: usize| (k as f64 * 0.754_877_666_246_692_8 + 0.31).sin().abs() * 97.0 % 1.0;
        let rows = |n: usize, count: usize, cell: &dyn Fn(usize, usize) -> f64| {
            let mut a = vec![0.0; n * n];
            for r in 0..count {
                let row: Vec<f64> = (0..n).map(|c| cell(r, c)).collect();
                for (i, x) in row.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    for (cell, y) in a[i * n..].iter_mut().zip(&row) {
                        *cell += x * y;
                    }
                }
            }
            a
        };
        let limit = SWEEP_ONE_BY_ONE;
        for n in [2, 9, 31, limit + 1, 2 * SWEEP_CELLS, 4 * SWEEP_CELLS, 151] {
            let full = |r: usize, c: usize| noise(r * n + c) - 0.5;
            // A constant, a variable, and one dummy of two factors.
            let dummies = |r: usize, c: usize| match c {
                0 => 1.0,
                1 => noise(r) - 0.5,
                _ => f64::from(u8::from(c == 2 + r % (n / 2) || c == n / 2 + 1 + r * r % n)),
            };
            let near = |r: usize, c: usize| match (c / 5).abs_diff(r / 9 % (n / 5 + 1)) {
                0 => noise(r * n + c) - 0.4,
                _ => 0.0,
            };
            let mut signs = rows(n, n, &dummies);
            for (k, cell) in signs.iter_mut().enumerate() {
                if *cell == 0.0 && noise(k) < 0.7 {
                    *cell = -0.0;
                }
            }
            for k in 0..n * n {
                signs[k] = signs[k / n + k % n * n];
            }
            let mut broken = rows(n, n, &full);
            broken[n - 1] = f64::NAN;
            broken[n * (n - 1)] = f64::NAN;
            broken[n * n - 1] = f64::INFINITY;
            let designs = [
                ("full rank", rows(n, 2 * n, &full)),
                ("low rank", rows(n, n / 3 + 1, &full)),
                ("dummies", rows(n, 6 * n, &dummies)),
                ("few neighbours", rows(n, 5 * n, &near)),
                ("negative zeros", signs),
                ("not finite", broken),
                ("no pivots", vec![0.0; n * n]),
            ];
            for (name, a) in designs {
                let optimizer = |sweeps| opt_core::sym_invsym_pivoted(&a, n, sweeps);
                for ((many, many_rank), (one, one_rank)) in [
                    (invsym_pivoted(&a, n, 0), invsym_pivoted(&a, n, n)),
                    (optimizer(sweep_waiting), optimizer(sweep_all_by_rows)),
                ] {
                    assert_eq!(many_rank, one_rank, "{name}, n={n}");
                    for (k, (x, y)) in many.iter().zip(&one).enumerate() {
                        let same = x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
                        assert!(same, "{name}, n={n}, cell {k}: {x:e} and {y:e}");
                    }
                }
                for tested in [(0..n).collect(), (1..n).step_by(2).collect::<Vec<_>>()] {
                    let free = |many| ml::free_beside(&a, n, &tested, many);
                    assert_eq!(free(0), free(usize::MAX), "{name}, n={n}");
                }
            }
        }
    }

    #[test]
    fn aie279_m9_invert_is_bit_identical_to_full_row_gauss_jordan() {
        fn reference(a: &[f64], n: usize) -> Option<Vec<f64>> {
            let mut m = a.to_vec();
            let mut inv: Vec<f64> = (0..n * n).map(|k| f64::from(k % (n + 1) == 0)).collect();
            let scale = (0..n)
                .map(|i| m[i * n + i].abs())
                .fold(0.0f64, f64::max)
                .max(f64::MIN_POSITIVE);
            for col in 0..n {
                let pivot = (col..n).max_by(|&x, &y| {
                    let (x, y) = (m[x * n + col].abs(), m[y * n + col].abs());
                    x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)
                })?;
                let pv = m[pivot * n + col];
                if pv.abs() <= 1e-14 * scale || !pv.is_finite() {
                    return None;
                }
                for j in 0..n {
                    m.swap(pivot * n + j, col * n + j);
                    inv.swap(pivot * n + j, col * n + j);
                    m[col * n + j] /= pv;
                    inv[col * n + j] /= pv;
                }
                for r in (0..n).filter(|&r| r != col) {
                    let f = m[r * n + col];
                    if f != 0.0 {
                        for j in 0..n {
                            m[r * n + j] -= f * m[col * n + j];
                            inv[r * n + j] -= f * inv[col * n + j];
                        }
                    }
                }
            }
            Some(inv)
        }
        let bits =
            |v: Option<Vec<f64>>| v.map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        for n in [0usize, 1, 2, 3, 7, 16, 33, 63, 64, 65, 66, 67, 131] {
            // Diagonally weak and partly zero, so rows are exchanged and `f == 0` rows occur.
            let dense: Vec<f64> = (0..n * n)
                .map(|k| {
                    let (r, c) = ((k / n) as f64, (k % n) as f64);
                    if (k / n + 2 * (k % n)) % 5 == 0 {
                        0.0
                    } else {
                        (1.3 * r + 0.7 * c * c + 0.9 * r * c + 0.1).sin()
                            * (1.0 + 1e3 * f64::from(k % 7 == 1))
                    }
                })
                .collect();
            let inverse = reference(&dense, n);
            assert!(n == 1 || inverse.is_some(), "n={n}");
            assert_eq!(bits(invert(&dense, n)), bits(inverse), "n={n}");
            // Needs eight columns for each pivot that waits
            let waiting = |a: &[f64]| match n {
                128.. => gauss_jordan_waiting::<16>(a, n),
                64.. => gauss_jordan_waiting::<8>(a, n),
                8.. => gauss_jordan_waiting::<1>(a, n),
                _ => reference(a, n),
            };
            assert_eq!(bits(waiting(&dense)), bits(invert(&dense, n)), "n={n}");
            // Of several largest cells in a column, the last one is the pivot
            let whole: Vec<f64> = (0..n * n)
                .map(|k| {
                    let (r, c) = ((k / n) as f64, (k % n) as f64);
                    (2.0 * (1.3 * r + 0.7 * c * c + 0.9 * r * c + 0.1).sin()).round()
                })
                .collect();
            let inverse = reference(&whole, n);
            assert!(n < 63 || inverse.is_some(), "n={n}");
            assert_eq!(bits(waiting(&whole)), bits(inverse.clone()), "n={n}");
            assert_eq!(bits(invert(&whole, n)), bits(inverse), "n={n}");
            if n >= 2 {
                let mut singular = dense.clone();
                singular.copy_within(0..n, n);
                assert_eq!(bits(invert(&singular, n)), bits(reference(&singular, n)));
                assert_eq!(bits(waiting(&singular)), bits(reference(&singular, n)));
                let mut poisoned = dense;
                poisoned[n + 1] = f64::NAN;
                let is_refused = reference(&poisoned, n).is_none();
                assert_eq!(invert(&poisoned, n).is_none(), is_refused);
                assert_eq!(waiting(&poisoned).is_none(), is_refused);
            }
        }
    }

    #[test]
    fn aie279_m8_ml_common_faer_la_parity() {
        // 1. `sym_eigen`, `sym_ginv`, `sym_invsym_pivoted` across full-rank, rank-deficient,
        //    zero-row, and extreme-scale (`1e150` / `1e-150`) symmetric matrices (both n < 8 and n >= 8).
        for (n, rank_k, scale) in [
            (0, 0, 1.0),
            (1, 1, 3.5),
            (5, 4, 1.0),
            (14, 10, 1.0),
            (12, 12, 1e140),
            (12, 12, 1e-140),
        ] {
            let mut a = vec![0.0; n * n];
            for k in 0..rank_k {
                let mut v = vec![0.0; n];
                for (i, vi) in v.iter_mut().enumerate() {
                    *vi = (((i + 1) * (k + 1)) as f64 * 0.37 + (k as f64) * 0.71).sin();
                }
                let wt = 0.5 + (k as f64) * 0.35;
                for r in 0..n {
                    for c in 0..n {
                        a[r * n + c] += scale * wt * v[r] * v[c];
                    }
                }
            }
            let (vals, vecs) = sym_eigen(&a, n);
            let (vals_ref, _) = sym_eigen_jacobi(&a, n);
            assert_eq!(vals.len(), n);
            assert_eq!(vecs.len(), n * n);
            let mut s1 = vals.clone();
            let mut s2 = vals_ref.clone();
            s1.sort_by(f64::total_cmp);
            s2.sort_by(f64::total_cmp);
            for (x, y) in s1.iter().zip(&s2) {
                if scale > 1e-100 && scale < 1e100 {
                    assert!(
                        (x - y).abs() <= 1e-10 * scale.max(1.0),
                        "n={n} scale={scale} eig mismatch: {x} vs {y}"
                    );
                }
            }
            // Reconstruction `V diag(vals) V' == A` and orthonormality `V' V == I`.
            for r in 0..n {
                for c in 0..n {
                    let rec: f64 = (0..n)
                        .map(|k| vecs[r * n + k] * vals[k] * vecs[c * n + k])
                        .sum();
                    assert!(
                        (rec - a[r * n + c]).abs() <= 1e-11 * scale.max(1.0) * (n as f64),
                        "n={n} scale={scale} rec[{r},{c}]: {rec} vs {}",
                        a[r * n + c]
                    );
                    let dot: f64 = (0..n).map(|k| vecs[k * n + r] * vecs[k * n + c]).sum();
                    let expected = if r == c { 1.0 } else { 0.0 };
                    assert!((dot - expected).abs() < 1e-11, "ortho[{r},{c}] = {dot}");
                }
            }

            if n > 0 {
                let (g, rk) = sym_ginv(&a, n);
                assert_eq!(rk, rank_k, "n={n} scale={scale} sym_ginv rank");
                // Moore-Penrose identity `A * G * A == A` and `G * A * G == G`.
                let ag = matmul(&a, &g, n, n, n);
                let aga = matmul(&ag, &a, n, n, n);
                let gag = matmul(&g, &ag, n, n, n);
                let a_max = a.iter().map(|x| x.abs()).fold(0.0f64, f64::max).max(1e-300);
                let g_max = g.iter().map(|x| x.abs()).fold(0.0f64, f64::max).max(1e-300);
                for i in 0..n * n {
                    assert!(
                        (aga[i] - a[i]).abs() <= 1e-8 * a_max,
                        "n={n} scale={scale} AGA[{i}]: {} vs {} (a_max={a_max})",
                        aga[i],
                        a[i]
                    );
                    assert!(
                        (gag[i] - g[i]).abs() <= 1e-8 * g_max,
                        "n={n} scale={scale} GAG[{i}]: {} vs {} (g_max={g_max})",
                        gag[i],
                        g[i]
                    );
                }
                if scale == 1.0 {
                    // `sym_invsym_pivoted` matches `A * inv * A == A` and exact symmetry.
                    let (inv, rk_inv) = sym_invsym_pivoted(&a, n);
                    assert_eq!(rk_inv, rank_k, "n={n} invsym rank");
                    let aia = matmul(&matmul(&a, &inv, n, n, n), &a, n, n, n);
                    for r in 0..n {
                        for c in 0..n {
                            assert_eq!(inv[r * n + c], inv[c * n + r]);
                            assert!((aia[r * n + c] - a[r * n + c]).abs() < 1e-8);
                        }
                    }
                }
            }
        }

        // 2. Non-square `matmul` and clustered/unclustered `sandwich` vs scalar reference.
        let (rn, rm, rp) = (11, 13, 9);
        let ma: Vec<f64> = (0..rn * rm)
            .map(|i| ((i * 5 + 1) as f64 * 0.17).sin())
            .collect();
        let mb: Vec<f64> = (0..rm * rp)
            .map(|i| ((i * 7 + 2) as f64 * 0.23).cos())
            .collect();
        let got_mm = matmul(&ma, &mb, rn, rm, rp);
        for i in 0..rn {
            for j in 0..rp {
                let ref_v: f64 = (0..rm).map(|k| ma[i * rm + k] * mb[k * rp + j]).sum();
                assert!((got_mm[i * rp + j] - ref_v).abs() < 1e-12);
            }
        }

        let p = 10;
        let n_obs = 40;
        let bread: Vec<f64> = (0..p * p)
            .map(|idx| {
                let (r, c) = (idx / p, idx % p);
                if r == c {
                    2.0
                } else {
                    0.05 * ((r + c) as f64).sin()
                }
            })
            .collect();
        let scores: Vec<f64> = (0..n_obs * p)
            .map(|i| ((i * 11 + 3) as f64 * 0.13).cos())
            .collect();
        let w: Vec<f64> = (0..n_obs).map(|i| 1.0 + (i % 4) as f64 * 0.25).collect();
        let cl: Vec<usize> = (0..n_obs).map(|i| i % 8).collect();
        let v_cl = sandwich(&bread, p, &scores, &w, None, Some((&cl, 8)), n_obs as f64);
        let mut sums = vec![0.0; 8 * p];
        for i in 0..n_obs {
            for a in 0..p {
                sums[cl[i] * p + a] += w[i] * scores[i * p + a];
            }
        }
        let mut meat_ref = vec![0.0; p * p];
        for g in 0..8 {
            for a in 0..p {
                for c in 0..p {
                    meat_ref[a * p + c] += sums[g * p + a] * sums[g * p + c];
                }
            }
        }
        let mut v_ref = matmul(&matmul(&bread, &meat_ref, p, p, p), &bread, p, p, p);
        for x in &mut v_ref {
            *x *= 8.0 / 7.0;
        }
        for i in 0..p * p {
            assert!((v_cl[i] - v_ref[i]).abs() < 1e-11);
        }
    }

    #[test]
    fn rounding_of_a_variance_is_seen_where_large_numbers_cancel() {
        // More than there can be strong directions.
        let p = 80;
        let unit = |i: usize, j: usize| f64::from(u8::from(i == j));
        let cells = |of: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            (0..p * p).map(|at| of(at / p, at % p)).collect()
        };
        let rounding = |bread: &[f64], meat: &[f64], count: usize| {
            let v = bread.around(meat, p, 1.0, count);
            sandwich_rounding(&v, bread, meat, p, 1.0, count, &v)
        };
        let plain = rounding(&cells(&unit), &cells(&unit), 20);
        assert!(plain > 1e-16 && plain < 1e-14, "{plain:e}");
        // Products that are not symmetric.
        let ones = cells(&unit);
        let mut products = ones.clone();
        products[1] += 2e-12;
        let uneven = sandwich_rounding(&ones, &ones, &ones, p, 1.0, 20, &products);
        assert!((uneven - plain - 3e-12).abs() < 1e-15, "{uneven:e}");
        // The scores of the first two columns nearly add up to zero, and the variances want their sum.
        let of_two = |i: usize, j: usize| i < 2 && j < 2;
        let bread = cells(&|i, j| {
            if of_two(i, j) {
                1.0 + 1e-4 * unit(i, j)
            } else {
                unit(i, j)
            }
        });
        let meat = cells(&|i, j| match of_two(i, j) {
            true if i != j => -1.0,
            _ => unit(i, j),
        });
        let cancelled = rounding(&bread, &meat, 20);
        assert!(
            cancelled > 1e5 * plain && cancelled < 1e10 * plain,
            "{cancelled:e}"
        );
        // Long sums round more.
        let long = rounding(&bread, &meat, 25_600);
        assert!((long / cancelled - 20.0).abs() < 1e-6, "{long:e}");
        // Nearly all variance is from the first column, and nothing cancels.
        let bread = cells(&|i, j| if i == 0 || j == 0 { 1.0 } else { unit(i, j) });
        let meat = cells(&|i, j| {
            if i == 0 {
                1e6 * unit(i, j)
            } else {
                1e-6 * unit(i, j)
            }
        });
        let strong = rounding(&bread, &meat, 2_560_000);
        assert!(strong > 0.0 && strong < 1e-14, "{strong:e}");
        let missing = cells(&|_, _| f64::NAN);
        assert_eq!(rounding(&bread, &missing, 20), f64::INFINITY);
    }

    #[test]
    fn clusters_of_whole_groups_are_found() {
        // Eight groups of six rows with a dummy for all but the first, and a regressor.
        let (n, k) = (48, 8);
        let group = |i: usize| i % 8;
        let mut x = vec![0.0; n * k];
        for i in 0..n {
            x[i * k] = i as f64;
            if group(i) > 0 {
                x[i * k + group(i)] = 1.0;
            }
        }
        let rows = DesignRows::nonzero_of(&x, n, k);
        let is_found = |rows: &DesignRows<'_>, cluster: &dyn Fn(usize) -> usize| {
            let ids: Vec<usize> = (0..n).map(cluster).collect();
            clusters_are_groups(rows, k, &ids, ids.iter().max().unwrap() + 1)
        };
        for rows in [&rows, &DesignRows::all(&x, n, k)] {
            assert!(is_found(rows, &group));
            assert!(is_found(rows, &|i| group(i) / 2));
            assert!(!is_found(rows, &|i| i / 6));
            assert!(!is_found(rows, &|i| i));
            // The last rows are in other clusters. Then four of eight clusters are whole groups, or three:
            // the first group has no dummy.
            let but_the_last = |rows: usize| move |i: usize| (i + usize::from(i >= n - rows)) % 8;
            assert!(is_found(rows, &but_the_last(3)));
            assert!(!is_found(rows, &but_the_last(4)));
        }
    }
}
