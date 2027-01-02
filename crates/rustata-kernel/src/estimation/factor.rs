//! Stata factor-variable parser, design-matrix expander, canonical stripe generator,
//! and reusable fitted-design evaluator for out-of-sample `predict`.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::dataset::ts_ops::{
    MAX_DIFFERENCE_ORDER, TsChain, TsOperator, TsVarRef, eval_ts_chain, parse_ts_varname,
    resolve_layout, resolve_ts_base_var_index, ts_column,
};
use crate::dataset::{ColumnData, FxBuildHasher, StataDataset, StataNum, StataValue};
use crate::estimation::design_column::{CellColumn, CellRows, ColumnRef};
use crate::estimation::estimability::{DesignAliasSnapshot, DesignAliases};
use crate::estimation::sample::SampleIndexMap;
use crate::session::SessionError;

mod single_levels;
pub(crate) use single_levels::{WithoutFvsetBase, set_thread_user_version};

/// Base-level selection policy for a Stata factor operator (`i.`, `ib#.`, `ibn.`, `ib(first|last|freq).`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BaseSpec {
    /// Default `i.` (smallest observed level in the estimation sample).
    Default,
    /// Explicit `ib(first).` (smallest observed level).
    First,
    /// Explicit `ib(last).` (largest observed level).
    Last,
    /// Explicit `ib(freq).` (most frequent level; tie-break: smallest level).
    Freq,
    /// Explicit `ibn.` (no base omitted; smallest level tagged `bn.`).
    None,
    /// Explicit numeric base level `ib#.`.
    Level(i64),
}

/// A single atomic component inside a term or `#` interaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FactorAtom {
    /// Continuous variable (`x`, `c.x`, `o.x`, `co.x`).
    Continuous {
        var: String,
        explicit_c: bool,
        omitted: bool,
    },
    /// Categorical factor variable (`i.g`, `ib2.g`, `ibn.g`, `ib(last).g`, `ib(freq).g`, or bare `g` inside `#`/`##`).
    Factor {
        var: String,
        base: BaseSpec,
        omitted: bool,
    },
    /// Specific single-level indicator (`2.g`, `2b.g`, `2o.g`, `2bn.g`).
    SingleLevel {
        var: String,
        level: i64,
        base: bool,
        base_none: bool,
        omitted: bool,
    },
}

impl FactorAtom {
    #[must_use]
    pub fn var_name(&self) -> &str {
        match self {
            Self::Continuous { var, .. }
            | Self::Factor { var, .. }
            | Self::SingleLevel { var, .. } => var,
        }
    }

    #[must_use]
    pub const fn is_factor(&self) -> bool {
        !matches!(self, Self::Continuous { .. })
    }
}

/// A single main term or `#`-interaction term (after `##` full-factorial expansion).
#[derive(Debug, Clone)]
pub struct InteractionTerm {
    pub atoms: Vec<FactorAtom>,
    /// `##` made this main effect. That is how it was typed, not a part of what it is.
    from_double: bool,
    /// The bases that a level of the same variable swallowed (`2.g#ib3.g`, `ib(last).(2.g)`).
    swallowed: Vec<SwallowedBase>,
}

impl PartialEq for InteractionTerm {
    fn eq(&self, other: &Self) -> bool {
        self.atoms == other.atoms
    }
}

impl Eq for InteractionTerm {}

impl InteractionTerm {
    #[must_use]
    pub fn new(atoms: Vec<FactorAtom>) -> Self {
        Self {
            atoms,
            from_double: false,
            swallowed: Vec::new(),
        }
    }
}

/// Parsed Stata RHS term list (after expanding all `##` and `#` operators).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedTermList {
    pub terms: Vec<InteractionTerm>,
}

impl ParsedTermList {
    /// Deduplicated list of underlying dataset variable names referenced across all terms,
    /// preserving first-seen order.
    #[must_use]
    pub fn referenced_variables(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut vars = Vec::new();
        for term in &self.terms {
            for atom in &term.atoms {
                let name = atom.var_name();
                if seen.insert(name.to_string()) {
                    vars.push(name.to_string());
                }
            }
        }
        vars
    }
}

/// Stata factor-level tag inside a canonical stripe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LevelTag {
    Normal,
    Base,
    BaseNone,
    Omitted,
}

/// One component of a fitted design-matrix column (used for stripe formatting and `predict`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FittedComponent {
    Continuous {
        var: String,
        omitted_tag: bool,
    },
    FactorLevel {
        var: String,
        level: i64,
        tag: LevelTag,
    },
    Constant,
}

/// Metadata for a single column in the expanded design matrix and `e(b)`/`e(V)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedColumnSpec {
    /// Canonical Stata `(equation, term)` stripe.
    pub stripe: (String, String),
    /// Components evaluated to produce this column's value on any row.
    pub components: Vec<FittedComponent>,
    /// True if this column is a factor base level (`b.`).
    pub is_base: bool,
    /// True if this column corresponds to an empty interaction cell (0 active observations).
    pub is_empty: bool,
    /// True if this column is an explicit duplicate of an earlier column (`x x`).
    pub is_duplicate: bool,
    /// True if this column is excluded from the active solver matrix (base, empty, duplicate,
    /// explicit `o.`, or post-fit collinear drop).
    pub is_omitted: bool,
    /// True if this column was omitted due to binary perfect prediction (`logit` `e(rules)`):
    /// rows where this column evaluates to anything but [`Self::perfect_pred_kept_value`]
    /// predict missing `.` in `predict` (Stata's rule `x != c2`).
    #[serde(default)]
    pub drops_predicted_obs: bool,
    /// The value of a perfect-prediction omitted column at the observations kept in the
    /// estimation (the `e(rules)` column `c2`): `0` for an indicator whose `1` level predicted
    /// the outcome, `1` for one whose `0` level did, `10` for `x = 10 + d`.
    #[serde(default)]
    pub perfect_pred_kept_value: f64,
}

// `perfect_pred_kept_value` is a finite data value (never NaN), so equality is reflexive.
impl Eq for FittedColumnSpec {}

impl FittedColumnSpec {
    /// True if a perfect-prediction rule excludes a row where this column is `value`. Black-box
    /// Stata 19.5: both sides are rounded to `float`, for an interaction after the multiplication.
    fn is_excluded(&self, value: impl FnOnce() -> f64) -> bool {
        self.drops_predicted_obs && value() as f32 != self.perfect_pred_kept_value as f32
    }

    /// Recompute the canonical Stata stripe term string from `components` and `is_omitted`.
    #[must_use]
    pub fn format_stripe_term(components: &[FittedComponent], is_omitted: bool) -> String {
        if components.len() == 1 {
            match &components[0] {
                FittedComponent::Constant => {
                    if is_omitted {
                        "o._cons".to_string()
                    } else {
                        "_cons".to_string()
                    }
                }
                FittedComponent::Continuous { var, omitted_tag } => {
                    if *omitted_tag || is_omitted {
                        with_operator_prefix("o", var)
                    } else {
                        var.clone()
                    }
                }
                FittedComponent::FactorLevel { var, level, tag } => match tag {
                    LevelTag::Base => with_operator_prefix(&format!("{level}b"), var),
                    LevelTag::BaseNone => {
                        if is_omitted {
                            with_operator_prefix(&format!("{level}bno"), var)
                        } else {
                            with_operator_prefix(&format!("{level}bn"), var)
                        }
                    }
                    LevelTag::Omitted => with_operator_prefix(&format!("{level}o"), var),
                    LevelTag::Normal => {
                        if is_omitted {
                            with_operator_prefix(&format!("{level}o"), var)
                        } else {
                            with_operator_prefix(&format!("{level}"), var)
                        }
                    }
                },
            }
        } else {
            let parts: Vec<String> = components
                .iter()
                .map(|comp| match comp {
                    FittedComponent::Constant => {
                        if is_omitted {
                            "o._cons".to_string()
                        } else {
                            "_cons".to_string()
                        }
                    }
                    FittedComponent::Continuous { var, omitted_tag } => {
                        if *omitted_tag || is_omitted {
                            with_operator_prefix("co", var)
                        } else {
                            with_operator_prefix("c", var)
                        }
                    }
                    FittedComponent::FactorLevel { var, level, tag } => match tag {
                        LevelTag::Base => with_operator_prefix(&format!("{level}b"), var),
                        LevelTag::BaseNone => {
                            if is_omitted {
                                with_operator_prefix(&format!("{level}bno"), var)
                            } else {
                                with_operator_prefix(&format!("{level}bn"), var)
                            }
                        }
                        LevelTag::Omitted => with_operator_prefix(&format!("{level}o"), var),
                        LevelTag::Normal => {
                            if is_omitted {
                                with_operator_prefix(&format!("{level}o"), var)
                            } else {
                                with_operator_prefix(&format!("{level}"), var)
                            }
                        }
                    },
                })
                .collect();
            parts.join("#")
        }
    }

    /// Mark this column as omitted (e.g., dropped for collinearity during estimation) and
    /// update its canonical Stata stripe string (`o.` / `co.` / `#o.`).
    pub fn mark_omitted(&mut self) {
        self.is_omitted = true;
        for comp in &mut self.components {
            match comp {
                FittedComponent::Continuous { omitted_tag, .. } => {
                    *omitted_tag = true;
                }
                FittedComponent::FactorLevel { tag, .. } => {
                    if *tag == LevelTag::Normal {
                        *tag = LevelTag::Omitted;
                    }
                }
                FittedComponent::Constant => {}
            }
        }
        self.stripe.1 = Self::format_stripe_term(&self.components, true);
    }
}

/// Prefix factor operator `op` onto a stripe variable: `o.x`, `c.x`, but `oL.x`, `cL.x`,
/// `coLD.x` when the variable already carries time-series operators (matching Stata).
fn with_operator_prefix(op: &str, var: &str) -> String {
    if var.contains('.') {
        format!("{op}{var}")
    } else {
        format!("{op}.{var}")
    }
}

/// How [`FittedDesignSpec::evaluate_row`] handles an out-of-sample observation whose factor
/// variable takes a finite integer level not observed during estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnseenLevelPolicy {
    /// Treat unseen finite levels as `0.0` for all fitted indicator columns (Stata `predict, xb`).
    Zero,
    /// Return `None` (missing `.`) whenever any factor variable takes a level outside the
    /// fitted level set (used for strict unseen-level detection / absorbed-FE semantics).
    Missing,
}

/// Reusable fitted-design specification preserved on an estimation result so `predict` can
/// re-evaluate the exact fitted factor levels and interactions on arbitrary rows after `sort`/`drop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedDesignSpec {
    pub equation: String,
    pub columns: Vec<FittedColumnSpec>,
    /// Exact sorted observed levels for every factor variable in the estimation sample.
    pub factor_levels: BTreeMap<String, Vec<i64>>,
    pub include_constant: bool,
    /// The omitted columns' linear dependence on the active ones over `e(sample)` (`margins`
    /// estimability), fixed when the estimation is posted so later data edits never change it
    /// (see [`crate::estimation::estimability`]); `None` before posting or when unavailable.
    #[serde(default)]
    pub aliases: Option<DesignAliases>,
    /// O(1) CoW snapshot of the estimation-time columns/sample so `aliases` can be computed lazily
    /// only if `margins` or `estimates save` actually asks for it.
    #[serde(skip)]
    pub alias_snapshot: Option<Arc<DesignAliasSnapshot>>,
}

impl PartialEq for FittedDesignSpec {
    fn eq(&self, other: &Self) -> bool {
        self.equation == other.equation
            && self.columns == other.columns
            && self.factor_levels == other.factor_levels
            && self.include_constant == other.include_constant
            && self.aliases == other.aliases
    }
}

impl Eq for FittedDesignSpec {}

impl FittedDesignSpec {
    /// Resolve [`DesignAliases`]: returns cached `aliases` if already materialized, else computes
    /// from the estimation-time CoW `alias_snapshot` (immune to later dataset edits), else falls
    /// back to `dataset`/`esample`.
    #[must_use]
    pub fn resolve_aliases(
        &self,
        dataset: &StataDataset,
        esample: &[bool],
    ) -> Option<DesignAliases> {
        if let Some(ref aliases) = self.aliases {
            return Some(aliases.clone());
        }
        if let Some(ref snap) = self.alias_snapshot {
            return DesignAliases::compute_from_snapshot(self, snap);
        }
        DesignAliases::compute(self, dataset, esample)
    }
    #[must_use]
    pub fn n_cols(&self) -> usize {
        self.columns.len()
    }

    #[must_use]
    pub fn active_col_indices(&self) -> Vec<usize> {
        self.columns
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (!c.is_omitted).then_some(i))
            .collect()
    }

    #[must_use]
    pub fn stripes(&self) -> Vec<(String, String)> {
        self.columns.iter().map(|c| c.stripe.clone()).collect()
    }

    /// Mark column `col_idx` as collinear/omitted and update its Stata `o.` stripe.
    pub fn mark_collinear_omitted(&mut self, col_idx: usize) {
        if let Some(col) = self.columns.get_mut(col_idx) {
            col.mark_omitted();
        }
    }

    /// Mark column `col_idx` as omitted due to perfect prediction (`logit` / `probit`
    /// `e(rules)`), keeping the observations where it equals `kept_value`: rows where it
    /// evaluates to anything else predict missing `.`.
    pub fn mark_perfect_pred_omitted(&mut self, col_idx: usize, kept_value: f64) {
        if let Some(col) = self.columns.get_mut(col_idx) {
            col.mark_omitted();
            col.drops_predicted_obs = true;
            col.perfect_pred_kept_value = kept_value;
        }
    }

    /// Validate that every variable referenced by this fitted design still exists in `dataset`
    /// and is numeric (so `predict p if 0` after `drop x` fails with `_rc = 111`, matching Stata).
    pub fn validate_variables_present(&self, dataset: &StataDataset) -> Result<(), SessionError> {
        let mut checked: HashSet<&str> = HashSet::new();
        for col in &self.columns {
            for comp in &col.components {
                let var_name = match comp {
                    FittedComponent::Continuous { var, .. }
                    | FittedComponent::FactorLevel { var, .. } => var.as_str(),
                    FittedComponent::Constant => continue,
                };
                if !checked.insert(var_name) {
                    continue;
                }
                if let Some(var) = dataset.variable(var_name) {
                    if !var.storage_type().is_numeric() {
                        return Err(SessionError::type_mismatch(format!(
                            "variable {var_name} is string; numeric variable required"
                        )));
                    }
                } else if let Some(ts_ref) = parse_ts_varname(var_name)
                    && !ts_ref.chain.is_identity()
                {
                    let _ = resolve_layout(dataset)?;
                    let base_idx = resolve_ts_base_var_index(dataset, &ts_ref.var)?;
                    if !dataset.variables()[base_idx].storage_type().is_numeric() {
                        return Err(SessionError::type_mismatch(format!(
                            "variable {} is string; numeric variable required",
                            ts_ref.var
                        )));
                    }
                } else {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {var_name} not found"),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Evaluate the fitted design vector for dataset row `row` (works after arbitrary
    /// `sort`/`keep`/`drop` and on out-of-sample rows).
    ///
    /// Returns `Ok(None)` when the row evaluates to Stata missing (`.`) — either because any
    /// referenced variable is missing on `row`, a factor variable has a non-integer/negative value
    /// on `row`, or `unseen_policy == UnseenLevelPolicy::Missing` and a factor variable takes a
    /// level absent from `self.factor_levels`.
    pub fn evaluate_row(
        &self,
        dataset: &StataDataset,
        row: usize,
        unseen_policy: UnseenLevelPolicy,
    ) -> Result<Option<Vec<f64>>, SessionError> {
        self.evaluate_row_with(dataset, row, unseen_policy, true)
    }

    fn evaluate_row_with(
        &self,
        dataset: &StataDataset,
        row: usize,
        unseen_policy: UnseenLevelPolicy,
        apply_rules: bool,
    ) -> Result<Option<Vec<f64>>, SessionError> {
        if row >= dataset.n_obs() {
            return Err(SessionError::runtime(
                198,
                format!(
                    "row index {row} out of bounds for dataset of {} obs",
                    dataset.n_obs()
                ),
            ));
        }

        if let Some(plan) = self.cached_design_plan(dataset) {
            let mut stack_vals = [0.0f64; 32];
            let mut heap_vals: Vec<f64>;
            let vals: &mut [f64] = if plan.var_sources.len() <= stack_vals.len() {
                &mut stack_vals[..plan.var_sources.len()]
            } else {
                heap_vals = vec![0.0f64; plan.var_sources.len()];
                &mut heap_vals
            };
            let mut values = Vec::new();
            let found = self.evaluate_row_into(
                &plan,
                dataset,
                row,
                unseen_policy,
                apply_rules,
                vals,
                &mut values,
            )?;
            return Ok(found.then_some(values));
        }

        self.evaluate_row_with_slow(dataset, row, unseen_policy, apply_rules)
    }

    /// Writes the design row into `values`; false when it evaluates to missing. `vals` has one
    /// element per variable of `plan`.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_row_into(
        &self,
        plan: &CachedDesignPlan,
        dataset: &StataDataset,
        row: usize,
        unseen_policy: UnseenLevelPolicy,
        apply_rules: bool,
        vals: &mut [f64],
        values: &mut Vec<f64>,
    ) -> Result<bool, SessionError> {
        if !populate_design_row_vals(plan, dataset, row, vals)?
            || !check_unseen_factor_levels(
                &self.factor_levels,
                &plan.factor_slots,
                vals,
                unseen_policy,
            )
        {
            return Ok(false);
        }
        values.clear();
        if plan.pin.get().is_some()
            && let Some(cells) = &plan.cells
        {
            if apply_rules && !cells.keeps_row(self, plan, vals) {
                return Ok(false);
            }
            values.resize(self.columns.len(), 0.0);
            cells.for_each_value(self, plan, vals, |ci, xi| values[ci] = xi);
            return Ok(true);
        }
        values.reserve_exact(self.columns.len());
        for (ci, col) in self.columns.iter().enumerate() {
            let col_slots = plan.slots_of(ci);
            if col.is_omitted {
                if apply_rules && col.is_excluded(|| eval_col_prod_cached(col, col_slots, vals)) {
                    return Ok(false);
                }
                values.push(0.0);
                continue;
            }
            values.push(eval_col_prod_cached(col, col_slots, vals));
        }
        Ok(true)
    }

    /// [`Self::evaluate_row`] with [`UnseenLevelPolicy::Zero`] for a loop over rows.
    pub(crate) fn rows<'a>(&'a self, dataset: &'a StataDataset) -> DesignRows<'a> {
        let pinned = self.pin_rows(dataset, &[]);
        let plan = match &pinned {
            Some(pinned) => Some(Rc::clone(&pinned.plan)),
            None => self.cached_design_plan(dataset),
        };
        DesignRows {
            design: self,
            dataset,
            vals: vec![0.0; plan.as_ref().map_or(0, |plan| plan.var_sources.len())],
            values: Vec::new(),
            plan,
            _pinned: pinned,
        }
    }

    fn evaluate_row_with_slow(
        &self,
        dataset: &StataDataset,
        row: usize,
        unseen_policy: UnseenLevelPolicy,
        apply_rules: bool,
    ) -> Result<Option<Vec<f64>>, SessionError> {
        // First validate presence & non-missingness of every referenced variable on this row.
        let mut var_values: HashMap<&str, f64> = HashMap::new();
        for col in &self.columns {
            for comp in &col.components {
                let var_name = match comp {
                    FittedComponent::Continuous { var, .. }
                    | FittedComponent::FactorLevel { var, .. } => var.as_str(),
                    FittedComponent::Constant => continue,
                };
                if var_values.contains_key(var_name) {
                    continue;
                }
                if let Some(var) = dataset.variable(var_name) {
                    if !var.storage_type().is_numeric() {
                        return Err(SessionError::type_mismatch(format!(
                            "variable {var_name} is string; numeric variable required"
                        )));
                    }
                    match var.data().get_num(row) {
                        Some(StataNum::Finite(v)) if v.is_finite() => {
                            var_values.insert(var_name, v);
                        }
                        _ => return Ok(None),
                    }
                } else if let Some(ts_ref) = parse_ts_varname(var_name)
                    && !ts_ref.chain.is_identity()
                {
                    let base_idx = resolve_ts_base_var_index(dataset, &ts_ref.var)?;
                    if !dataset.variables()[base_idx].storage_type().is_numeric() {
                        return Err(SessionError::type_mismatch(format!(
                            "variable {} is string; numeric variable required",
                            ts_ref.var
                        )));
                    }
                    match eval_ts_chain(dataset, &ts_ref.chain, &ts_ref.var, Some(row))? {
                        StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() => {
                            var_values.insert(var_name, v);
                        }
                        _ => return Ok(None),
                    }
                } else {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {var_name} not found"),
                    ));
                }
            }
        }

        // Under `UnseenLevelPolicy::Missing`, reject unseen, negative, or non-integer out-of-sample
        // factor values as missing. Under `UnseenLevelPolicy::Zero` (Stata `predict, xb`), finite
        // negative or fractional values simply fail all `level == v` indicator checks (evaluating to 0).
        if unseen_policy == UnseenLevelPolicy::Missing {
            for (fvar, fitted_levels) in &self.factor_levels {
                let Some(&raw_val) = var_values.get(fvar.as_str()) else {
                    continue;
                };
                let Some(int_val) = as_nonneg_integer(raw_val) else {
                    return Ok(None);
                };
                if fitted_levels.binary_search(&int_val).is_err() {
                    return Ok(None);
                }
            }
        }

        // Evaluate every column (omitted columns evaluate to 0.0 so `beta · row` stays exact;
        // perfect-prediction omitted columns return `Ok(None)` away from their kept value,
        // matching Stata `logit_p`'s rule `x != c2`).
        let mut values = Vec::with_capacity(self.columns.len());
        for col in &self.columns {
            if col.is_omitted {
                if apply_rules && col.drops_predicted_obs {
                    let mut prod = 1.0f64;
                    for comp in &col.components {
                        match comp {
                            FittedComponent::Constant => {}
                            FittedComponent::Continuous { var, .. } => {
                                prod *= var_values[var.as_str()];
                            }
                            FittedComponent::FactorLevel { var, level, .. } => {
                                let v = var_values[var.as_str()];
                                if as_nonneg_integer(v) != Some(*level) {
                                    prod = 0.0;
                                    break;
                                }
                            }
                        }
                    }
                    if col.is_excluded(|| prod) {
                        return Ok(None);
                    }
                }
                values.push(0.0);
                continue;
            }
            let mut prod = 1.0f64;
            for comp in &col.components {
                match comp {
                    FittedComponent::Constant => {}
                    FittedComponent::Continuous { var, .. } => {
                        prod *= var_values[var.as_str()];
                    }
                    FittedComponent::FactorLevel { var, level, .. } => {
                        let v = var_values[var.as_str()];
                        let matches = as_nonneg_integer(v) == Some(*level);
                        if !matches {
                            prod = 0.0;
                            break;
                        }
                    }
                }
            }
            values.push(prod);
        }

        Ok(Some(values))
    }

    /// Look up or build an ABA-verified per-schema resolution plan for `self.columns` so hot
    /// `evaluate_row` / `evaluate_xb` loops avoid per-row `HashMap` allocations and SipHash lookups.
    /// Returns `None` if any variable is missing, string, or abbreviated (falling back to the slow
    /// path so exact left-to-right missing-vs-error precedence and `varabbrev` semantics hold).
    fn cached_design_plan(&self, dataset: &StataDataset) -> Option<Rc<CachedDesignPlan>> {
        let schema_epoch = dataset.epochs().schema();
        let cols_ptr = self.columns.as_ptr() as usize;
        let cols_len = self.columns.len();

        let hit = DESIGN_PLAN_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            if let Some(pos) = cache.iter().position(|e| {
                e.schema_epoch == schema_epoch
                    && e.cols_ptr == cols_ptr
                    && e.cols_len == cols_len
                    && (e.pin.get().is_some() || e.matches_spec(self))
            }) {
                if pos != 0 {
                    let entry = cache.remove(pos);
                    cache.insert(0, entry);
                }
                Some(Rc::clone(&cache[0]))
            } else {
                None
            }
        });
        if hit.is_some() {
            return hit;
        }

        let built = Rc::new(CachedDesignPlan::try_build(
            self,
            dataset,
            schema_epoch,
            cols_ptr,
            cols_len,
        )?);
        DESIGN_PLAN_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            cache.insert(0, Rc::clone(&built));
            cache.truncate(DESIGN_PLAN_CACHE_CAP);
        });
        Some(built)
    }

    /// Announces a loop over rows. While the guard lives, [`Self::evaluate_xb`] with `beta` and
    /// [`Self::evaluate_row`] look only at the columns that a row can make non-zero, and give the
    /// same bits. The guard borrows the design, so its columns cannot change under the loop.
    pub(crate) fn pin_rows<'a>(
        &'a self,
        dataset: &StataDataset,
        beta: &'a [f64],
    ) -> Option<PinnedRows<'a>> {
        if self.columns.len() < MIN_PINNED_COLUMNS {
            return None;
        }
        let mut plan = CachedDesignPlan::try_build(
            self,
            dataset,
            dataset.epochs().schema(),
            self.columns.as_ptr() as usize,
            self.columns.len(),
        )?;
        plan.cells = Some(DesignCells::new(self, &plan));
        plan.pin.set(Some(if beta.iter().all(|b| b.is_finite()) {
            Pin::with_finite(beta)
        } else {
            Pin::default()
        }));
        let plan = Rc::new(plan);
        DESIGN_PLAN_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            cache.insert(0, Rc::clone(&plan));
            cache.truncate(DESIGN_PLAN_CACHE_CAP);
        });
        Some(PinnedRows {
            plan,
            _design: std::marker::PhantomData,
        })
    }

    fn evaluate_xb_with(
        &self,
        dataset: &StataDataset,
        row: usize,
        beta: &[f64],
        unseen_policy: UnseenLevelPolicy,
        apply_rules: bool,
    ) -> Result<Option<f64>, SessionError> {
        if beta.len() != self.columns.len() {
            return Err(SessionError::runtime(
                198,
                format!(
                    "coefficient vector length {} does not match fitted design width {}",
                    beta.len(),
                    self.columns.len()
                ),
            ));
        }
        if row >= dataset.n_obs() {
            return Err(SessionError::runtime(
                198,
                format!(
                    "row index {row} out of bounds for dataset of {} obs",
                    dataset.n_obs()
                ),
            ));
        }

        if let Some(plan) = self.cached_design_plan(dataset) {
            let mut stack_vals = [0.0f64; 32];
            let mut heap_vals: Vec<f64>;
            let vals: &mut [f64] = if plan.var_sources.len() <= stack_vals.len() {
                &mut stack_vals[..plan.var_sources.len()]
            } else {
                heap_vals = vec![0.0f64; plan.var_sources.len()];
                &mut heap_vals
            };
            if !populate_design_row_vals(&plan, dataset, row, vals)? {
                return Ok(None);
            }
            if !check_unseen_factor_levels(
                &self.factor_levels,
                &plan.factor_slots,
                vals,
                unseen_policy,
            ) {
                return Ok(None);
            }
            // The other columns would add `0 * b`, which changes nothing when every `b` is finite.
            if plan.pin.get() == Some(Pin::with_finite(beta))
                && let Some(cells) = &plan.cells
            {
                if apply_rules && !cells.keeps_row(self, &plan, vals) {
                    return Ok(None);
                }
                let mut acc = 0.0f64;
                cells.for_each_value(self, &plan, vals, |ci, xi| acc += xi * beta[ci]);
                return Ok(Some(acc));
            }
            let mut acc = 0.0f64;
            for (ci, (col, &bi)) in self.columns.iter().zip(beta.iter()).enumerate() {
                let col_slots =
                    &plan.comp_slots[plan.col_comp_offsets[ci]..plan.col_comp_offsets[ci + 1]];
                let xi = if col.is_omitted {
                    if apply_rules && col.is_excluded(|| eval_col_prod_cached(col, col_slots, vals))
                    {
                        return Ok(None);
                    }
                    0.0
                } else {
                    eval_col_prod_cached(col, col_slots, vals)
                };
                acc += xi * bi;
            }
            return Ok(Some(acc));
        }

        Ok(self
            .evaluate_row_with_slow(dataset, row, unseen_policy, apply_rules)?
            .map(|x_row| dot_row(&x_row, beta)))
    }

    /// Evaluate the linear predictor `x_i' * beta` for dataset row `row`.
    pub fn evaluate_xb(
        &self,
        dataset: &StataDataset,
        row: usize,
        beta: &[f64],
        unseen_policy: UnseenLevelPolicy,
    ) -> Result<Option<f64>, SessionError> {
        self.evaluate_xb_with(dataset, row, beta, unseen_policy, true)
    }

    /// The design row of the equation `eq` alone: calls `f(column, value)` for its columns in order,
    /// with 0 for omitted ones. `Some(false)` when the row evaluates to missing; `None` when only
    /// [`Self::evaluate_row`] can tell, because the design needs more than reading variables.
    pub(crate) fn for_each_equation_value(
        &self,
        dataset: &StataDataset,
        row: usize,
        eq: &str,
        mut f: impl FnMut(usize, f64),
    ) -> Result<Option<bool>, SessionError> {
        if row >= dataset.n_obs() {
            return Ok(None);
        }
        let Some(plan) = self.cached_design_plan(dataset) else {
            return Ok(None);
        };
        // A variable that was not read yet is NaN, which no variable holds.
        let mut stack_vals = [f64::NAN; 32];
        let mut heap_vals: Vec<f64>;
        let vals: &mut [f64] = if plan.var_sources.len() <= stack_vals.len() {
            &mut stack_vals
        } else {
            heap_vals = vec![f64::NAN; plan.var_sources.len()];
            &mut heap_vals
        };
        let columns = || {
            let columns = self.columns.iter().enumerate();
            columns.filter(|(_, col)| col.stripe.0 == eq)
        };
        for (ci, _) in columns() {
            for &slot in plan.slots_of(ci) {
                if vals[slot].is_nan() {
                    match plan.var_sources[slot].get(dataset, row)? {
                        Some(v) => vals[slot] = v,
                        None => return Ok(Some(false)),
                    }
                }
            }
        }
        for (ci, col) in columns() {
            if !col.is_omitted {
                f(ci, eval_col_prod_cached(col, plan.slots_of(ci), vals));
                continue;
            }
            if col.is_excluded(|| eval_col_prod_cached(col, plan.slots_of(ci), vals)) {
                return Ok(Some(false));
            }
            f(ci, 0.0);
        }
        Ok(Some(true))
    }

    /// [`Self::evaluate_xb`] ignoring the perfect-prediction rules (`e(rules)`): an observation the
    /// rules excluded still evaluates (its omitted columns are `0`), as Stata's equation-level
    /// `predict, score` does after `logit` / `probit` (black-box Stata 19.5).
    pub fn evaluate_xb_asif(
        &self,
        dataset: &StataDataset,
        row: usize,
        beta: &[f64],
        unseen_policy: UnseenLevelPolicy,
    ) -> Result<Option<f64>, SessionError> {
        self.evaluate_xb_with(dataset, row, beta, unseen_policy, false)
    }
}

const DESIGN_PLAN_CACHE_CAP: usize = 4;

enum ResolvedDesignVar {
    DirectNumeric(usize),
    TsNumeric { chain: TsChain, var: String },
}

impl ResolvedDesignVar {
    /// The value on a row, `None` if it is missing.
    #[inline]
    fn get(&self, dataset: &StataDataset, row: usize) -> Result<Option<f64>, SessionError> {
        let value = match self {
            Self::DirectNumeric(idx) => dataset.variables()[*idx].data().get_num(row),
            Self::TsNumeric { chain, var } => {
                match eval_ts_chain(dataset, chain, var, Some(row))? {
                    StataValue::Numeric(value) => Some(value),
                    _ => None,
                }
            }
        };
        Ok(match value {
            Some(StataNum::Finite(v)) if v.is_finite() => Some(v),
            _ => None,
        })
    }
}

struct CachedDesignPlan {
    schema_epoch: u64,
    cols_ptr: usize,
    cols_len: usize,
    var_names: Vec<String>,
    var_sources: Vec<ResolvedDesignVar>,
    comp_slots: Vec<usize>,
    col_comp_offsets: Vec<usize>,
    factor_slots: Vec<Option<usize>>,
    /// Set while a [`PinnedRows`] guard for this plan lives.
    pin: Cell<Option<Pin>>,
    cells: Option<DesignCells>,
}

/// Designs with fewer columns are walked column by column for every row.
const MIN_PINNED_COLUMNS: usize = 16;

/// Address and length of the coefficients that a pinned loop uses, zeros if one is not finite.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Pin(usize, usize);

impl Pin {
    fn with_finite(beta: &[f64]) -> Self {
        Self(beta.as_ptr() as usize, beta.len())
    }
}

/// Guard of [`FittedDesignSpec::pin_rows`].
pub(crate) struct PinnedRows<'a> {
    plan: Rc<CachedDesignPlan>,
    _design: std::marker::PhantomData<&'a FittedDesignSpec>,
}

impl Drop for PinnedRows<'_> {
    fn drop(&mut self) {
        self.plan.pin.set(None);
    }
}

/// Reads design rows into one buffer, with the variables looked up once ([`FittedDesignSpec::rows`]).
pub(crate) struct DesignRows<'a> {
    design: &'a FittedDesignSpec,
    dataset: &'a StataDataset,
    plan: Option<Rc<CachedDesignPlan>>,
    vals: Vec<f64>,
    values: Vec<f64>,
    _pinned: Option<PinnedRows<'a>>,
}

impl DesignRows<'_> {
    /// The design row, or `None` when it evaluates to missing.
    pub(crate) fn get(&mut self, row: usize) -> Result<Option<&[f64]>, SessionError> {
        let policy = UnseenLevelPolicy::Zero;
        let found = match &self.plan {
            Some(plan) if row < self.dataset.n_obs() => self.design.evaluate_row_into(
                plan,
                self.dataset,
                row,
                policy,
                true,
                &mut self.vals,
                &mut self.values,
            )?,
            _ => match self.design.evaluate_row(self.dataset, row, policy)? {
                Some(values) => {
                    self.values = values;
                    true
                }
                None => false,
            },
        };
        Ok(found.then_some(&self.values))
    }
}

/// The columns of every combination of levels.
type ColumnsByLevels = HashMap<Vec<i64>, Vec<usize>, FxBuildHasher>;

/// The columns of a design by the factor levels they need.
struct DesignCells {
    /// Omitted columns with a prediction rule.
    rules: Vec<usize>,
    /// Columns without a factor level.
    always: Vec<usize>,
    /// One entry per list of factor variables, given by their slots.
    terms: Vec<(Vec<usize>, ColumnsByLevels)>,
    scratch: RefCell<(Vec<i64>, Vec<usize>)>,
}

impl DesignCells {
    fn new(spec: &FittedDesignSpec, plan: &CachedDesignPlan) -> Self {
        let mut cells = Self {
            rules: Vec::new(),
            always: Vec::new(),
            terms: Vec::new(),
            scratch: RefCell::default(),
        };
        for (ci, col) in spec.columns.iter().enumerate() {
            if col.is_omitted {
                if col.drops_predicted_obs {
                    cells.rules.push(ci);
                }
                continue;
            }
            let (slots, levels): (Vec<usize>, Vec<i64>) = col
                .components
                .iter()
                .filter(|comp| !matches!(comp, FittedComponent::Constant))
                .zip(plan.slots_of(ci))
                .filter_map(|(comp, &slot)| match comp {
                    FittedComponent::FactorLevel { level, .. } => Some((slot, *level)),
                    _ => None,
                })
                .unzip();
            if slots.is_empty() {
                cells.always.push(ci);
                continue;
            }
            let term = match cells.terms.iter().position(|(s, _)| *s == slots) {
                Some(term) => term,
                None => {
                    cells.terms.push((slots, ColumnsByLevels::default()));
                    cells.terms.len() - 1
                }
            };
            cells.terms[term].1.entry(levels).or_default().push(ci);
        }
        cells
    }

    /// False if a perfect-prediction rule excludes the row.
    fn keeps_row(&self, spec: &FittedDesignSpec, plan: &CachedDesignPlan, vals: &[f64]) -> bool {
        self.rules.iter().all(|&ci| {
            let col = &spec.columns[ci];
            !col.is_excluded(|| eval_col_prod_cached(col, plan.slots_of(ci), vals))
        })
    }

    /// Calls `f(column, value)` in column order for every column that the row can make non-zero.
    fn for_each_value(
        &self,
        spec: &FittedDesignSpec,
        plan: &CachedDesignPlan,
        vals: &[f64],
        mut f: impl FnMut(usize, f64),
    ) {
        let (key, columns) = &mut *self.scratch.borrow_mut();
        columns.clone_from(&self.always);
        for (slots, by_levels) in &self.terms {
            key.clear();
            key.extend(
                slots
                    .iter()
                    .map_while(|&slot| as_nonneg_integer(vals[slot])),
            );
            if key.len() == slots.len()
                && let Some(found) = by_levels.get(key.as_slice())
            {
                columns.extend_from_slice(found);
            }
        }
        columns.sort_unstable();
        for &ci in columns.iter() {
            let xi = eval_col_prod_cached(&spec.columns[ci], plan.slots_of(ci), vals);
            f(ci, xi);
        }
    }
}

impl CachedDesignPlan {
    fn slots_of(&self, column: usize) -> &[usize] {
        &self.comp_slots[self.col_comp_offsets[column]..self.col_comp_offsets[column + 1]]
    }

    fn try_build(
        spec: &FittedDesignSpec,
        dataset: &StataDataset,
        schema_epoch: u64,
        cols_ptr: usize,
        cols_len: usize,
    ) -> Option<Self> {
        let mut var_names: Vec<String> = Vec::new();
        let mut var_sources: Vec<ResolvedDesignVar> = Vec::new();
        let mut name_to_slot: HashMap<&str, usize> = HashMap::new();
        let mut comp_slots: Vec<usize> = Vec::new();
        let mut col_comp_offsets: Vec<usize> = Vec::with_capacity(spec.columns.len() + 1);
        col_comp_offsets.push(0);

        for col in &spec.columns {
            for comp in &col.components {
                let var_name = match comp {
                    FittedComponent::Continuous { var, .. }
                    | FittedComponent::FactorLevel { var, .. } => var.as_str(),
                    FittedComponent::Constant => continue,
                };
                let slot = if let Some(&existing) = name_to_slot.get(var_name) {
                    existing
                } else {
                    let source = if let Some(idx) = dataset.variable_index(var_name) {
                        if !dataset.variables()[idx].storage_type().is_numeric() {
                            return None;
                        }
                        ResolvedDesignVar::DirectNumeric(idx)
                    } else if let Some(ts_ref) = parse_ts_varname(var_name)
                        && !ts_ref.chain.is_identity()
                    {
                        // Require an exact (non-abbreviated) base variable name so the cached plan
                        // cannot drift if `c(varabbrev)` toggles between calls.
                        let base_idx = dataset.variable_index(&ts_ref.var)?;
                        if !dataset.variables()[base_idx].storage_type().is_numeric() {
                            return None;
                        }
                        ResolvedDesignVar::TsNumeric {
                            chain: ts_ref.chain,
                            var: ts_ref.var,
                        }
                    } else {
                        return None;
                    };
                    let idx = var_names.len();
                    var_names.push(var_name.to_string());
                    var_sources.push(source);
                    name_to_slot.insert(var_name, idx);
                    idx
                };
                comp_slots.push(slot);
            }
            col_comp_offsets.push(comp_slots.len());
        }

        let factor_slots = spec
            .factor_levels
            .keys()
            .map(|fvar| name_to_slot.get(fvar.as_str()).copied())
            .collect();

        Some(Self {
            schema_epoch,
            cols_ptr,
            cols_len,
            var_names,
            var_sources,
            comp_slots,
            col_comp_offsets,
            factor_slots,
            pin: Cell::new(None),
            cells: None,
        })
    }

    /// ABA-proof verification against `spec`: checks every non-constant component variable name
    /// and every `factor_levels` key against the cached slots with zero hashing or allocation.
    fn matches_spec(&self, spec: &FittedDesignSpec) -> bool {
        if spec.columns.len() + 1 != self.col_comp_offsets.len()
            || spec.factor_levels.len() != self.factor_slots.len()
        {
            return false;
        }
        let mut t = 0usize;
        for (ci, col) in spec.columns.iter().enumerate() {
            if self.col_comp_offsets[ci] != t {
                return false;
            }
            for comp in &col.components {
                let var_name = match comp {
                    FittedComponent::Continuous { var, .. }
                    | FittedComponent::FactorLevel { var, .. } => var.as_str(),
                    FittedComponent::Constant => continue,
                };
                let Some(&slot) = self.comp_slots.get(t) else {
                    return false;
                };
                if self.var_names[slot] != var_name {
                    return false;
                }
                t += 1;
            }
        }
        if self.col_comp_offsets[spec.columns.len()] != t || t != self.comp_slots.len() {
            return false;
        }
        for (fvar, &slot_opt) in spec.factor_levels.keys().zip(&self.factor_slots) {
            match slot_opt {
                Some(slot) => {
                    if self.var_names[slot] != *fvar {
                        return false;
                    }
                }
                None => {
                    if self.var_names.iter().any(|n| n == fvar) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

thread_local! {
    static DESIGN_PLAN_CACHE: RefCell<Vec<Rc<CachedDesignPlan>>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn populate_design_row_vals(
    plan: &CachedDesignPlan,
    dataset: &StataDataset,
    row: usize,
    vals: &mut [f64],
) -> Result<bool, SessionError> {
    for (source, out) in plan.var_sources.iter().zip(vals.iter_mut()) {
        match source.get(dataset, row)? {
            Some(v) => *out = v,
            None => return Ok(false),
        }
    }
    Ok(true)
}

#[inline]
fn check_unseen_factor_levels(
    factor_levels: &BTreeMap<String, Vec<i64>>,
    factor_slots: &[Option<usize>],
    vals: &[f64],
    unseen_policy: UnseenLevelPolicy,
) -> bool {
    if unseen_policy != UnseenLevelPolicy::Missing {
        return true;
    }
    for (fitted_levels, &slot_opt) in factor_levels.values().zip(factor_slots) {
        let Some(slot) = slot_opt else {
            continue;
        };
        let Some(int_val) = as_nonneg_integer(vals[slot]) else {
            return false;
        };
        if fitted_levels.binary_search(&int_val).is_err() {
            return false;
        }
    }
    true
}

#[inline]
fn eval_col_prod_cached(col: &FittedColumnSpec, col_slots: &[usize], vals: &[f64]) -> f64 {
    let mut prod = 1.0f64;
    let mut k = 0usize;
    for comp in &col.components {
        match comp {
            FittedComponent::Constant => {}
            FittedComponent::Continuous { .. } => {
                prod *= vals[col_slots[k]];
                k += 1;
            }
            FittedComponent::FactorLevel { level, .. } => {
                let v = vals[col_slots[k]];
                k += 1;
                if as_nonneg_integer(v) != Some(*level) {
                    prod = 0.0;
                    break;
                }
            }
        }
    }
    prod
}

/// `x' beta`, accumulated in column order.
fn dot_row(x_row: &[f64], beta: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (xi, bi) in x_row.iter().zip(beta.iter()) {
        acc += xi * bi;
    }
    acc
}

/// Zero-copy view of a single expanded design-matrix column aligned to the kept estimation sample.
///
/// Borrows `&[f64]` directly from missing-free `ColumnData::Double` columns when `all_rows`, and
/// represents `_cons` (`Constant`) and omitted columns (`Zero`) with zero heap allocation. The cells
/// of a factor term share one list of rows (`Cell`).
#[derive(Debug, Clone)]
pub enum DesignColumnView<'a> {
    Borrowed(&'a [f64]),
    Owned(Vec<f64>),
    Cell(CellColumn),
    Constant,
    Zero,
}

impl<'a> DesignColumnView<'a> {
    #[inline]
    #[must_use]
    pub(crate) fn from_cow(cow: Cow<'a, [f64]>) -> Self {
        match cow {
            Cow::Borrowed(s) => Self::Borrowed(s),
            Cow::Owned(v) => Self::Owned(v),
        }
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> Option<&[f64]> {
        match self {
            Self::Borrowed(s) => Some(s),
            Self::Owned(v) => Some(v.as_slice()),
            Self::Cell(cell) => Some(cell.whole()),
            Self::Constant | Self::Zero => None,
        }
    }

    /// The column for a reader that takes it part by part, so that a cell is never written out.
    #[inline]
    pub(crate) fn as_column(&self) -> Option<ColumnRef<'_>> {
        match self {
            Self::Cell(cell) => Some(cell.into()),
            _ => self.as_slice().map(ColumnRef::Stored),
        }
    }

    #[inline]
    #[must_use]
    pub fn into_owned_vec(self, n_rows: usize) -> Vec<f64> {
        match self {
            Self::Borrowed(s) => s.to_vec(),
            Self::Owned(v) => v,
            Self::Cell(cell) => cell.into_whole(),
            Self::Constant => vec![1.0; n_rows],
            Self::Zero => vec![0.0; n_rows],
        }
    }
}

/// Column-major zero-copy expanded design matrix paired with its [`FittedDesignSpec`].
#[derive(Debug, Clone)]
pub struct BorrowedDesignMatrix<'a> {
    pub spec: FittedDesignSpec,
    pub n_rows: usize,
    pub full_columns: Vec<DesignColumnView<'a>>,
}

impl BorrowedDesignMatrix<'_> {
    /// Materialize into an owned [`ExpandedDesignMatrix`] (for callers requiring `Vec<Vec<f64>>`).
    #[must_use]
    pub fn into_owned(self) -> ExpandedDesignMatrix {
        let n_rows = self.n_rows;
        let full_columns = self
            .full_columns
            .into_iter()
            .map(|c| c.into_owned_vec(n_rows))
            .collect();
        ExpandedDesignMatrix {
            spec: self.spec,
            n_rows,
            full_columns,
        }
    }
}

/// Column-major expanded design matrix paired with its [`FittedDesignSpec`].
#[derive(Debug, Clone)]
pub struct ExpandedDesignMatrix {
    pub spec: FittedDesignSpec,
    pub n_rows: usize,
    /// Full column-major design matrix (`len() == spec.n_cols()`, each column `len() == n_rows`).
    /// Omitted columns are filled with `0.0`.
    pub full_columns: Vec<Vec<f64>>,
}

impl ExpandedDesignMatrix {
    /// Return `(full_col_indices, column_slices)` for all non-omitted columns.
    #[must_use]
    pub fn active_columns(&self) -> (Vec<usize>, Vec<&[f64]>) {
        let mut indices = Vec::new();
        let mut cols = Vec::new();
        for (i, col_spec) in self.spec.columns.iter().enumerate() {
            if !col_spec.is_omitted {
                indices.push(i);
                cols.push(self.full_columns[i].as_slice());
            }
        }
        (indices, cols)
    }
}

// ===========================================================================
// Parsing Stata factor-variable varlists
// ===========================================================================

/// Parse a Stata RHS varlist (supporting `i.`, `ib#.`, `ibn.`, `ib(first|last|freq).`,
/// `c.`, `o.`, `#.`, `#`, and `##`, plus parenthesized groups like `i.(g h)`).
///
/// Time-series operators (`L.`, `F.`, `D.`, `S.`, numbered `L2.x`, chained `L.D.x`/`LD.x`, and
/// numlists `L(1/2).x`, `L(0/2).x`, `L(1 3).x`) combine freely with continuous and factor
/// operators (`c.L.x`, `L.c.x`, `l2c.x`, `i.L.g`, `L.i.g`, `iL.g`, `Li.g`, `1.L.g`, `L.1.g`,
/// `1L.g`, `L.g#c.x`) using canonical term names (`L.x`, `LD.x`, `L2.x`; see
/// [`crate::dataset::ts_ops`]). Difference/seasonal operators (`D.`, `S.`) on factor variables are
/// rejected with `_rc = 198`, matching Stata 19.5.
pub fn parse_factor_varlist(raw: &str) -> Result<ParsedTermList, SessionError> {
    let tokens = split_varlist_tokens(raw)?;
    let mut terms = Vec::new();
    for tok in tokens {
        let mut expanded = parse_term_token(&tok)?;
        terms.append(&mut expanded);
    }
    Ok(ParsedTermList { terms })
}

/// Position of the last `.` at parenthesis depth 0 in `text`.
fn last_top_level_dot(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut last = None;
    for (i, ch) in text.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => last = Some(i),
            _ => {}
        }
    }
    last
}

/// Split `depvar rhs...` from a varlist, keeping operator-dot whitespace (`c. y`, `L. y`,
/// `c. L. y`) and dotted parenthesized groups (`c.(y)`, `L.(y)`) glued onto the first token while
/// preserving the remaining RHS slice verbatim (and stopping before an unspaced `(` not preceded
/// by `.`, e.g. `ivregress 2sls y(x2 = z1)`).
pub(crate) fn split_first_var_token(raw: &str) -> Result<(String, &str), SessionError> {
    let mut rest = raw.trim();
    if rest.is_empty() {
        return Err(SessionError::syntax("expected dependent variable name"));
    }
    let mut first = String::new();
    loop {
        let mut depth = 0usize;
        let mut end = rest.len();
        let prev_ended_dot = first.ends_with('.');
        let bytes = rest.as_bytes();
        for (idx, ch) in rest.char_indices() {
            match ch {
                '(' => {
                    let preceded_by_dot =
                        (idx > 0 && bytes[idx - 1] == b'.') || (idx == 0 && prev_ended_dot);
                    if depth == 0 && !preceded_by_dot {
                        end = idx;
                        break;
                    }
                    depth += 1;
                }
                ')' => depth = depth.saturating_sub(1),
                c if c.is_whitespace() && depth == 0 => {
                    end = idx;
                    break;
                }
                _ => {}
            }
        }
        let piece = &rest[..end];
        first.push_str(piece);
        rest = rest[end..].trim_start();
        if first.ends_with('.') && !rest.is_empty() {
            continue;
        }
        break;
    }
    if first.is_empty() {
        return Err(SessionError::syntax("expected dependent variable name"));
    }
    Ok((first, rest))
}

/// Normalize a dependent-variable token, stripping valid continuous (`c.`) operators (including
/// combined with time-series operators, e.g. `c.y` -> `y`, `c.L.y` / `L.c.y` / `cL.y` -> `L.y`,
/// `c.(y)` -> `y`, `L.(y)` -> `L.y`), rejecting bare omit (`o.`, `co.`, `o.L.`) with `r(101)`,
/// and rejecting true factor operators (`i.`, `ib*.`, `1.`, `o1.`, `#`, `##`, multi-var/numlist
/// parentheses) with `r(198)`.
pub fn strip_depvar_continuous_ops(
    dataset: &crate::dataset::StataDataset,
    raw: &str,
) -> Result<String, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("expected dependent variable name"));
    }
    if trimmed.contains('#') {
        return Err(SessionError::syntax(format!(
            "dependent variable `{trimmed}` may not contain factor operators"
        )));
    }
    // Unwrap single-variable dotted parenthesized group: `c.(y)` -> `c.y`, `L.(y)` -> `L.y`.
    let unwrapped_owned: String;
    let effective = if let Some(open_idx) = find_group_open_paren(trimmed) {
        let prefix = &trimmed[..open_idx];
        let inner = trimmed[open_idx + 1..trimmed.len() - 1].trim();
        if prefix.ends_with('.')
            && !inner.is_empty()
            && !inner.contains(char::is_whitespace)
            && !inner.contains(['(', ')', '#'])
        {
            unwrapped_owned = format!("{prefix}{inner}");
            unwrapped_owned.as_str()
        } else {
            return Err(SessionError::syntax(format!(
                "dependent variable `{trimmed}` may not contain factor operators"
            )));
        }
    } else if trimmed.contains('(') || trimmed.contains(')') {
        return Err(SessionError::syntax(format!(
            "dependent variable `{trimmed}` may not contain factor operators"
        )));
    } else {
        trimmed
    };
    if !effective.contains('.') {
        return Ok(crate::dataset::ts_ops::canonical_term(
            &resolve_term_abbrevs(dataset, effective),
        ));
    }
    let segments = split_top_level_dots(effective)?;
    if segments.len() < 2 {
        return Ok(crate::dataset::ts_ops::canonical_term(
            &resolve_term_abbrevs(dataset, effective),
        ));
    }
    let op_segs = &segments[..segments.len() - 1];
    let var_raw = segments[segments.len() - 1].trim();
    let parsed = parse_operator_segments(op_segs, trimmed)?;
    if parsed.saw_bare_o {
        return Err(SessionError::runtime(
            101,
            format!("omit operator not allowed on dependent variable `{trimmed}`"),
        ));
    }
    if parsed.saw_factor
        || parsed.base_spec.is_some()
        || !parsed.omit_levels.is_empty()
        || parsed.single_level.is_some()
    {
        return Err(SessionError::syntax(format!(
            "dependent variable `{trimmed}` may not contain factor operators"
        )));
    }
    let var_ident = validate_var_ident(var_raw)?;
    let var_resolved = resolve_term_abbrevs(dataset, &var_ident);
    if parsed.ts_operators.is_empty() {
        Ok(var_resolved)
    } else {
        let ts_var = prepend_ts_to_var(&var_resolved, &parsed.ts_operators, false, trimmed)?;
        Ok(crate::dataset::ts_ops::canonical_term(&ts_var))
    }
}

/// Expand the plain wildcard / range tokens of a factor varlist (`male_imp*`, `x?`, `a-c`,
/// `L.x*`, `i.g1-g3`, `L.(x* z)`) against the dataset, resolving abbreviations on operated terms
/// while keeping factor / time-series operators intact.
pub fn expand_plain_wildcards(
    dataset: &crate::dataset::StataDataset,
    raw: &str,
) -> Result<String, SessionError> {
    let tokens = split_varlist_tokens(raw)?;
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    for raw_tok in tokens {
        let tok = normalize_dotless_ts_numlist(&raw_tok);
        let plain = !tok.contains(['.', '#', '(', ')']);
        if plain && tok.contains(['*', '?', '~', '-']) {
            out.extend(crate::commands::resolve_varlist(dataset, &tok, false)?);
            continue;
        }
        if tok.contains('#') {
            out.push(expand_interaction_wildcards(dataset, &tok)?);
            continue;
        }
        if let Some(open_idx) = find_group_open_paren(&tok) {
            let prefix = &tok[..open_idx];
            let inner = &tok[open_idx + 1..tok.len() - 1];
            let expanded_inner = expand_plain_wildcards(dataset, inner)?;
            out.push(format!("{prefix}({expanded_inner})"));
            continue;
        }
        if let Some(dot) = last_top_level_dot(&tok) {
            let (ops, tail) = (&tok[..dot], &tok[dot + 1..]);
            if !tail.contains(['(', ')']) && tail.contains(['*', '?', '~', '-']) {
                for v in crate::commands::resolve_varlist(dataset, tail, false)? {
                    out.push(format!("{ops}.{v}"));
                }
                continue;
            }
        }
        out.push(resolve_term_abbrevs(dataset, &tok));
    }
    Ok(out.join(" "))
}

/// Expand wildcards, ranges, and parenthesized groups inside `#` / `##` interaction tokens
/// (`i.g#c.D_*`, `i.g##c.D_*`, `c.(D_*)#i.g`, `D_*#c.x`, `i.g#c.L.D_*`).
fn expand_interaction_wildcards(
    dataset: &crate::dataset::StataDataset,
    tok: &str,
) -> Result<String, SessionError> {
    let mut out = String::with_capacity(tok.len());
    let mut depth = 0usize;
    let mut start = 0usize;
    let bytes = tok.as_bytes();
    let mut i = 0usize;
    let mut comp_idx = 0usize;
    let push_piece = |raw_piece: &str, idx: usize, buf: &mut String| -> Result<(), SessionError> {
        let piece_owned = normalize_dotless_ts_numlist(raw_piece);
        let piece = piece_owned.as_str();
        if let Some(open_idx) = find_group_open_paren(piece) {
            let prefix = &piece[..open_idx];
            let inner = &piece[open_idx + 1..piece.len() - 1];
            let expanded_inner = expand_plain_wildcards(dataset, inner)?;
            buf.push_str(&format!("{prefix}({expanded_inner})"));
            return Ok(());
        }
        // Black-box Stata 19.5: wildcards (`*`, `?`, `~`) expand in any `#`/`##` component, while
        // `-` variable ranges expand in non-first components (`i.run#c.D_1-D_2`) and are rejected
        // (`r(198)`) in the first component (`c.D_1-D_2#i.run`).
        let has_expandable = |s: &str| {
            !s.contains(['(', ')']) && (s.contains(['*', '?', '~']) || (idx > 0 && s.contains('-')))
        };
        if let Some(dot) = last_top_level_dot(piece) {
            let (ops, tail) = (&piece[..dot], &piece[dot + 1..]);
            if has_expandable(tail) {
                let vars = crate::commands::resolve_varlist(dataset, tail, false)?;
                if vars.len() == 1 {
                    buf.push_str(&format!("{ops}.{}", vars[0]));
                } else {
                    buf.push_str(&format!("{ops}.({})", vars.join(" ")));
                }
                return Ok(());
            }
        } else if has_expandable(piece) {
            let vars = crate::commands::resolve_varlist(dataset, piece, false)?;
            if vars.len() == 1 {
                buf.push_str(&vars[0]);
            } else {
                buf.push_str(&format!("({})", vars.join(" ")));
            }
            return Ok(());
        }
        buf.push_str(&resolve_term_abbrevs(dataset, piece));
        Ok(())
    };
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
                push_piece(&tok[start..i], comp_idx, &mut out)?;
                comp_idx += 1;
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
    push_piece(&tok[start..], comp_idx, &mut out)?;
    Ok(out)
}

/// Resolve the variable abbreviations of one varlist term (`bet`, `L.bet`, `L(1/2).bet`,
/// `ib(last).grp`, `i.grp#c.ag`) to the unique variables they abbreviate (Stata's default
/// `set varabbrev on`); operators, levels and interaction separators stay as written. A name that
/// is exact, ambiguous or unknown is left unchanged, so the caller reports it exactly as before.
#[must_use]
pub fn resolve_term_abbrevs(dataset: &crate::dataset::StataDataset, term: &str) -> String {
    if term.contains(['*', '?', '~']) {
        return term.to_string();
    }
    let resolve_piece = |piece: &str| -> String {
        if let Some(open_idx) = find_group_open_paren(piece) {
            let prefix = &piece[..open_idx];
            let inner = &piece[open_idx + 1..piece.len() - 1];
            let members = split_varlist_tokens(inner)
                .unwrap_or_else(|_| inner.split_whitespace().map(str::to_string).collect());
            let resolved_members: Vec<String> = members
                .iter()
                .map(|m| resolve_term_abbrevs(dataset, m))
                .collect();
            return format!("{prefix}({})", resolved_members.join(" "));
        }
        let (ops, name) = match last_top_level_dot(piece) {
            Some(dot) => (Some(&piece[..dot]), &piece[dot + 1..]),
            None => (None, piece),
        };
        let identifier = name
            .chars()
            .next()
            .is_some_and(|c| c.is_alphabetic() || c == '_')
            && name
                .chars()
                .all(|c| c.is_alphabetic() || c.is_ascii_digit() || c == '_');
        if !identifier || dataset.variable_index(name).is_some() {
            return piece.to_string();
        }
        match crate::commands::abbreviated_variable_index(dataset, name) {
            Ok(idx) => {
                let full = &dataset.variables()[idx].name;
                ops.map_or_else(|| full.clone(), |ops| format!("{ops}.{full}"))
            }
            Err(_) => piece.to_string(),
        }
    };

    // Split on `#` ONLY at parenthesis depth 0 so `(c.x ab#c.z)` is kept intact before recursing.
    let bytes = term.as_bytes();
    let mut out = String::with_capacity(term.len());
    let mut start = 0usize;
    let mut depth = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'#' if depth == 0 => {
                out.push_str(&resolve_piece(&term[start..i]));
                out.push('#');
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push_str(&resolve_piece(&term[start..]));
    out
}

/// Split varlist into whitespace-separated tokens while keeping parenthesized groups
/// (`ib(first).g`, `i.(a b)`, `(a b)#c.x`) intact, joining whitespace after operator dots
/// (`i. g`, `ib(2). g`) and around range hyphens (`x1- x5`, `x1 - x5`).
pub(crate) fn split_varlist_tokens(raw: &str) -> Result<Vec<String>, SessionError> {
    let mut raw_tokens = Vec::new();
    let mut current = String::new();
    let mut paren_depth = 0usize;

    for ch in raw.chars() {
        match ch {
            '(' => {
                paren_depth += 1;
                current.push(ch);
            }
            ')' => {
                if paren_depth == 0 {
                    return Err(SessionError::syntax("unexpected ')' in varlist"));
                }
                paren_depth -= 1;
                current.push(ch);
            }
            c if c.is_whitespace() && paren_depth == 0 => {
                if !current.is_empty() {
                    raw_tokens.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(ch),
        }
    }
    if paren_depth != 0 {
        return Err(SessionError::syntax("unterminated '(' in varlist"));
    }
    if !current.is_empty() {
        raw_tokens.push(current);
    }
    // Black-box Stata 19.5:
    // 1. Whitespace after a factor/TS operator dot (`i. var`, `ib2. var`, `L. x`) binds to the
    //    following token (`i.var`).
    // 2. Whitespace around `-` in varlist ranges (`x1- x5`, `x1 - x5`, `x1 -x5`) binds into one
    //    range token (`x1-x5`).
    let mut tokens: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut idx = 0usize;
    while idx < raw_tokens.len() {
        let mut tok = raw_tokens[idx].clone();
        idx += 1;
        while tok.ends_with('.') && idx < raw_tokens.len() {
            tok.push_str(&raw_tokens[idx]);
            idx += 1;
        }
        if tok == "-" && !tokens.is_empty() && idx < raw_tokens.len() {
            let prev = tokens.last_mut().expect("non-empty");
            prev.push('-');
            prev.push_str(&raw_tokens[idx]);
            idx += 1;
            continue;
        }
        if tok.starts_with('-') && tok.len() > 1 && !tokens.is_empty() {
            let prev = tokens.last_mut().expect("non-empty");
            if !prev.contains(['.', '#', '(', ')']) {
                prev.push_str(&tok);
                continue;
            }
        }
        while tok.ends_with('-') && !tok.contains(['.', '#', '(', ')']) && idx < raw_tokens.len() {
            tok.push_str(&raw_tokens[idx]);
            idx += 1;
        }
        tokens.push(tok);
    }
    Ok(tokens)
}

/// Parse a single whitespace-delimited varlist token that may contain `##`, `#`, and/or
/// parenthesized groups.
///
/// Black-box Stata 19.5 rules:
/// - `#` and `##` share equal precedence and associate left-to-right (`A##B#C` = `(A##B)#C`,
///   `A#B##C` = `(A#B)##C`).
/// - Inside a `##` expansion, main effects drop explicit omission marks (`o.`/`co.`/`o#.`),
///   which apply only to interaction terms where every component is omitted.
/// - Self-interactions deduplicate identical expanded terms within a `##` token (`c.x##c.x` ->
///   `x c.x#c.x`, `i.g##i.g` -> `i.g`, `c.x##c.x##c.x` -> `x c.x#c.x c.x#c.x#c.x`), while
///   separate explicit tokens (`x x`, `x c.x##c.x`) still preserve duplicate continuous terms.
/// - Pure-`#` tokens preserve their raw Cartesian product length so callers such as `iv.rs`
///   (`op#op`) observe exact operand-arity stride; duplicate interactions are deduplicated in
///   [`expand_design_matrix`].
fn parse_term_token(token: &str) -> Result<Vec<InteractionTerm>, SessionError> {
    SWALLOWED_BASES.take();
    parse_term_token_in(token, false)
}

fn parse_term_token_in(
    token: &str,
    in_interaction: bool,
) -> Result<Vec<InteractionTerm>, SessionError> {
    // A token in parentheses is parsed within the one around it, which keeps what it found.
    let around = SWALLOWED_BASES.take();
    let terms = parse_term_token_in_with_main_flags(token, in_interaction);
    let swallowed = SWALLOWED_BASES.replace(around);
    let terms = terms?;
    swallowed.iter().cloned().for_each(swallow_base);
    let term = |(atoms, from_double)| InteractionTerm {
        atoms,
        from_double,
        swallowed: swallowed.clone(),
    };
    Ok(terms.into_iter().map(term).collect())
}

/// Like [`parse_term_token_in`], also returning whether each term is a standalone main effect
/// emitted by a `##` expansion (`true`) rather than an interaction term (`false`).
fn parse_term_token_in_with_main_flags(
    token: &str,
    in_interaction: bool,
) -> Result<Vec<(Vec<FactorAtom>, bool)>, SessionError> {
    let (operands, is_double_ops) = split_top_level_hash_chain(token)?;
    if is_double_ops.is_empty() {
        let bundles = parse_atom_or_group(&operands[0], in_interaction)?;
        return Ok(bundles.into_iter().map(|b| (b, false)).collect());
    }

    let has_list = token.to_ascii_lowercase().contains("i(");
    let cross = |l: &[FactorAtom], r: &[FactorAtom]| {
        let atoms = merge_interaction_atoms(l, r)?;
        let levels = single_levels(&atoms);
        for (at, atom) in l.iter().chain(r).enumerate() {
            if let FactorAtom::Factor { var, base, .. } = atom
                && levels.iter().any(|(own, _)| own == var)
            {
                let is_omitted = |a: &FactorAtom| matches!(a, FactorAtom::SingleLevel { var: own, omitted: true, .. } if own == var);
                swallow_base(SwallowedBase {
                    has_cells: at < l.len() && r.len() == 1,
                    crossing: Some(l.iter().chain(r).any(is_omitted)),
                    ..swallowed_by_prefix(var, *base, at >= l.len())
                });
            }
        }
        let same_variable =
            |(i, (var, _)): (usize, &(String, i64))| levels[..i].iter().any(|(v, _)| v == var);
        if has_list && levels.iter().enumerate().any(same_variable) {
            return Err(SessionError::syntax(format!(
                "a level list may not interact with its own variable in `{token}`"
            )));
        }
        Ok(atoms)
    };
    let has_double = is_double_ops.iter().any(|&d| d);
    if !has_double {
        // Pure `#` chain: take Cartesian product, collapsing same-variable factor atoms within
        // each interaction term (and rejecting `o#.g#o#.g`), without cross-term deduplication.
        let mut acc: Vec<Vec<FactorAtom>> = parse_atom_or_group(&operands[0], true)?;
        for operand in &operands[1..] {
            let rhs = parse_atom_or_group(operand, true)?;
            check_crossing(cell_count(&acc), cell_count(&rhs))?;
            let mut next = Vec::with_capacity(acc.len() * rhs.len());
            for l in &acc {
                for r in &rhs {
                    next.push(cross(l, r)?);
                }
            }
            acc = next;
        }
        return Ok(acc.into_iter().map(|b| (b, false)).collect());
    }

    // Left-associative mixed `#` / `##` expansion with within-token deduplication.
    // Track `(raw_atoms, emitted_atoms)` for the running left-hand side so that crossing
    // preserves explicit omission marks while standalone main effects emitted by `##` drop them.
    let mut acc: Vec<Vec<FactorAtom>> = parse_atom_or_group(&operands[0], true)?;
    let mut is_main_only: Vec<bool> = vec![true; acc.len()];
    // Listed levels (`i(1 2).g##c.x`, `(1.g 2.g)##c.x`) are terms of their own.
    let identity = |atoms: &[FactorAtom]| (term_atoms_signature(atoms), single_levels(atoms));

    for (operand, &is_double) in operands[1..].iter().zip(&is_double_ops) {
        let rhs = parse_atom_or_group(operand, true)?;
        check_crossing(cell_count(&acc), cell_count(&rhs))?;
        if is_double {
            let mut next: Vec<Vec<FactorAtom>> = Vec::new();
            let mut next_main: Vec<bool> = Vec::new();
            let mut seen = HashSet::new();

            let mut push_dedup = |atoms: Vec<FactorAtom>, main_flag: bool| {
                let sig = identity(&atoms);
                if seen.insert(sig.clone()) {
                    next.push(atoms);
                    next_main.push(main_flag);
                } else if let Some(pos) = next.iter().position(|other| identity(other) == sig) {
                    // Merge non-default factor base when a duplicate factor term is collapsed
                    // (e.g. `i.g1##ib2.g1` -> `ib2.g1`).
                    merge_factor_bases_into(&mut next[pos], &atoms);
                }
            };

            for (l, &was_main) in acc.iter().zip(&is_main_only) {
                let emitted = if was_main {
                    strip_explicit_omits(l)
                } else {
                    l.clone()
                };
                push_dedup(emitted, was_main);
            }
            for r in &rhs {
                push_dedup(strip_explicit_omits(r), true);
            }
            for l in &acc {
                for r in &rhs {
                    let crossed = cross(l, r)?;
                    push_dedup(crossed, false);
                }
            }
            acc = next;
            is_main_only = next_main;
        } else {
            let mut next: Vec<Vec<FactorAtom>> = Vec::new();
            let mut seen = HashSet::new();
            for l in &acc {
                for r in &rhs {
                    let crossed = cross(l, r)?;
                    let sig = identity(&crossed);
                    if seen.insert(sig) {
                        next.push(crossed);
                    }
                }
            }
            is_main_only = vec![false; next.len()];
            acc = next;
        }
    }

    Ok(acc.into_iter().zip(is_main_only).collect())
}

/// Split a token into operands and top-level `#` (`false`) / `##` (`true`) operators at
/// parenthesis depth 0, rejecting `###` and empty operands.
fn split_top_level_hash_chain(token: &str) -> Result<(Vec<String>, Vec<bool>), SessionError> {
    let bytes = token.as_bytes();
    let mut operands = Vec::new();
    let mut ops = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'#' if depth == 0 => {
                let is_double = i + 1 < bytes.len() && bytes[i + 1] == b'#';
                if is_double && i + 2 < bytes.len() && bytes[i + 2] == b'#' {
                    return Err(SessionError::syntax(format!(
                        "invalid interaction operator in `{token}`"
                    )));
                }
                let piece = &token[start..i];
                if piece.is_empty() {
                    return Err(SessionError::syntax(format!(
                        "empty operand around `{}` in `{token}`",
                        if is_double { "##" } else { "#" }
                    )));
                }
                operands.push(piece.to_string());
                ops.push(is_double);
                i += if is_double { 2 } else { 1 };
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }

    let tail = &token[start..];
    if tail.is_empty() {
        return Err(SessionError::syntax(format!(
            "trailing `{}` with empty operand in `{token}`",
            if ops.last().copied().unwrap_or(false) {
                "##"
            } else {
                "#"
            }
        )));
    }
    operands.push(tail.to_string());
    Ok((operands, ops))
}

/// The variables and levels of the single-level atoms, without the omitted levels of a full factor.
fn single_levels(atoms: &[FactorAtom]) -> Vec<(String, i64)> {
    let is_factor = |name: &str| {
        (atoms.iter()).any(|atom| matches!(atom, FactorAtom::Factor { var, .. } if var == name))
    };
    let level = |atom: &FactorAtom| match atom {
        FactorAtom::SingleLevel { var, level, .. } if !is_factor(var) => {
            Some((var.clone(), *level))
        }
        _ => None,
    };
    let mut levels: Vec<_> = atoms.iter().filter_map(level).collect();
    levels.sort();
    levels
}

/// The cells of a list of terms, where a partly omitted factor counts its omitted levels.
fn cell_count(terms: &[Vec<FactorAtom>]) -> usize {
    let omitted = |atoms: &[FactorAtom], name: &str| {
        let is_level =
            |a: &&FactorAtom| matches!(a, FactorAtom::SingleLevel { var, .. } if var == name);
        atoms.iter().filter(is_level).count().max(1)
    };
    let cells = |atoms: &Vec<FactorAtom>| -> usize {
        let count = |atom: &FactorAtom| match atom {
            FactorAtom::Factor { var, .. } => omitted(atoms, var),
            _ => 1,
        };
        atoms.iter().map(count).product()
    };
    terms.iter().map(cells).sum()
}

/// Refuse a crossing with more cells than any matrix has columns.
fn check_crossing(left: usize, right: usize) -> Result<(), SessionError> {
    match left.saturating_mul(right) {
        11_001.. => Err(SessionError::runtime(907, "too many interaction terms")),
        _ => Ok(()),
    }
}

/// Remove explicit omission marks from a standalone `##` main-effect operand (`co.x` -> `c.x`,
/// `o2.g` -> `i.g`, `2o.g` -> `2.g`).
fn strip_explicit_omits(atoms: &[FactorAtom]) -> Vec<FactorAtom> {
    let factor_vars: HashSet<&str> = atoms
        .iter()
        .filter_map(|a| match a {
            FactorAtom::Factor { var, .. } => Some(var.as_str()),
            _ => None,
        })
        .collect();
    let mut out = Vec::with_capacity(atoms.len());
    for atom in atoms {
        match atom {
            FactorAtom::Continuous {
                var, explicit_c, ..
            } => out.push(FactorAtom::Continuous {
                var: var.clone(),
                explicit_c: *explicit_c,
                omitted: false,
            }),
            FactorAtom::Factor { var, base, .. } => out.push(FactorAtom::Factor {
                var: var.clone(),
                base: *base,
                omitted: false,
            }),
            // Drop `o#.` companion single-level omits attached to a `Factor` of the same var.
            FactorAtom::SingleLevel {
                var,
                base: false,
                omitted: true,
                ..
            } if factor_vars.contains(var.as_str()) => {}
            FactorAtom::SingleLevel {
                var,
                level,
                base,
                base_none,
                ..
            } => out.push(FactorAtom::SingleLevel {
                var: var.clone(),
                level: *level,
                base: *base,
                base_none: *base_none,
                omitted: *base,
            }),
        }
    }
    out
}

/// Merge two interaction operand atom lists, collapsing duplicate factor variables per Stata's
/// idempotence rules (`i.g#i.g` -> `i.g`, `ib2.g#i.g` -> `ib2.g`, `i.g#2.g` -> `2.g`,
/// `2.g#2.g` -> `2.g`, `o2.g#o2.g` -> `rc = 198`). Continuous atoms accumulate (`c.x#c.x`).
fn merge_interaction_atoms(
    left: &[FactorAtom],
    right: &[FactorAtom],
) -> Result<Vec<FactorAtom>, SessionError> {
    let mut out = left.to_vec();

    // Pre-collect factor vars with `o#.` level omits on the left side.
    let left_factor_vars: HashSet<String> = left
        .iter()
        .filter_map(|a| match a {
            FactorAtom::Factor { var, .. } => Some(var.clone()),
            _ => None,
        })
        .collect();
    let left_level_omit_vars: HashSet<String> = left
        .iter()
        .filter_map(|a| match a {
            FactorAtom::SingleLevel {
                var,
                base: false,
                omitted: true,
                ..
            } if left_factor_vars.contains(var) => Some(var.clone()),
            _ => None,
        })
        .collect();
    let right_factor_vars: HashSet<String> = right
        .iter()
        .filter_map(|a| match a {
            FactorAtom::Factor { var, .. } => Some(var.clone()),
            _ => None,
        })
        .collect();
    let right_level_omit_vars: HashSet<String> = right
        .iter()
        .filter_map(|a| match a {
            FactorAtom::SingleLevel {
                var,
                base: false,
                omitted: true,
                ..
            } if right_factor_vars.contains(var) => Some(var.clone()),
            _ => None,
        })
        .collect();

    for v in &right_level_omit_vars {
        if left_level_omit_vars.contains(v) {
            return Err(SessionError::syntax(format!(
                "invalid self-interaction with level-omitted factor `{v}`"
            )));
        }
    }

    for atom in right {
        match atom {
            FactorAtom::Continuous { .. } => {
                out.push(atom.clone());
            }
            FactorAtom::Factor { var, base, omitted } => {
                // If `out` already has a `Factor` for `var`, merge its base and collapse.
                if let Some(existing) = out
                    .iter_mut()
                    .find(|a| matches!(a, FactorAtom::Factor { var: v, .. } if v == var))
                {
                    if let FactorAtom::Factor {
                        base: eb,
                        omitted: eo,
                        ..
                    } = existing
                    {
                        if *eb == BaseSpec::Default && *base != BaseSpec::Default {
                            *eb = *base;
                        }
                        *eo = *eo && *omitted;
                    }
                } else if out
                    .iter()
                    .any(|a| matches!(a, FactorAtom::SingleLevel { var: v, .. } if v == var))
                {
                    // `2.g#i.g` narrows to `2.g` (keep existing `SingleLevel`).
                } else {
                    out.push(atom.clone());
                }
            }
            FactorAtom::SingleLevel {
                var,
                level,
                base,
                omitted,
                ..
            } => {
                // Level-omit companion attached to a `Factor` on the right side.
                if !*base && *omitted && right_factor_vars.contains(var) {
                    if !out.iter().any(|a| {
                        matches!(
                            a,
                            FactorAtom::SingleLevel {
                                var: v,
                                level: l,
                                base: false,
                                omitted: true,
                                ..
                            } if v == var && l == level
                        )
                    }) {
                        out.push(atom.clone());
                    }
                    continue;
                }
                // Explicit single-level interacting with `Factor` of the same var (`i.g#2.g` -> `2.g`).
                if let Some(pos) = out
                    .iter()
                    .position(|a| matches!(a, FactorAtom::Factor { var: v, .. } if v == var))
                {
                    // Remove any `o#.` companions of that factor and replace with the single level.
                    let var_clone = var.clone();
                    out.retain(|a| {
                        !matches!(
                            a,
                            FactorAtom::SingleLevel {
                                var: v,
                                base: false,
                                omitted: true,
                                ..
                            } if v == &var_clone
                        )
                    });
                    if let Some(fpos) = out
                        .iter()
                        .position(|a| matches!(a, FactorAtom::Factor { var: v, .. } if v == var))
                    {
                        out[fpos] = atom.clone();
                    } else {
                        let _ = pos;
                        out.push(atom.clone());
                    }
                } else if out.iter().any(|a| {
                    matches!(
                        a,
                        FactorAtom::SingleLevel {
                            var: v,
                            level: l,
                            ..
                        } if v == var && l == level
                    )
                }) {
                    // `2.g#2.g` -> `2.g` (idempotent).
                } else {
                    out.push(atom.clone());
                }
            }
        }
    }

    Ok(out)
}

/// Propagate a non-default factor `BaseSpec` from `src` into `dst` when `##` collapses duplicate
/// factor terms (e.g. `i.g1##ib2.g1` -> `ib2.g1`).
fn merge_factor_bases_into(dst: &mut [FactorAtom], src: &[FactorAtom]) {
    for sa in src {
        if let FactorAtom::Factor { var, base, .. } = sa
            && *base != BaseSpec::Default
            && let Some(FactorAtom::Factor { base: db, .. }) = dst
                .iter_mut()
                .find(|da| matches!(da, FactorAtom::Factor { var: dv, .. } if dv == var))
            && *db == BaseSpec::Default
        {
            *db = *base;
        }
    }
}

/// Canonical variable-signature of a term's atom list (ignoring order, base, and omit marks).
fn term_atoms_signature(atoms: &[FactorAtom]) -> TermVarSignature {
    let mut factor_vars = BTreeSet::new();
    let mut cont_vars: BTreeMap<String, usize> = BTreeMap::new();
    for atom in atoms {
        match atom {
            FactorAtom::Continuous { var, .. } => {
                *cont_vars.entry(var.clone()).or_insert(0) += 1;
            }
            FactorAtom::Factor { var, .. } | FactorAtom::SingleLevel { var, .. } => {
                factor_vars.insert(var.clone());
            }
        }
    }
    TermVarSignature {
        factor_vars,
        cont_vars,
    }
}

/// Parse an atom or parenthesized variable list such as `i.(g h)`, `c.(x z)`, `(x z)`, or
/// `o(1 2).(g h)`. Each returned entry is a bundle of [`FactorAtom`]s representing one operand
/// (a single atom for ordinary specs, or `[Factor, SingleLevel(omitted)...]` for `o#.`/`o(# #).`).
fn parse_atom_or_group(
    raw: &str,
    in_interaction: bool,
) -> Result<Vec<Vec<FactorAtom>>, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("empty factor-variable atom"));
    }

    // Handle parenthesized variable group like `i.(g h)`, `ib2.(g h)`, `o(1 2).(g h)`, `(g h)`,
    // or interaction groups with nested `#`/`##`/`(...)` such as `i.g#(c.x h#c.z)` and
    // `i.g#(i.h#(c.x c.z))`.
    if let Some(open_idx) = find_group_open_paren(trimmed) {
        if !trimmed.ends_with(')') {
            return Err(SessionError::syntax(format!(
                "invalid parenthesized factor group `{trimmed}`"
            )));
        }
        let prefix = &trimmed[..open_idx];
        let inner = &trimmed[open_idx + 1..trimmed.len() - 1];
        let members = split_varlist_tokens(inner)?;
        if members.is_empty() {
            return Err(SessionError::syntax(format!(
                "empty parenthesized factor group `{trimmed}`"
            )));
        }
        let inner_has_complex = inner.contains('#') || inner.contains('(') || inner.contains('.');
        let mut out = Vec::with_capacity(members.len());
        for member in &members {
            if prefix.is_empty() && (member.contains('#') || member.contains('(')) {
                for term in parse_term_token_in(member, in_interaction)? {
                    out.push(term.atoms);
                }
            } else if !prefix.is_empty() && inner_has_complex {
                let levels = expand_level_list(&format!("{prefix}_"), in_interaction)?;
                if levels.is_some() && member.contains('#') {
                    return Err(SessionError::syntax(format!(
                        "a level list may not precede an interaction in `{trimmed}`"
                    )));
                }
                for prefix in levels.unwrap_or_else(|| vec![format!("{prefix}_")]) {
                    out.extend(distribute_prefix_over_member(
                        prefix.trim_end_matches('_'),
                        member,
                        in_interaction,
                        trimmed,
                    )?);
                }
            } else {
                let combined = format!("{prefix}{member}");
                out.extend(parse_atom_variants(&combined, in_interaction)?);
            }
        }
        // Black-box Stata 19.5: outside `#`, a bare `o.` in front of a group or of a member of a
        // group with a prefix has no effect: `o.(x z)` and `c.(x o.z)` are `x z`, `o.(x)` is `x`.
        if !prefix.is_empty() && !in_interaction {
            for atom in out.iter_mut().filter(|bundle| bundle.len() == 1).flatten() {
                if let FactorAtom::Continuous { omitted, .. } = atom {
                    *omitted = false;
                }
            }
        }
        return Ok(out);
    }

    parse_atom_variants(trimmed, in_interaction)
}

/// The operands one atom stands for, after its time-series and level lists.
fn parse_atom_variants(
    raw: &str,
    in_interaction: bool,
) -> Result<Vec<Vec<FactorAtom>>, SessionError> {
    let mut out = Vec::new();
    for expanded in expand_ts_numlists(raw)? {
        match expand_level_list(&expanded, in_interaction)? {
            Some(levels) => {
                for level in levels {
                    out.push(parse_single_atom_bundle(&level, in_interaction)?);
                }
            }
            None => out.push(parse_single_atom_bundle(&expanded, in_interaction)?),
        }
    }
    Ok(out)
}

/// The operator segment that is a level list, `i(numlist)` with an optional base or omit suffix,
/// also right behind time-series operators (`Li(1 2).g`), and where its `i(` starts.
fn level_list_segment(segments: &[String]) -> Option<(usize, usize)> {
    segments.iter().enumerate().find_map(|(at, segment)| {
        let segment = segment.trim().to_ascii_lowercase();
        let open = segment.find("i(")?;
        let shifts = |c: char| matches!(c, 'l' | 'f' | 'd' | 's' | '0'..='9');
        let starts = open == 0 || !segment.starts_with(|c: char| c.is_ascii_digit());
        (starts && segment[..open].chars().all(shifts)).then_some((at, open))
    })
}

/// Expand a level list into the single levels it stands for, in ascending order. Black-box Stata
/// 19.5: `i(2/4).g` is `2.g 3.g 4.g`, `i(2/4)b3.g` is `2.g 3b.g 4.g` (a base or omitted level that
/// is not listed joins the list), `i(2 3)bn.g` is `2bn.g 3.g` and `i(2 3)o3.g` is `2.g 3o.g`. In
/// an interaction, `b(first)` and `b(last)` are levels of the sample, not of the list, which is not
/// supported.
fn expand_level_list(raw: &str, in_interaction: bool) -> Result<Option<Vec<String>>, SessionError> {
    if !raw.contains('(') {
        return Ok(None);
    }
    let mut segments = split_top_level_dots(raw)?;
    let last = segments.len() - 1;
    let Some((at, open)) = level_list_segment(&segments[..last]) else {
        return Ok(None);
    };
    let segment = segments[at].trim().to_ascii_lowercase();
    let (outer, segment) = segment.split_at(open);
    let mut depth = 0i32;
    let close = segment.bytes().position(|b| {
        depth += i32::from(b == b'(') - i32::from(b == b')');
        b == b')' && depth == 0
    });
    let close = close.unwrap_or(segment.len() - 1);
    let (list, suffix) = (&segment[2..close], &segment[close + 1..]);
    let bad = || SessionError::syntax(format!("invalid level list in `{raw}`"));
    if list.contains('.') {
        return Err(bad());
    }
    if let Some(odd) = list.chars().find(|c| !" \t0123456789/()-,".contains(*c)) {
        return Err(SessionError::runtime(111, format!("{odd} not found")));
    }
    let values = crate::runtime::control_flow::expand_numlist_capped(list, 10_000);
    let mut levels = BTreeSet::new();
    for value in values.map_err(|_| bad())? {
        levels.insert(as_nonneg_integer(value).ok_or_else(bad)?);
    }
    if levels.is_empty() {
        return Err(bad());
    }
    // What follows the base or omit suffix are time-series operators.
    let mut depth = 0i32;
    let shifts = suffix.bytes().position(|b| {
        depth += i32::from(b == b'(') - i32::from(b == b')');
        depth == 0 && matches!(b, b'l' | b'f' | b'd' | b's')
    });
    let (marks, shifts) = suffix.split_at(shifts.unwrap_or(suffix.len()));
    let parsed = parse_operator_segments(&[format!("i{marks}")], raw)?;
    levels.extend(&parsed.omit_levels);
    let base = match parsed.base_spec {
        None | Some(BaseSpec::None) => None,
        Some(BaseSpec::Level(level)) => Some(level),
        Some(BaseSpec::First) if !in_interaction => levels.first().copied(),
        Some(BaseSpec::Last) if !in_interaction => levels.last().copied(),
        Some(_) => return Err(bad()),
    };
    levels.extend(base);
    let first = *levels.first().ok_or_else(bad)?;
    let without_base = parsed.base_spec == Some(BaseSpec::None);
    let mut out = Vec::with_capacity(levels.len());
    for level in levels {
        let omitted = parsed.omit_levels.contains(&level);
        let mark = match (base == Some(level), without_base && level == first, omitted) {
            (true, ..) => "b",
            (_, true, true) => "bno",
            (_, true, false) => "bn",
            (_, _, true) => "o",
            _ => "",
        };
        segments[at] = format!("{level}{mark}{shifts}{outer}");
        out.push(segments.join("."));
    }
    Ok(Some(out))
}

/// Expand time-series operator numlists (`L(1/2).x` -> `L1.x L2.x`, `L(1/2)x` -> `L1.x L2.x`,
/// `L(0/2).x` -> `x L1.x L2.x`, `cL(1/2).x` -> `cL1.x cL2.x`, `i.L(1/2).g` -> `i.L1.g i.L2.g`);
/// other atoms are returned unchanged.
fn expand_ts_numlists(raw: &str) -> Result<Vec<String>, SessionError> {
    // Black-box Stata 19.5: `L(1/4)var` (without a dot after `)`) is equivalent to `L(1/4).var`.
    let normalized = normalize_dotless_ts_numlist(raw);
    let segments = split_top_level_dots(&normalized)?;
    if segments.len() < 2 {
        return Ok(vec![raw.to_string()]);
    }
    let operators = segments[..segments.len() - 1].join(".");
    if crate::runtime::ado_loader::n_ts_number_lists(&operators) > 1 {
        return Err(SessionError::syntax(format!(
            "{raw}: more than one number list in the time-series operators"
        )));
    }
    let mut variants: Vec<Vec<String>> = vec![Vec::new()];
    for (idx, seg) in segments.iter().enumerate() {
        let is_op = idx + 1 < segments.len();
        let options: Vec<String> = if is_op {
            expand_ts_numlists_in_segment(seg)
        } else {
            vec![seg.clone()]
        };
        let mut next = Vec::with_capacity(variants.len() * options.len());
        for prefix in &variants {
            for opt in &options {
                let mut combined = prefix.clone();
                if !opt.is_empty() {
                    combined.push(opt.clone());
                }
                next.push(combined);
            }
        }
        variants = next;
    }
    Ok(variants.into_iter().map(|parts| parts.join(".")).collect())
}

/// Expand any embedded `[LlFfDdSs](<numlist>)` occurrences inside a single operator segment
/// (e.g. `L(1/2)`, `cL(1/2)`, `iL(0/1)`, `L(1/2)D`, `L(1/2)c`), leaving factor parenthesized args
/// like `ib(first)` / `o(1 2)` untouched.
fn expand_ts_numlists_in_segment(seg: &str) -> Vec<String> {
    let bytes = seg.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'L' | b'l' | b'F' | b'f' | b'D' | b'd' | b'S' | b's'
                if depth == 0 && bytes.get(i + 1) == Some(&b'(') =>
            {
                if let Some((len, operators)) = parse_ts_numlist_segment(&seg[i..]) {
                    let prefix = &seg[..i];
                    let tails = expand_ts_numlists_in_segment(&seg[i + len..]);
                    let with_tails = |operator: &String| {
                        let start = format!("{prefix}{operator}");
                        let join = |tail: &String| format!("{start}{tail}");
                        tails.iter().map(join).collect::<Vec<_>>()
                    };
                    return operators.iter().flat_map(with_tails).collect();
                }
            }
            _ => {}
        }
        i += 1;
    }
    vec![seg.to_string()]
}

/// Check whether `sub` (the text between the last top-level `.` and a TS numlist like `L(1/2)`)
/// is a valid compact Stata operator prefix (`""`, `"c"`, `"i"`, `"co"`, `"L"`, `"LD"`, `"ib1"`,
/// `"L(1/2)"`, etc.) rather than part of an ordinary variable name.
fn is_valid_compact_op_prefix(sub: &str, full_token: &str) -> bool {
    if sub.is_empty() {
        return true;
    }
    let expanded = expand_ts_numlists_in_segment(sub);
    expanded.iter().all(|v| {
        v.is_empty() || parse_operator_segments(std::slice::from_ref(v), full_token).is_ok()
    })
}

/// Insert an implicit `.` after a parenthesized time-series numlist operator when immediately
/// followed by a variable name (`L(1/4)x` -> `L(1/4).x`, `cL(1/2)_Ip_*` -> `cL(1/2)._Ip_*`,
/// `iL(1/2)g_*` -> `iL(1/2).g_*`, `LD(1/2)_Ip_*` -> `LD(1/2)._Ip_*`, `i.L(1/2)g` -> `i.L(1/2).g`).
fn normalize_dotless_ts_numlist(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut depth = 0usize;
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'.' if depth == 0 => seg_start = i + 1,
            b'L' | b'l' | b'F' | b'f' | b'D' | b'd' | b'S' | b's'
                if depth == 0 && bytes.get(i + 1) == Some(&b'(') =>
            {
                if let Some((len, _)) = parse_ts_numlist_segment(&raw[i..]) {
                    let close = i + len - 1;
                    if is_valid_compact_op_prefix(&raw[seg_start..i], raw) {
                        let after = close + 1;
                        let next_is_ts_numlist = bytes.get(after).is_some_and(|b| {
                            matches!(b, b'L' | b'l' | b'F' | b'f' | b'D' | b'd' | b'S' | b's')
                        }) && bytes.get(after + 1) == Some(&b'(');
                        if after < bytes.len()
                            && bytes[after] != b'.'
                            && !next_is_ts_numlist
                            && !raw[after..].contains('.')
                        {
                            return format!("{}.{}", &raw[..=close], &raw[after..]);
                        }
                        i = after;
                        continue;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    raw.to_string()
}

/// The operator with a number list at the start of `text`, `L(1/2)` or `F(-1(1)1)`: its length and
/// the operators it stands for, in order.
fn parse_ts_numlist_segment(text: &str) -> Option<(usize, Vec<String>)> {
    let mut depth = 0usize;
    let close = text.bytes().position(|b| {
        depth += usize::from(b == b'(');
        let closes = b == b')' && depth == 1;
        depth -= usize::from(b == b')' && depth > 0);
        closes
    })?;
    let operators = crate::runtime::ado_loader::expand_ts_ops(&text[..=close])?;
    Some((close + 1, operators))
}

/// Detect whether `raw` ends with a parenthesized variable list (`(...)` or `<op>.(...)`),
/// distinguishing it from operator arguments like `ib(first).g` or `o(1 2).g` where `(` precedes
/// `.var`, and ensuring the opening `(` actually matches the final `)` (so `(a b)#(c d)` returns
/// `None`).
fn find_group_open_paren(raw: &str) -> Option<usize> {
    if !raw.ends_with(')') {
        return None;
    }
    let bytes = raw.as_bytes();
    let closes_at_end = |open: usize| -> bool {
        let mut depth = 0usize;
        for (idx, &b) in bytes.iter().enumerate().skip(open) {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return idx + 1 == bytes.len();
                    }
                }
                _ => {}
            }
        }
        false
    };
    if bytes.first() == Some(&b'(') && closes_at_end(0) {
        return Some(0);
    }
    // Check for `<prefix>.(<vars>)` where the `.(` at depth 0 matches the final `)`.
    let mut depth = 0usize;
    for i in 0..bytes.len().saturating_sub(1) {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'.' if depth == 0 && bytes[i + 1] == b'(' && closes_at_end(i + 1) => {
                return Some(i + 1);
            }
            _ => {}
        }
    }
    None
}

/// Parse a non-negative integer numlist inside `o(...)`, e.g. `1 2`, `1/3`, `0 2/4`.
fn parse_omit_level_numlist(inner: &str, full_atom: &str) -> Result<Vec<i64>, SessionError> {
    let mut levels = Vec::new();
    for tok in inner.split_whitespace() {
        if let Some((a, b)) = tok.split_once('/') {
            let a_s = a.trim();
            let b_s = b.trim();
            if a_s.is_empty()
                || b_s.is_empty()
                || !a_s.bytes().all(|c| c.is_ascii_digit())
                || !b_s.bytes().all(|c| c.is_ascii_digit())
            {
                return Err(SessionError::syntax(format!(
                    "invalid factor omit level range `{tok}` in `{full_atom}`"
                )));
            }
            let lo: i64 = a_s.parse().map_err(|_| {
                SessionError::syntax(format!("invalid factor omit level in `{full_atom}`"))
            })?;
            let hi: i64 = b_s.parse().map_err(|_| {
                SessionError::syntax(format!("invalid factor omit level in `{full_atom}`"))
            })?;
            if lo <= hi {
                if hi - lo > 10_000 {
                    return Err(SessionError::syntax(format!(
                        "factor omit level range too large in `{full_atom}`"
                    )));
                }
                levels.extend(lo..=hi);
            } else {
                if lo - hi > 10_000 {
                    return Err(SessionError::syntax(format!(
                        "factor omit level range too large in `{full_atom}`"
                    )));
                }
                levels.extend((hi..=lo).rev());
            }
        } else {
            if !tok.bytes().all(|c| c.is_ascii_digit()) {
                return Err(SessionError::syntax(format!(
                    "invalid factor omit level `{tok}` in `{full_atom}`"
                )));
            }
            let lvl: i64 = tok.parse().map_err(|_| {
                SessionError::syntax(format!("invalid factor omit level in `{full_atom}`"))
            })?;
            levels.push(lvl);
        }
    }
    if levels.is_empty() {
        return Err(SessionError::syntax(format!(
            "empty factor omit level list in `{full_atom}`"
        )));
    }
    levels.sort_unstable();
    levels.dedup();
    Ok(levels)
}

/// Parsed operator prefix (`i.`, `ib1.`, `o1.`, `1.`, `c.`, `o.`, `L2.`, `ib1.L.`, ...)
/// shared between [`parse_single_atom_bundle`] and `<prefix>.(<terms>)` group distribution.
#[derive(Debug, Clone)]
struct ParsedOperatorPrefix {
    ts_operators: Vec<TsOperator>,
    saw_c: bool,
    saw_bare_o: bool,
    saw_factor: bool,
    base_spec: Option<BaseSpec>,
    omit_levels: Vec<i64>,
    single_level: Option<(i64, bool, bool, bool)>,
}

/// Parse dot-separated operator segments into a [`ParsedOperatorPrefix`] and validate that the
/// prefix itself does not combine incompatible operators (e.g. `c.i.`, `o.i.`, `1.i.`).
#[allow(clippy::too_many_lines)]
fn parse_operator_segments(
    ops: &[String],
    trimmed: &str,
) -> Result<ParsedOperatorPrefix, SessionError> {
    let mut ts_operators: Vec<TsOperator> = Vec::new();
    let mut saw_c = false;
    let mut saw_bare_o = false;
    let mut saw_factor = false;
    let mut base_spec: Option<BaseSpec> = None;
    let mut omit_levels: Vec<i64> = Vec::new();
    // `(level, base, base_none, omitted)` for an explicit single-level indicator (`2.g`, `1bL.g`, `i1.g`).
    let mut single_level: Option<(i64, bool, bool, bool)> = None;

    for seg in ops {
        let lower = seg.trim().to_ascii_lowercase();
        let bytes = lower.as_bytes();
        if bytes.is_empty() {
            return Err(SessionError::syntax(format!(
                "empty operator in `{trimmed}`"
            )));
        }
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            // 1. Numeric level indicator (`2`, `2b`, `2bn`, `2o`, optionally followed by TS ops `2bL`).
            if b.is_ascii_digit() {
                if single_level.is_some() {
                    return Err(SessionError::syntax(format!(
                        "multiple factor levels in `{trimmed}`"
                    )));
                }
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let level: i64 = lower[start..i].parse().map_err(|_| {
                    SessionError::syntax(format!("invalid factor level in `{trimmed}`"))
                })?;
                let (base, base_none, omitted) = if lower[i..].starts_with("bn") {
                    i += 2;
                    let omitted = bytes.get(i) == Some(&b'o');
                    i += usize::from(omitted);
                    (false, true, omitted)
                } else if bytes.get(i) == Some(&b'b') {
                    i += 1;
                    (true, false, true)
                } else if bytes.get(i) == Some(&b'o') {
                    i += 1;
                    (false, false, true)
                } else {
                    (false, false, false)
                };
                single_level = Some((level, base, base_none, omitted));
                continue;
            }
            // 2. Time-series operator (`L[#]`, `F[#]`, `D[#]`, `S[#]`).
            if matches!(b, b'l' | b'f' | b'd' | b's') {
                i += 1;
                let digits_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let order: u32 = if i == digits_start {
                    1
                } else {
                    lower[digits_start..i].parse().map_err(|_| {
                        SessionError::syntax(format!(
                            "invalid time-series operator order in `{trimmed}`"
                        ))
                    })?
                };
                if b == b'd' && order > MAX_DIFFERENCE_ORDER {
                    return Err(SessionError::syntax(format!(
                        "time-series difference order exceeds {MAX_DIFFERENCE_ORDER} in `{trimmed}`"
                    )));
                }
                ts_operators.push(match b {
                    b'l' => TsOperator::Lag(order),
                    b'f' => TsOperator::Lead(order),
                    b'd' => TsOperator::Difference(order),
                    _ => TsOperator::SeasonalDifference(order),
                });
                continue;
            }
            // 3. Omit operator: `o(numlist)`, `o#`, or bare `o`.
            if b == b'o' {
                if bytes.get(i + 1) == Some(&b'(') {
                    let Some(rel_close) = lower[i + 2..].find(')') else {
                        return Err(SessionError::syntax(format!(
                            "unterminated `o(...)` in `{trimmed}`"
                        )));
                    };
                    let inner = &lower[i + 2..i + 2 + rel_close];
                    let lvls = parse_omit_level_numlist(inner, trimmed)?;
                    omit_levels.extend(lvls);
                    saw_factor = true;
                    i = i + 2 + rel_close + 1;
                    continue;
                }
                if bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                    let start = i + 1;
                    let mut end = start;
                    while end < bytes.len() && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    let lvl: i64 = lower[start..end].parse().map_err(|_| {
                        SessionError::syntax(format!(
                            "invalid factor omit level `{}` in `{trimmed}`",
                            &lower[start..end]
                        ))
                    })?;
                    omit_levels.push(lvl);
                    saw_factor = true;
                    i = end;
                    continue;
                }
                saw_bare_o = true;
                i += 1;
                continue;
            }
            // 4. Base operator (`ib...` or `b...`): `n`, `(first|last|freq|none|#)`, or `#` / `-#`.
            let b_prefix = if lower[i..].starts_with("ib") {
                Some(2usize)
            } else if b == b'b' {
                Some(1usize)
            } else {
                None
            };
            if let Some(plen) = b_prefix {
                let after = i + plen;
                let (rest, next_i) = if bytes.get(after) == Some(&b'n') {
                    (&lower[after..after + 1], after + 1)
                } else if bytes.get(after) == Some(&b'(') {
                    let Some(rel_close) = lower[after + 1..].find(')') else {
                        return Err(SessionError::syntax(format!(
                            "unterminated base specification in `{trimmed}`"
                        )));
                    };
                    let end = after + 1 + rel_close + 1;
                    (&lower[after..end], end)
                } else if bytes.get(after).is_some_and(u8::is_ascii_digit)
                    || (bytes.get(after) == Some(&b'-')
                        && bytes.get(after + 1).is_some_and(u8::is_ascii_digit))
                {
                    let mut end = after + usize::from(bytes[after] == b'-');
                    while end < bytes.len() && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    (&lower[after..end], end)
                } else {
                    return Err(SessionError::syntax(format!(
                        "invalid factor base specification in `{trimmed}`"
                    )));
                };
                let parsed_base = parse_base_suffix(rest, trimmed)?;
                if let Some(prev) = base_spec
                    && prev != parsed_base
                {
                    return Err(SessionError::syntax(format!(
                        "conflicting factor base specifications in `{trimmed}`"
                    )));
                }
                base_spec = Some(parsed_base);
                saw_factor = true;
                i = next_i;
                continue;
            }
            // 5. Factor `i` (or `i#` single-level shorthand such as `i1.g`, `i1L.g`).
            if b == b'i' {
                i += 1;
                if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    if single_level.is_some() {
                        return Err(SessionError::syntax(format!(
                            "multiple factor levels in `{trimmed}`"
                        )));
                    }
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let level: i64 = lower[start..i].parse().map_err(|_| {
                        SessionError::syntax(format!("invalid factor level in `{trimmed}`"))
                    })?;
                    let (base, base_none, omitted) = if lower[i..].starts_with("bn") {
                        i += 2;
                        let omitted = bytes.get(i) == Some(&b'o');
                        i += usize::from(omitted);
                        (false, true, omitted)
                    } else if bytes.get(i) == Some(&b'b') {
                        i += 1;
                        (true, false, true)
                    } else if bytes.get(i) == Some(&b'o') {
                        i += 1;
                        (false, false, true)
                    } else {
                        (false, false, false)
                    };
                    single_level = Some((level, base, base_none, omitted));
                } else {
                    saw_factor = true;
                }
                continue;
            }
            // 6. Continuous `c`.
            if b == b'c' {
                saw_c = true;
                i += 1;
                continue;
            }
            return Err(SessionError::syntax(format!(
                "unknown factor operator `{}` in `{trimmed}`",
                seg.trim()
            )));
        }
    }

    // Cannot mix continuous (`c.`) or bare `o.` with factor operators (`i.`, `ib*.`, `o#.`, `1.`) —
    // e.g. `o.i.g`, `c.i.g`, `o.ib2.g`, `1bo.g`, `c.1.g` are all r(198) in Stata 19.5.
    if (saw_factor || single_level.is_some()) && (saw_c || saw_bare_o) {
        return Err(SessionError::syntax(format!(
            "invalid combined factor operator `{trimmed}`"
        )));
    }
    if single_level.is_some() && (saw_factor || base_spec.is_some() || !omit_levels.is_empty()) {
        return Err(SessionError::syntax(format!(
            "invalid combined factor level operator `{trimmed}`"
        )));
    }

    omit_levels.sort_unstable();
    omit_levels.dedup();
    Ok(ParsedOperatorPrefix {
        ts_operators,
        saw_c,
        saw_bare_o,
        saw_factor,
        base_spec,
        omit_levels,
        single_level,
    })
}

/// Prepend `ts_ops` onto a canonical variable (or TS-operated variable) name, rejecting `D.`/`S.`
/// when `is_factor` is true (matching Stata 19.5 `r(198)`).
fn prepend_ts_to_var(
    var: &str,
    ts_ops: &[TsOperator],
    is_factor: bool,
    full_atom: &str,
) -> Result<String, SessionError> {
    if is_factor
        && ts_ops.iter().any(|op| {
            matches!(
                op,
                TsOperator::Difference(_) | TsOperator::SeasonalDifference(_)
            )
        })
    {
        return Err(SessionError::syntax(format!(
            "time-series difference or seasonal operator not allowed on factor variable `{full_atom}`"
        )));
    }
    if ts_ops.is_empty() {
        return Ok(var.to_string());
    }
    let prefix_chain = TsChain::from_ops(ts_ops);
    let (mut combined, base_var) = match crate::dataset::ts_ops::parse_ts_varname(var) {
        Some(existing) => (existing.chain, existing.var),
        None => (TsChain::default(), var.to_string()),
    };
    combined.shift += prefix_chain.shift;
    combined.diff = combined.diff.saturating_add(prefix_chain.diff);
    combined.seasonal.extend(prefix_chain.seasonal);
    if combined.diff > crate::dataset::ts_ops::MAX_DIFFERENCE_ORDER {
        combined.diff = 0;
        combined.seasonal.clear();
    }
    Ok(TsVarRef {
        chain: combined,
        var: base_var,
    }
    .canonical_name())
}

/// Distribute an outer operator prefix `<prefix>.` (e.g. `i.`, `ib1.`, `o1.`, `1.`, `c.`, `o.`,
/// `L.`, `L(1/2).`, `ib1.L.`) over a member inside `<prefix>.(<members>)` that contains `#`, `##`,
/// nested `(...)`, or inner operators (e.g. `i.(g#h)`, `i.(g#c.x)`, `i.(g##h)`, `L.(c.x#c.z)`,
/// `L(1/2).(g#h)`, `ib1.(g#h)`, `c.(g#h)`, `i.(c.x)`, `c.(i.g)`).
fn distribute_prefix_over_member(
    prefix: &str,
    member: &str,
    in_interaction: bool,
    full_token: &str,
) -> Result<Vec<Vec<FactorAtom>>, SessionError> {
    let sentinel_variants = expand_ts_numlists(&format!("{prefix}_"))?;
    let mut parsed_prefixes = Vec::with_capacity(sentinel_variants.len());
    for variant in sentinel_variants {
        let pfx_str = variant.strip_suffix('_').unwrap_or(&variant);
        let pfx = if pfx_str.is_empty() {
            ParsedOperatorPrefix {
                ts_operators: Vec::new(),
                saw_c: false,
                saw_bare_o: false,
                saw_factor: false,
                base_spec: None,
                omit_levels: Vec::new(),
                single_level: None,
            }
        } else {
            let trimmed_pfx = pfx_str.trim_end_matches('.');
            let segs = split_top_level_dots(trimmed_pfx)?;
            parse_operator_segments(&segs, full_token)?
        };
        parsed_prefixes.push(pfx);
    }
    let outer_is_cont_or_bare_o = parsed_prefixes.iter().any(|p| p.saw_c || p.saw_bare_o);
    let inner_in_interaction = if !member.contains('#') && outer_is_cont_or_bare_o {
        false
    } else {
        in_interaction
    };
    let around = SWALLOWED_BASES.take();
    let parsed_terms = parse_term_token_in_with_main_flags(member, inner_in_interaction);
    let swallowed = SWALLOWED_BASES.replace(around);
    let parsed_terms = parsed_terms?;
    let has_interaction = parsed_terms.iter().any(|(atoms, _)| atoms.len() > 1);
    let is_crossed = has_interaction || in_interaction;
    for pfx in &parsed_prefixes {
        for found in &swallowed {
            let var = prepend_ts_to_var(&found.var, &pfx.ts_operators, true, full_token)?;
            let is_lagged = !pfx.ts_operators.is_empty();
            swallow_base(SwallowedBase {
                var,
                after_level: found.after_level && !is_lagged,
                has_cells: is_crossed && (found.has_cells || is_lagged && !has_interaction),
                ..found.clone()
            });
        }
    }
    let mut out = Vec::new();
    // Emit in term-major order across TS numlist variants (black-box Stata 19.5:
    // `L(1/2).(g##c.x)` expands `L.g L2.g L.x L2.x L.g#cL.x L2.g#cL2.x`).
    for (atoms, is_double_main) in &parsed_terms {
        let factor_vars_in_term: HashSet<&str> = atoms
            .iter()
            .filter_map(|a| match a {
                FactorAtom::Factor { var, .. } => Some(var.as_str()),
                _ => None,
            })
            .collect();
        let non_companion_count = atoms
            .iter()
            .filter(|a| {
                !matches!(
                    a,
                    FactorAtom::SingleLevel {
                        var,
                        base: false,
                        omitted: true,
                        ..
                    } if factor_vars_in_term.contains(var.as_str())
                )
            })
            .count();
        for pfx in &parsed_prefixes {
            let term_in_interaction = if *is_double_main {
                in_interaction
            } else {
                in_interaction || non_companion_count > 1
            };
            let bundles = apply_prefix_to_bundle(pfx, atoms, term_in_interaction, full_token)?;
            for b in bundles {
                if *is_double_main {
                    out.push(strip_explicit_omits(&b));
                } else {
                    out.push(b);
                }
            }
        }
    }
    Ok(out)
}

/// Apply a parsed outer prefix to one inner term's [`FactorAtom`] bundle per black-box Stata 19.5
/// `<prefix>.(<terms>)` semantics.
fn apply_prefix_to_bundle(
    pfx: &ParsedOperatorPrefix,
    atoms: &[FactorAtom],
    in_interaction_ctx: bool,
    full_token: &str,
) -> Result<Vec<Vec<FactorAtom>>, SessionError> {
    let has_factor_op = pfx.saw_factor
        || pfx.base_spec.is_some()
        || !pfx.omit_levels.is_empty()
        || pfx.single_level.is_some();

    let factor_vars: HashSet<&str> = atoms
        .iter()
        .filter_map(|a| match a {
            FactorAtom::Factor { var, .. } => Some(var.as_str()),
            _ => None,
        })
        .collect();
    let existing_omit_vars: HashSet<&str> = atoms
        .iter()
        .filter_map(|a| match a {
            FactorAtom::SingleLevel {
                var,
                base: false,
                omitted: true,
                ..
            } if factor_vars.contains(var.as_str()) => Some(var.as_str()),
            _ => None,
        })
        .collect();
    let existing_omit_levels: HashSet<(&str, i64)> = atoms
        .iter()
        .filter_map(|a| match a {
            FactorAtom::SingleLevel {
                var,
                level,
                base: false,
                omitted: true,
                ..
            } if factor_vars.contains(var.as_str()) => Some((var.as_str(), *level)),
            _ => None,
        })
        .collect();
    let term_all_cont = atoms
        .iter()
        .all(|a| matches!(a, FactorAtom::Continuous { .. }));

    // Maintain a list of output bundles to support multi-branch cases like `1.(2.g#h)` / `o1.(2.g)`.
    let mut branches: Vec<Vec<FactorAtom>> = vec![Vec::with_capacity(atoms.len())];

    for atom in atoms {
        // `2.(ib3.g)` is `ib3.(2.g)`. In an interaction, other levels may stand beside `ib2.g` only.
        let turned = if let FactorAtom::Factor {
            var,
            base: base @ BaseSpec::Level(_),
            ..
        } = atom
            && let Some((level, base_mark, base_none, omitted)) = pfx.single_level
        {
            if base_mark || base_none {
                return Err(SessionError::syntax(format!(
                    "conflicting factor base specifications in `{full_token}`"
                )));
            }
            let is_plain = |other: &&FactorAtom| match other {
                FactorAtom::Continuous { omitted, .. } => !omitted,
                FactorAtom::Factor { base, omitted, .. } => {
                    !omitted && !matches!(base, BaseSpec::Level(_))
                }
                FactorAtom::SingleLevel {
                    base: own, omitted, ..
                } => !omitted && !own && *base == BaseSpec::Level(level),
            };
            if atoms.iter().filter(is_plain).count() + 1 < atoms.len() {
                let text = "a level before an interaction of several levels or bases";
                return Err(SessionError::not_implemented(text));
            }
            let outer = ParsedOperatorPrefix {
                base_spec: Some(*base),
                single_level: None,
                ..pfx.clone()
            };
            let inner = FactorAtom::SingleLevel {
                var: var.clone(),
                level,
                base: false,
                base_none: false,
                omitted,
            };
            Some((outer, inner))
        } else {
            None
        };
        let (pfx, atom) = (turned.as_ref()).map_or((pfx, atom), |(outer, inner)| (outer, inner));
        match atom {
            FactorAtom::Continuous {
                var,
                explicit_c,
                omitted,
            } => {
                if *explicit_c {
                    // Explicit `c.x` inside `prefix.(...)`: outer factor ops do not override `c.`,
                    // TS ops distribute (`L.(c.x#c.z)` -> `cL.x#cL.z`), and bare `o.`/`co.`
                    // inside an all-continuous `#` marks it omitted (`o.(c.x#c.z)` -> `co.x#co.z`).
                    let new_var = prepend_ts_to_var(var, &pfx.ts_operators, false, full_token)?;
                    let new_omitted =
                        *omitted || (pfx.saw_bare_o && in_interaction_ctx && term_all_cont);
                    let next_atom = FactorAtom::Continuous {
                        var: new_var,
                        explicit_c: true,
                        omitted: new_omitted,
                    };
                    for b in &mut branches {
                        b.push(next_atom.clone());
                    }
                } else if *omitted {
                    // Inner bare `o.g` inside `prefix.(...)`: Stata 19.5 turns `i.(o.g)` /
                    // `i.(o.g#h)` / `ib1.(o.g)` into un-omitted continuous `c.g`.
                    let new_var = prepend_ts_to_var(var, &pfx.ts_operators, false, full_token)?;
                    let next_atom = FactorAtom::Continuous {
                        var: new_var,
                        explicit_c: has_factor_op || pfx.saw_c,
                        omitted: if has_factor_op { false } else { *omitted },
                    };
                    for b in &mut branches {
                        b.push(next_atom.clone());
                    }
                } else {
                    // Bare variable outside `#` (e.g. `L.x` inside `i.(L.x)` or `c.(L.x)`).
                    let becomes_factor = has_factor_op;
                    let new_var =
                        prepend_ts_to_var(var, &pfx.ts_operators, becomes_factor, full_token)?;
                    if let Some((level, base, base_none, sl_omitted)) = pfx.single_level {
                        let next_atom = FactorAtom::SingleLevel {
                            var: new_var,
                            level,
                            base,
                            base_none,
                            omitted: sl_omitted,
                        };
                        for b in &mut branches {
                            b.push(next_atom.clone());
                        }
                    } else if has_factor_op {
                        let base = pfx.base_spec.unwrap_or(BaseSpec::Default);
                        for b in &mut branches {
                            b.push(FactorAtom::Factor {
                                var: new_var.clone(),
                                base,
                                omitted: false,
                            });
                            for &lvl in &pfx.omit_levels {
                                b.push(FactorAtom::SingleLevel {
                                    var: new_var.clone(),
                                    level: lvl,
                                    base: false,
                                    base_none: false,
                                    omitted: true,
                                });
                            }
                        }
                    } else {
                        let next_atom = FactorAtom::Continuous {
                            var: new_var,
                            explicit_c: pfx.saw_c,
                            omitted: pfx.saw_bare_o && in_interaction_ctx,
                        };
                        for b in &mut branches {
                            b.push(next_atom.clone());
                        }
                    }
                }
            }
            FactorAtom::Factor { var, base, omitted } => {
                let new_var = prepend_ts_to_var(var, &pfx.ts_operators, true, full_token)?;
                if let Some((level, sl_base, sl_bn, sl_omitted)) = pfx.single_level {
                    swallow_base(swallowed_by_prefix(&new_var, *base, true));
                    let next_atom = FactorAtom::SingleLevel {
                        var: new_var,
                        level,
                        base: sl_base,
                        base_none: sl_bn,
                        omitted: sl_omitted,
                    };
                    for b in &mut branches {
                        b.push(next_atom.clone());
                    }
                } else {
                    let merged_base = match pfx.base_spec {
                        Some(pb) if *base != BaseSpec::Default && *base != pb => {
                            return Err(SessionError::syntax(format!(
                                "conflicting factor base specifications in `{full_token}`"
                            )));
                        }
                        Some(pb) => pb,
                        None => *base,
                    };
                    // Black-box Stata 19.5: outside `#`, `o1.(o2.g)` unions omit levels (`0b.g
                    // 1o.g 2o.g`, rank 1); inside `#`, an inner `o#.` takes precedence on that
                    // factor (`o1.(o2.g#h)` omits only `2o.g#1o.h`).
                    let add_omits = !pfx.omit_levels.is_empty()
                        && (!in_interaction_ctx || !existing_omit_vars.contains(var.as_str()));
                    for b in &mut branches {
                        b.push(FactorAtom::Factor {
                            var: new_var.clone(),
                            base: merged_base,
                            omitted: *omitted,
                        });
                        if add_omits {
                            for &lvl in &pfx.omit_levels {
                                if !existing_omit_levels.contains(&(var.as_str(), lvl)) {
                                    b.push(FactorAtom::SingleLevel {
                                        var: new_var.clone(),
                                        level: lvl,
                                        base: false,
                                        base_none: false,
                                        omitted: true,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            FactorAtom::SingleLevel {
                var,
                level,
                base,
                base_none,
                omitted,
            } => {
                let is_companion = !*base && *omitted && factor_vars.contains(var.as_str());
                let new_var = prepend_ts_to_var(var, &pfx.ts_operators, true, full_token)?;
                if is_companion {
                    if pfx.single_level.is_none() {
                        for b in &mut branches {
                            b.push(FactorAtom::SingleLevel {
                                var: new_var.clone(),
                                level: *level,
                                base: false,
                                base_none: false,
                                omitted: true,
                            });
                        }
                    }
                    continue;
                }
                // Black-box Stata 19.5: `1.(2.g)` / `1.(2.g#h)` / `ib1.(2.g)` / `o1.(2.g)` /
                // `o1.(2.g#h)` emit both levels; `ib1.(1.g)` marks `1b.g` as base; `o1.(1.g)` /
                // `o1.(1.g#h)` marks `1o.g` as omitted.
                let mut extra_atoms: Vec<FactorAtom> = Vec::new();
                let mut self_base = *base;
                let mut self_base_none = *base_none;
                let mut self_omitted = *omitted;

                if let Some((pl, sl_base, sl_bn, sl_omitted)) = pfx.single_level {
                    if pl != *level {
                        extra_atoms.push(FactorAtom::SingleLevel {
                            var: new_var.clone(),
                            level: pl,
                            base: !in_interaction_ctx,
                            base_none: in_interaction_ctx,
                            omitted: !in_interaction_ctx || sl_omitted,
                        });
                    } else {
                        self_base |= sl_base;
                        self_base_none |= sl_bn;
                        self_omitted |= sl_omitted;
                    }
                } else if let Some(BaseSpec::Level(bl)) = pfx.base_spec {
                    if bl != *level {
                        extra_atoms.push(FactorAtom::SingleLevel {
                            var: new_var.clone(),
                            level: bl,
                            base: true,
                            base_none: false,
                            omitted: !in_interaction_ctx,
                        });
                    } else if !*base_none {
                        self_base = true;
                        self_omitted = !in_interaction_ctx;
                    }
                } else if let Some(spec) = pfx.base_spec {
                    // `ib(last).(2b.g)`: the outer base counts.
                    swallow_base(swallowed_by_prefix(&new_var, spec, false));
                    self_omitted &= !*base;
                    self_base = false;
                    self_base_none = false;
                }
                for &ol in &pfx.omit_levels {
                    if ol != *level {
                        extra_atoms.push(FactorAtom::SingleLevel {
                            var: new_var.clone(),
                            level: ol,
                            base: false,
                            base_none: in_interaction_ctx,
                            omitted: true,
                        });
                    } else {
                        self_omitted = true;
                    }
                }

                let second_atom = FactorAtom::SingleLevel {
                    var: new_var,
                    level: *level,
                    base: self_base,
                    base_none: self_base_none,
                    omitted: self_omitted,
                };
                if !extra_atoms.is_empty() {
                    let mut next_branches =
                        Vec::with_capacity(branches.len() * (extra_atoms.len() + 1));
                    for b in branches {
                        for extra in &extra_atoms {
                            let mut b1 = b.clone();
                            b1.push(extra.clone());
                            next_branches.push(b1);
                        }
                        let mut b2 = b;
                        b2.push(second_atom.clone());
                        next_branches.push(b2);
                    }
                    branches = next_branches;
                } else {
                    for b in &mut branches {
                        b.push(second_atom.clone());
                    }
                }
            }
        }
    }

    Ok(branches)
}

/// Parse one atomic factor/continuous/time-series specification (e.g. `x`, `c.x`, `co.x`, `oc.x`,
/// `o.c.x`, `i.g`, `ib2.g`, `ibn.g`, `ib(first|last|freq).g`, `2.g`, `2o.g`, `o2.g`, `o(1 2).g`,
/// `o(1/3).g`, `ib2.o3.g`, `o3ib2.g`, `o.x`, `L.x`, `L.c.x`, `l10c.x`, `i.L.g`, `L.i.g`, `iL.g`,
/// `Li.g`, `1.L.g`, `L.1.g`, `1L.g`, `1bL.g`, `ib2.L.g`, `o2.L.g`, `L.g` inside `#`) into its
/// [`FactorAtom`] bundle.
fn parse_single_atom_bundle(
    raw: &str,
    in_interaction: bool,
) -> Result<Vec<FactorAtom>, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("empty factor atom"));
    }

    // Split dot-separated segments at parenthesis depth 0 (so `ib(first).g` -> `["ib(first)", "g"]`).
    let segments = split_top_level_dots(trimmed)?;
    if segments.len() == 1 {
        let var = validate_var_ident(&segments[0])?;
        return Ok(vec![if in_interaction {
            FactorAtom::Factor {
                var,
                base: BaseSpec::Default,
                omitted: false,
            }
        } else {
            FactorAtom::Continuous {
                var,
                explicit_c: false,
                omitted: false,
            }
        }]);
    }

    let ops = &segments[..segments.len() - 1];
    let raw_var = validate_var_ident(segments.last().expect("len >= 2"))?;
    let parsed = parse_operator_segments(ops, trimmed)?;

    let ts_chain = TsChain::from_ops(&parsed.ts_operators);
    let var = if parsed.ts_operators.is_empty() {
        raw_var
    } else {
        TsVarRef {
            chain: ts_chain,
            var: raw_var,
        }
        .canonical_name()
    };

    let is_factor_atom = parsed.saw_factor
        || parsed.single_level.is_some()
        || (in_interaction && !parsed.saw_c && !parsed.saw_bare_o);

    // Black-box Stata 19.5: time-series differences (`D.`, including `D0.`) and seasonal
    // differences (`S.`, including `S0.`) are not allowed on factor variables (`r(198)`),
    // whereas pure shifts (`L#`, `F#`, identity `L.F.`) are allowed.
    if is_factor_atom
        && parsed.ts_operators.iter().any(|op| {
            matches!(
                op,
                crate::dataset::ts_ops::TsOperator::Difference(_)
                    | crate::dataset::ts_ops::TsOperator::SeasonalDifference(_)
            )
        })
    {
        return Err(SessionError::syntax(format!(
            "time-series difference or seasonal operator not allowed on factor variable `{trimmed}`"
        )));
    }

    if let Some((level, base, base_none, omitted)) = parsed.single_level {
        return Ok(vec![FactorAtom::SingleLevel {
            var,
            level,
            base,
            base_none,
            omitted,
        }]);
    }

    if is_factor_atom {
        let mut bundle = Vec::with_capacity(1 + parsed.omit_levels.len());
        bundle.push(FactorAtom::Factor {
            var: var.clone(),
            base: parsed.base_spec.unwrap_or(BaseSpec::Default),
            omitted: false,
        });
        for lvl in parsed.omit_levels {
            bundle.push(FactorAtom::SingleLevel {
                var: var.clone(),
                level: lvl,
                base: false,
                base_none: false,
                omitted: true,
            });
        }
        return Ok(bundle);
    }

    // Continuous (`c.`, `co.`, `oc.`, `o.c.`, `o.`, or standalone `L.x`) — in Stata 19.5, bare
    // `o.var` is ALWAYS continuous omitted (even inside `#`, e.g. `o.g1#c.x1` -> `c.g1#c.x1`,
    // `o2.g1#o.x1` -> `2o.g1#co.x1`).
    Ok(vec![FactorAtom::Continuous {
        var,
        explicit_c: parsed.saw_c,
        omitted: parsed.saw_bare_o,
    }])
}

fn parse_base_suffix(rest: &str, full_atom: &str) -> Result<BaseSpec, SessionError> {
    if rest == "n" || rest == "(none)" {
        return Ok(BaseSpec::None);
    }
    if rest == "(first)" {
        return Ok(BaseSpec::First);
    }
    if rest == "(last)" {
        return Ok(BaseSpec::Last);
    }
    if rest == "(freq)" {
        return Ok(BaseSpec::Freq);
    }
    let digits = rest
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(rest);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        let level: i64 = digits.parse().map_err(|_| {
            SessionError::syntax(format!("invalid base level `{rest}` in `{full_atom}`"))
        })?;
        return Ok(BaseSpec::Level(level));
    }
    if digits.starts_with('-') && digits[1..].bytes().all(|b| b.is_ascii_digit()) {
        return Err(SessionError::runtime(
            452,
            format!("factor base level may not be negative in `{full_atom}`"),
        ));
    }
    Err(SessionError::syntax(format!(
        "invalid factor base specification in `{full_atom}`"
    )))
}

/// Return `true` if `token` contains a Stata time-series operator (`L.`, `F.`, `D.`, `S.`,
/// or numbered/parenthesized variants like `L2.y`, `D1.x`).
#[must_use]
pub fn has_timeseries_operator(token: &str) -> bool {
    let Ok(segments) = split_top_level_dots(token.trim()) else {
        return false;
    };
    if segments.len() < 2 {
        return false;
    }
    segments[..segments.len() - 1]
        .iter()
        .any(|op| is_timeseries_operator(op))
}

/// Detect Stata time-series operators (`L.`, `F.`, `D.`, `S.` and numbered/parenthesized variants
/// like `L2.`, `F1.`, `D2.`, `L(1/2).`).
fn is_timeseries_operator(op: &str) -> bool {
    let lower = op.trim().to_ascii_lowercase();
    let bytes = lower.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if !matches!(bytes[0], b'l' | b'f' | b'd' | b's') {
        return false;
    }
    let rest = &lower[1..];
    rest.is_empty()
        || rest.bytes().all(|b| b.is_ascii_digit())
        || (rest.starts_with('(') && rest.ends_with(')'))
}

fn split_top_level_dots(raw: &str) -> Result<Vec<String>, SessionError> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;

    for (i, ch) in raw.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth == 0 {
                    return Err(SessionError::syntax(format!("unexpected ')' in `{raw}`")));
                }
                depth -= 1;
            }
            '.' if depth == 0 => {
                let piece = &raw[start..i];
                if piece.is_empty() {
                    return Err(SessionError::syntax(format!(
                        "empty operator before '.' in `{raw}`"
                    )));
                }
                parts.push(piece.to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(SessionError::syntax(format!("unterminated '(' in `{raw}`")));
    }
    let tail = &raw[start..];
    if tail.is_empty() {
        return Err(SessionError::syntax(format!("trailing '.' in `{raw}`")));
    }
    parts.push(tail.to_string());
    Ok(parts)
}

fn validate_var_ident(name: &str) -> Result<String, SessionError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax(
            "empty variable name in factor varlist",
        ));
    }
    // Letters of any script (`i.région`), as `commands::is_valid_stata_name_syntax`.
    let mut chars = trimmed.chars();
    let first = chars.next().expect("non-empty");
    if !(first.is_alphabetic() || first == '_')
        || !chars.all(|c| c.is_alphabetic() || c.is_ascii_digit() || c == '_')
    {
        return Err(SessionError::syntax(format!(
            "invalid variable name `{trimmed}` in factor varlist"
        )));
    }
    Ok(trimmed.to_string())
}

// ===========================================================================
// Design-matrix expansion & canonical Stata stripe construction
// ===========================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TermVarSignature {
    factor_vars: BTreeSet<String>,
    cont_vars: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ColumnIdentityKey {
    factor_levels: BTreeMap<String, i64>,
    cont_vars: BTreeMap<String, usize>,
}

/// Expand a parsed Stata RHS varlist over the active kept sample into a column-major design
/// matrix and reusable [`FittedDesignSpec`].
///
/// Enforces:
/// - Non-negative integer factor validation (`_rc = 452` on negative/non-integer values;
///   `_rc = 109` on string factor variables; `_rc = 111` on missing variables).
/// - Exact Stata canonical `(equation, term)` stripes (`1b.g`, `2.g`, `1bn.g`, `1b.g#co.x`,
///   `2.g#c.x`, `1b.g#2o.h`, `3o.g#2o.h`, `o.x`, `_cons`).
/// - Duplicate continuous/interaction terms preserved as omitted `o.` columns; duplicate
///   standalone factor terms deduplicated cleanly.
/// - Empty interaction cells marked `is_empty = true`, `is_omitted = true` with `o.` stripes.
pub fn expand_design_matrix(
    dataset: &StataDataset,
    sample: &SampleIndexMap,
    parsed: &ParsedTermList,
    equation: &str,
    include_constant: bool,
) -> Result<ExpandedDesignMatrix, SessionError> {
    expand_design_matrix_borrowed(dataset, sample, parsed, equation, include_constant)
        .map(BorrowedDesignMatrix::into_owned)
}

std::thread_local! {
    static SKIP_OMITTED_TERMS: Cell<bool> = const { Cell::new(false) };
    /// The bases that levels swallowed in the token that is parsed.
    static SWALLOWED_BASES: RefCell<Vec<SwallowedBase>> = const { RefCell::new(Vec::new()) };
}

/// A level of `var` stands where `base` was typed. For Stata the list names that base all the same.
#[derive(Debug, Clone, PartialEq)]
struct SwallowedBase {
    var: String,
    base: BaseSpec,
    /// The level comes first (`2.g#ib3.g`, not `ib3.g#2.g`).
    after_level: bool,
    /// Interactions get cells of this base.
    has_cells: bool,
    /// `#` or `##` swallowed it, not a prefix. True if that also omits the level (`2o.g#ib3.g`).
    crossing: Option<bool>,
}

fn swallowed_by_prefix(var: &str, base: BaseSpec, after_level: bool) -> SwallowedBase {
    SwallowedBase {
        var: var.to_string(),
        base,
        after_level,
        has_cells: false,
        crossing: None,
    }
}

fn swallow_base(entry: SwallowedBase) {
    SWALLOWED_BASES.with_borrow_mut(|all| {
        if entry.base != BaseSpec::Default && !all.contains(&entry) {
            all.push(entry);
        }
    });
}

/// While it lives, omitted terms give interactions no base. `stepwise` splits its list into single
/// cells before it fits, and those take no base from an `o.x` beside them.
pub(crate) struct OmittedTermsSkipped(bool);

impl OmittedTermsSkipped {
    pub(crate) fn start() -> Self {
        Self(SKIP_OMITTED_TERMS.with(|skip| skip.replace(true)))
    }
}

impl Drop for OmittedTermsSkipped {
    fn drop(&mut self) {
        SKIP_OMITTED_TERMS.with(|skip| skip.set(self.0));
    }
}

/// What a thread knows about the terms of its fits beside their text. Another thread that makes
/// some of the fits has to know it, too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TermRules {
    skips_omitted: bool,
    skips_base: bool,
    shares_levels: bool,
}

/// Gives the thread its own rules back.
pub(crate) struct TakenOver(TermRules);

impl TermRules {
    pub(crate) fn of_this_thread() -> Self {
        Self {
            skips_omitted: SKIP_OMITTED_TERMS.get(),
            skips_base: single_levels::SKIPS_BASE.get(),
            shares_levels: single_levels::SHARED_LEVELS.get(),
        }
    }

    pub(crate) fn take_over(self) -> TakenOver {
        let own = Self::of_this_thread();
        self.set();
        TakenOver(own)
    }

    fn set(self) {
        SKIP_OMITTED_TERMS.set(self.skips_omitted);
        single_levels::SKIPS_BASE.set(self.skips_base);
        single_levels::SHARED_LEVELS.set(self.shares_levels);
    }
}

impl Drop for TakenOver {
    fn drop(&mut self) {
        self.0.set();
    }
}

/// Zero-copy counterpart of [`expand_design_matrix`] returning [`BorrowedDesignMatrix`]: borrows
/// missing-free `ColumnData::Double` slices directly when `all_rows == true`, and keeps `_cons`
/// and omitted columns allocation-free via [`DesignColumnView::Constant`] / [`DesignColumnView::Zero`].
pub fn expand_design_matrix_borrowed<'a>(
    dataset: &'a StataDataset,
    sample: &SampleIndexMap,
    parsed: &ParsedTermList,
    equation: &str,
    include_constant: bool,
) -> Result<BorrowedDesignMatrix<'a>, SessionError> {
    let caller = Caller::Other;
    expand_terms(dataset, sample, parsed, equation, include_constant, caller)
}

/// Which command expands its terms, where that changes the bases beside single levels.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Caller {
    Regress,
    /// The terms have the bases already that `fvset` names.
    ZeroInflated,
    Other,
}

/// [`expand_design_matrix`] for `zip` and `zinb`, which settle the bases of `fvset` themselves.
pub(crate) fn expand_design_matrix_with_bases(
    dataset: &StataDataset,
    sample: &SampleIndexMap,
    parsed: &ParsedTermList,
    equation: &str,
    include_constant: bool,
) -> Result<ExpandedDesignMatrix, SessionError> {
    let caller = Caller::ZeroInflated;
    expand_terms(dataset, sample, parsed, equation, include_constant, caller)
        .map(BorrowedDesignMatrix::into_owned)
}

/// [`expand_design_matrix_borrowed`] for `regress`, which tells `2b.g##i.h` from
/// `2b.g i.h 2b.g#i.h`: it omits `2b.g#2.h` of the first. The other commands estimate it in both,
/// but for `svy: regress`, `meta regress`, and `stepwise` with any command.
pub(crate) fn expand_design_matrix_of_regress<'a>(
    dataset: &'a StataDataset,
    sample: &SampleIndexMap,
    parsed: &ParsedTermList,
    include_constant: bool,
) -> Result<BorrowedDesignMatrix<'a>, SessionError> {
    expand_terms(
        dataset,
        sample,
        parsed,
        "",
        include_constant,
        Caller::Regress,
    )
}

fn expand_terms<'a>(
    dataset: &'a StataDataset,
    sample: &SampleIndexMap,
    parsed: &ParsedTermList,
    equation: &str,
    include_constant: bool,
    caller: Caller,
) -> Result<BorrowedDesignMatrix<'a>, SessionError> {
    let n_rows = sample.n_kept();
    let kept_rows = sample.kept_rows();
    let all_rows = n_rows == dataset.n_obs();

    // Fast path: plain single-atom non-omitted continuous terms (no `#`, no `i.`, no `o.`).
    // Borrows missing-free `Double` columns with zero allocation and keeps `_cons` implicit.
    let all_plain_cont = parsed.terms.iter().all(|term| {
        term.atoms.len() == 1
            && matches!(
                &term.atoms[0],
                FactorAtom::Continuous { omitted: false, .. }
            )
    });
    if all_plain_cont {
        let cap = parsed.terms.len() + usize::from(include_constant);
        let mut columns = Vec::with_capacity(cap);
        let mut full_columns = Vec::with_capacity(cap);
        let mut seen: HashSet<&str> = HashSet::with_capacity(parsed.terms.len());
        for term in &parsed.terms {
            let FactorAtom::Continuous { var: var_name, .. } = &term.atoms[0] else {
                unreachable!()
            };
            let ts_owned: Option<ColumnData>;
            let var_data: &ColumnData = if let Some(var) = dataset.variable(var_name) {
                if !var.storage_type().is_numeric() {
                    return Err(SessionError::type_mismatch(format!(
                        "variable {var_name} is string; numeric variable required"
                    )));
                }
                var.data()
            } else if let Some(ts_ref) = parse_ts_varname(var_name)
                && !ts_ref.chain.is_identity()
            {
                let base_idx = resolve_ts_base_var_index(dataset, &ts_ref.var)?;
                if !dataset.variables()[base_idx].storage_type().is_numeric() {
                    return Err(SessionError::type_mismatch(format!(
                        "variable {} is string; numeric variable required",
                        ts_ref.var
                    )));
                }
                ts_owned = Some(ts_column(dataset, &ts_ref)?);
                ts_owned.as_ref().expect("just set")
            } else {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {var_name} not found"),
                ));
            };
            let is_duplicate = !seen.insert(var_name.as_str());
            let values = if is_duplicate {
                DesignColumnView::Zero
            } else if let Some(var) = dataset.variable(var_name) {
                DesignColumnView::from_cow(borrow_finite_column(
                    var.data(),
                    kept_rows,
                    all_rows,
                    var_name,
                )?)
            } else {
                DesignColumnView::Owned(extract_finite_column(
                    var_data, kept_rows, all_rows, var_name,
                )?)
            };
            let components = vec![FittedComponent::Continuous {
                var: var_name.clone(),
                omitted_tag: is_duplicate,
            }];
            let stripe_term = FittedColumnSpec::format_stripe_term(&components, is_duplicate);
            columns.push(FittedColumnSpec {
                stripe: (equation.to_string(), stripe_term),
                components,
                is_base: false,
                is_empty: false,
                is_duplicate,
                is_omitted: is_duplicate,
                drops_predicted_obs: false,
                perfect_pred_kept_value: 0.0,
            });
            full_columns.push(values);
        }
        if include_constant {
            columns.push(FittedColumnSpec {
                stripe: (equation.to_string(), "_cons".to_string()),
                components: vec![FittedComponent::Constant],
                is_base: false,
                is_empty: false,
                is_duplicate: false,
                is_omitted: false,
                drops_predicted_obs: false,
                perfect_pred_kept_value: 0.0,
            });
            full_columns.push(DesignColumnView::Constant);
        }
        return Ok(BorrowedDesignMatrix {
            spec: FittedDesignSpec {
                equation: equation.to_string(),
                columns,
                factor_levels: BTreeMap::new(),
                include_constant,
                aliases: None,
                alias_snapshot: None,
            },
            n_rows,
            full_columns,
        });
    }

    // 1. Validate every referenced variable exists and is numeric; collect factor levels and
    //    frequency counts on the kept estimation sample.
    let mut cont_cache: HashMap<String, Cow<'a, [f64]>> = HashMap::new();
    let mut factor_int_cache: HashMap<String, Vec<i64>> = HashMap::new();
    let mut factor_counts: HashMap<String, BTreeMap<i64, f64>> = HashMap::new();
    let mut factor_levels: BTreeMap<String, Vec<i64>> = BTreeMap::new();

    let sample_weights = sample.weights();

    for term in &parsed.terms {
        for atom in &term.atoms {
            let var_name = atom.var_name();
            let ts_owned: Option<ColumnData>;
            let borrowed_var = dataset.variable(var_name);
            let var_data: &ColumnData = if let Some(var) = borrowed_var {
                if !var.storage_type().is_numeric() {
                    return Err(SessionError::type_mismatch(format!(
                        "variable {var_name} is string; numeric variable required"
                    )));
                }
                var.data()
            } else if let Some(ts_ref) = parse_ts_varname(var_name)
                && !ts_ref.chain.is_identity()
            {
                let base_idx = resolve_ts_base_var_index(dataset, &ts_ref.var)?;
                if !dataset.variables()[base_idx].storage_type().is_numeric() {
                    return Err(SessionError::type_mismatch(format!(
                        "variable {} is string; numeric variable required",
                        ts_ref.var
                    )));
                }
                ts_owned = Some(ts_column(dataset, &ts_ref)?);
                ts_owned.as_ref().expect("just set")
            } else {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {var_name} not found"),
                ));
            };

            if atom.is_factor() {
                if !factor_int_cache.contains_key(var_name) {
                    let mut int_vals = Vec::with_capacity(n_rows);
                    let mut counts = LevelTable::for_rows(n_rows);
                    for (kept_idx, &orig_row) in kept_rows.iter().enumerate() {
                        let raw = match var_data.get_num(orig_row) {
                            Some(StataNum::Finite(v)) if v.is_finite() => v,
                            _ => {
                                return Err(SessionError::runtime(
                                    198,
                                    format!(
                                        "missing value encountered in factor variable {var_name} inside kept sample"
                                    ),
                                ));
                            }
                        };
                        if raw < 0.0 {
                            return Err(SessionError::runtime(
                                452,
                                format!(
                                    "factor variable {var_name} may not contain negative values"
                                ),
                            ));
                        }
                        let Some(int_v) = as_nonneg_integer(raw) else {
                            return Err(SessionError::runtime(
                                452,
                                format!(
                                    "factor variable {var_name} may not contain noninteger values"
                                ),
                            ));
                        };
                        int_vals.push(int_v);
                        // Stata `ib(freq).` weights level frequencies for all weight types (`fw`, `aw`, `pw`).
                        let w = sample_weights.map_or(1.0, |ws| ws[kept_idx]);
                        *counts.entry(int_v).get_or_insert(0.0) += w;
                    }
                    let counts: BTreeMap<i64, f64> = counts.into_levels().collect();
                    let levels: Vec<i64> = counts.keys().copied().collect();
                    factor_levels.insert(var_name.to_string(), levels);
                    factor_counts.insert(var_name.to_string(), counts);
                    factor_int_cache.insert(var_name.to_string(), int_vals);
                }
            } else if !cont_cache.contains_key(var_name) {
                let vals = if let Some(var) = borrowed_var {
                    borrow_finite_column(var.data(), kept_rows, all_rows, var_name)?
                } else {
                    Cow::Owned(extract_finite_column(
                        var_data, kept_rows, all_rows, var_name,
                    )?)
                };
                cont_cache.insert(var_name.to_string(), vals);
            }
        }
    }

    // 2. Unpack every parsed term into logical atoms (attaching `o#.` companion SingleLevels to
    //    their parent `Factor` and canonicalizing factor-before-continuous order per Stata 19.5),
    //    then merge standalone factor main effects (`o2.g1 i.g1`, `i.g1 ib3.g1`, `o2.g1 o3.g1`).
    let mut logical_terms: Vec<Vec<LogicalAtom>> = parsed
        .terms
        .iter()
        .map(|term| unpack_and_canonicalize_term(&term.atoms))
        .collect();
    let observed_levels = factor_levels.clone();
    let settled = single_levels::settle(
        dataset,
        parsed,
        &mut logical_terms,
        &mut factor_levels,
        &mut factor_counts,
        caller != Caller::ZeroInflated,
    )?;

    // Black-box Stata 19.5: if a standalone full factor with an explicit numeric base (`ib1.g`)
    // appears BEFORE a standalone SingleLevel of the same variable (`ib1.g 2.g`, `ib1.g 1.g 2.g`,
    // `ib2.g 2.g`), Stata narrows `ib1.g` to its explicit base level `1b.g` alongside the listed
    // single levels (marking any already-listed matching level `b.` without duplicating it, and
    // establishing `standalone_base_levels["g"] = 1` for interactions), whereas `2.g ib1.g` or
    // `i.g 2.g` drops the full factor completely.
    {
        let mut first_single_pos: HashMap<String, usize> = HashMap::new();
        let mut single_lvls_by_var: HashMap<String, BTreeSet<i64>> = HashMap::new();
        let mut single_has_bn: HashSet<String> = HashSet::new();
        for (idx, latoms) in logical_terms.iter().enumerate() {
            if latoms.len() == 1
                && let LogicalAtom::SingleLevel {
                    var,
                    level,
                    base_none,
                    ..
                } = &latoms[0]
            {
                first_single_pos.entry(var.clone()).or_insert(idx);
                single_lvls_by_var
                    .entry(var.clone())
                    .or_default()
                    .insert(*level);
                if *base_none {
                    single_has_bn.insert(var.clone());
                }
            }
        }
        let mut promoted: HashSet<String> = HashSet::new();
        let mut mark_single_base: HashMap<String, i64> = HashMap::new();
        let mut drop_indices: HashSet<usize> = HashSet::new();
        for (idx, latoms) in logical_terms.iter_mut().enumerate() {
            if latoms.len() == 1
                && let LogicalAtom::Factor {
                    var,
                    base: BaseSpec::Level(b),
                    omitted_levels,
                    ..
                } = &latoms[0]
                && omitted_levels.is_empty()
                && let Some(&spos) = first_single_pos.get(var)
                && idx < spos
                && promoted.insert(var.clone())
            {
                if single_has_bn.contains(var) {
                    return Err(SessionError::runtime(
                        198,
                        format!("conflicting base levels specified for factor variable {var}"),
                    ));
                }
                let v = var.clone();
                let lvl = *b;
                if single_lvls_by_var
                    .get(&v)
                    .is_some_and(|lvls| lvls.contains(&lvl))
                {
                    mark_single_base.insert(v.clone(), lvl);
                    // Keep the `Factor` slot as a positional anchor when 2+ standalone
                    // `SingleLevel`s exist (`ib1.g##c.z 1.g 2.g` -> `1b.g 2.g` at index 0).
                    if single_lvls_by_var.get(&v).is_none_or(|lvls| lvls.len() < 2) {
                        drop_indices.insert(idx);
                    }
                } else {
                    latoms[0] = LogicalAtom::SingleLevel {
                        var: v,
                        level: lvl,
                        base: true,
                        base_none: false,
                        omitted: false,
                    };
                }
            }
        }
        if !mark_single_base.is_empty() {
            for latoms in &mut logical_terms {
                if latoms.len() == 1
                    && let LogicalAtom::SingleLevel {
                        var,
                        level,
                        base,
                        base_none,
                        ..
                    } = &mut latoms[0]
                    && mark_single_base.get(var) == Some(level)
                    && !*base_none
                {
                    *base = true;
                }
            }
        }
        if !drop_indices.is_empty() {
            let mut cur = 0usize;
            logical_terms.retain(|_| {
                let keep = !drop_indices.contains(&cur);
                cur += 1;
                keep
            });
        }
    }

    let resolve_explicit_base = |var: &str, spec: BaseSpec| -> Option<i64> {
        let levels = factor_levels.get(var);
        let counts = factor_counts.get(var);
        match spec {
            BaseSpec::None | BaseSpec::Default => None,
            BaseSpec::Level(lvl) => Some(lvl),
            BaseSpec::First => levels.and_then(|l| l.first().copied()),
            BaseSpec::Last => levels.and_then(|l| l.last().copied()),
            BaseSpec::Freq => counts.and_then(|c| {
                c.iter()
                    .max_by(|(l1, c1), (l2, c2)| c1.total_cmp(c2).then_with(|| l2.cmp(l1)))
                    .map(|(&lvl, _)| lvl)
            }),
        }
    };
    let base_among = |var: &str, spec: BaseSpec, levels: &BTreeSet<i64>| match spec {
        BaseSpec::First => levels.first().copied(),
        BaseSpec::Last => levels.last().copied(),
        BaseSpec::Freq => {
            let counts = factor_counts.get(var)?;
            let count = |level: &i64| counts.get(level).copied().unwrap_or(0.0);
            (levels.iter().rev().copied()).max_by(|a, b| count(a).total_cmp(&count(b)))
        }
        _ => resolve_explicit_base(var, spec),
    };
    let (mut logical_terms, based) =
        merge_omitted_levels(logical_terms, resolve_explicit_base, base_among)?;
    let default_base = |var: &str| match resolve_fvset_base_spec(dataset, var) {
        BaseSpec::Default => resolve_explicit_base(var, BaseSpec::First),
        spec => resolve_explicit_base(var, spec),
    };
    mark_listed_base(&mut logical_terms, &based, default_base);

    // Collect merged standalone factor specs (`BaseSpec`, `omitted_all`, `omitted_levels`) and
    // detect variables that also have standalone `SingleLevel` indicators (`1.z i.z`, `o2.g 2.g`).
    let mut merged_factor_mains: HashMap<String, (BaseSpec, bool, BTreeSet<i64>)> = HashMap::new();
    let mut standalone_single_vars: HashSet<String> = HashSet::new();
    let mut standalone_single_levels: HashMap<String, BTreeSet<i64>> = HashMap::new();
    let mut standalone_base_levels: HashMap<String, i64> = HashMap::new();
    let mut narrowed_interaction_sigs: HashSet<TermVarSignature> = HashSet::new();
    for latoms in &logical_terms {
        if latoms.len() == 1 {
            match &latoms[0] {
                LogicalAtom::Factor {
                    var,
                    base,
                    omitted_all,
                    omitted_levels,
                } => {
                    let entry = merged_factor_mains
                        .entry(var.clone())
                        .or_insert_with(|| (BaseSpec::Default, false, BTreeSet::new()));
                    if entry.0 == BaseSpec::Default && *base != BaseSpec::Default {
                        entry.0 = *base;
                    }
                    entry.1 |= *omitted_all;
                    entry.2.extend(omitted_levels.iter().copied());
                }
                LogicalAtom::SingleLevel {
                    var, level, base, ..
                } => {
                    standalone_single_vars.insert(var.clone());
                    standalone_single_levels
                        .entry(var.clone())
                        .or_default()
                        .insert(*level);
                    if *base {
                        standalone_base_levels.insert(var.clone(), *level);
                    }
                }
                LogicalAtom::Continuous { .. } => {}
            }
        } else if latoms
            .iter()
            .any(|a| matches!(a, LogicalAtom::SingleLevel { .. }))
        {
            narrowed_interaction_sigs.insert(logical_term_sig(latoms));
        }
    }

    // Collect explicit factor `BaseSpec` across ALL terms (both standalone mains and interactions,
    // including single-level `1b.g` / `1bn.g`):
    // - Conflicting explicit bases for the same factor variable (`ib2.g i.h#ib1.g`, `1b.g i.h#ib2.g`,
    //   `ib2.g i.h#1b.g`) are r(198).
    // - A single explicit base propagates bidirectionally across mains and interactions
    //   (`i.bn.g i.t#i.g`, `i.h#ib2.g i.g`).
    let mut explicit_factor_bases: HashMap<String, BaseSpec> = HashMap::new();
    for latoms in logical_terms.iter().chain(&based) {
        for atom in latoms {
            let explicit: Option<(&str, BaseSpec)> = match atom {
                LogicalAtom::Factor { var, base, .. } if *base != BaseSpec::Default => {
                    Some((var.as_str(), *base))
                }
                LogicalAtom::SingleLevel {
                    var,
                    level,
                    base: true,
                    ..
                } => Some((var.as_str(), BaseSpec::Level(*level))),
                LogicalAtom::SingleLevel {
                    var,
                    base_none: true,
                    ..
                } => Some((var.as_str(), BaseSpec::None)),
                _ => None,
            };
            if let Some((var, spec)) = explicit {
                if let Some(&prev) = explicit_factor_bases.get(var) {
                    let prev_none = prev == BaseSpec::None;
                    let spec_none = spec == BaseSpec::None;
                    if prev_none != spec_none
                        || (!prev_none
                            && resolve_explicit_base(var, prev) != resolve_explicit_base(var, spec))
                    {
                        return Err(SessionError::runtime(
                            198,
                            format!("conflicting base levels specified for factor variable {var}"),
                        ));
                    }
                } else {
                    explicit_factor_bases.insert(var.to_string(), spec);
                }
            }
        }
    }

    // Black-box Stata 19.5: when a variable has 2+ distinct standalone `SingleLevel` terms
    // (and no full `Factor(var)` term):
    // 1. All standalone `SingleLevel` terms of `var` are grouped at the first occurrence of `var`
    //    and sorted ascending by level (`2.g x 1.g` -> `1b.g 2.g x`).
    // 2. When no inline `b.`/`bn.` is specified, the base is resolved from (a) explicit `ib#.`
    //    in an interaction (if present among listed levels), (b) `fvset base` (`_fv_base`, if
    //    present among listed levels), or (c) the smallest listed level INCLUDING omitted levels
    //    (`0o.g 1.g 2.g` -> `0b.g 1.g 2.g`, `2o.g 3.g` -> `2b.g 3.g`).
    // 3. When `bn.` is present on any standalone level (`1.g 2bn.g`), Stata attaches `bn.` to the
    //    smallest listed level (`1bn.g 2.g`).
    // 4. The chosen base is also recorded in `standalone_base_levels` so multi-level interactions
    //    of the same variable (`1.g 2.g x 1.g#c.x 2.g#c.x` -> `1b.g#co.x`) inherit it.
    let mut standalone_single_implicit_base: HashMap<String, i64> = HashMap::new();
    let mut multi_single_vars: HashSet<String> = HashSet::new();
    let mut bn_min_level_for_var: HashMap<String, i64> = HashMap::new();
    {
        #[derive(Default)]
        struct StandaloneSingleLevels {
            all_lvls: BTreeSet<i64>,
            any_base: bool,
            any_bn: bool,
        }
        let mut by_var: HashMap<String, StandaloneSingleLevels> = HashMap::new();
        for latoms in &logical_terms {
            if latoms.len() == 1
                && let LogicalAtom::SingleLevel {
                    var,
                    level,
                    base,
                    base_none,
                    ..
                } = &latoms[0]
            {
                let e = by_var.entry(var.clone()).or_default();
                e.all_lvls.insert(*level);
                e.any_base |= *base;
                e.any_bn |= *base_none;
            }
        }
        let resolve_fvset_spec = |var: &str| -> BaseSpec { resolve_fvset_base_spec(dataset, var) };
        let resolve_in_listed =
            |var: &str, spec: BaseSpec, listed: &BTreeSet<i64>| -> Option<i64> {
                let candidate = match spec {
                    BaseSpec::None | BaseSpec::Default => None,
                    BaseSpec::Level(lvl) => Some(lvl),
                    BaseSpec::First => listed.first().copied(),
                    BaseSpec::Last => listed.last().copied(),
                    BaseSpec::Freq => factor_counts.get(var).and_then(|c| {
                        listed.iter().copied().max_by(|l1, l2| {
                            let c1 = c.get(l1).copied().unwrap_or(0.0);
                            let c2 = c.get(l2).copied().unwrap_or(0.0);
                            c1.total_cmp(&c2).then_with(|| l2.cmp(l1))
                        })
                    }),
                };
                candidate.filter(|lvl| listed.contains(lvl))
            };
        for (var, st) in by_var {
            if st.all_lvls.len() >= 2 {
                multi_single_vars.insert(var.clone());
                if st.any_bn {
                    if let Some(&min_lvl) = st.all_lvls.first() {
                        bn_min_level_for_var.insert(var.clone(), min_lvl);
                    }
                } else if !st.any_base {
                    let chosen = match explicit_factor_bases.get(&var).copied() {
                        Some(BaseSpec::None) => None,
                        Some(spec) => resolve_in_listed(&var, spec, &st.all_lvls),
                        None => match resolve_fvset_spec(&var) {
                            BaseSpec::None => None,
                            BaseSpec::Default => st.all_lvls.first().copied(),
                            fv_spec => resolve_in_listed(&var, fv_spec, &st.all_lvls),
                        },
                    };
                    if let Some(b) = chosen {
                        standalone_single_implicit_base.insert(var.clone(), b);
                        standalone_base_levels.insert(var, b);
                    } else {
                        let has_kept_explicit_base = logical_terms.iter().any(|latoms| {
                            latoms.len() > 1
                                && latoms.iter().any(|atom| match atom {
                                    LogicalAtom::Factor { var: av, base, .. } => {
                                        let base = match (base, explicit_factor_bases.get(av)) {
                                            (BaseSpec::Default, Some(explicit)) => explicit,
                                            _ => base,
                                        };
                                        av == &var
                                            && !matches!(base, BaseSpec::Default | BaseSpec::None)
                                    }
                                    LogicalAtom::SingleLevel {
                                        var: av,
                                        base: true,
                                        ..
                                    } => av == &var,
                                    _ => false,
                                })
                        });
                        if !has_kept_explicit_base && let Some(&min_lvl) = st.all_lvls.first() {
                            bn_min_level_for_var.insert(var.clone(), min_lvl);
                        }
                    }
                }
            } else if st.all_lvls.len() == 1
                && !st.any_bn
                && !st.any_base
                && let Some(spec) = explicit_factor_bases.get(&var).copied()
                && let Some(b) = resolve_explicit_base(&var, spec)
                && st.all_lvls.contains(&b)
            {
                standalone_single_implicit_base.insert(var.clone(), b);
                standalone_base_levels.insert(var, b);
            }
        }
    }

    // Group, deduplicate, and ascending-sort standalone `SingleLevel` terms for variables with 2+
    // listed levels (or 1 level narrowing a standalone `Factor` from `##`) at the FIRST standalone
    // appearance of that variable (`i.g##i.h 1.g` -> `1bn.g` first, `i.g##c.z 1.g 2.g` -> `1b.g 2.g`
    // first), and normalize `bn.` to the smallest listed level (`1.g 2bn.g` -> `1bn.g 2.g`).
    let mut reorder_single_vars = multi_single_vars.clone();
    for var in &standalone_single_vars {
        if merged_factor_mains.contains_key(var) {
            reorder_single_vars.insert(var.clone());
        }
    }
    if !reorder_single_vars.is_empty() {
        let mut grouped: HashMap<String, Vec<Vec<LogicalAtom>>> = HashMap::new();
        for latoms in &logical_terms {
            if latoms.len() == 1
                && let LogicalAtom::SingleLevel { var, .. } = &latoms[0]
                && reorder_single_vars.contains(var)
            {
                grouped.entry(var.clone()).or_default().push(latoms.clone());
            }
        }
        for (var, bucket) in &mut grouped {
            bucket.sort_by_key(|latoms| match &latoms[0] {
                LogicalAtom::SingleLevel { level, base, .. } => (*level, !*base),
                _ => (i64::MAX, true),
            });
            // Black-box Stata 19.5: repeated standalone levels in a multi-level bucket are bound
            // into one level (`1.g 2.g 2.g x` and `1.g 2.g 2.g##c.z x` emit `1b.g 2.g`, no `2o.g`).
            bucket.dedup_by(|b, a| match (&a[0], &b[0]) {
                (
                    LogicalAtom::SingleLevel {
                        var: va,
                        level: la,
                        omitted: oa,
                        ..
                    },
                    LogicalAtom::SingleLevel {
                        var: vb,
                        level: lb,
                        omitted: ob,
                        ..
                    },
                ) => va == vb && la == lb && !*oa && !*ob,
                _ => false,
            });
            if let Some(&min_lvl) = bn_min_level_for_var.get(var) {
                for latoms in bucket.iter_mut() {
                    if let LogicalAtom::SingleLevel {
                        level, base_none, ..
                    } = &mut latoms[0]
                    {
                        *base_none = *level == min_lvl;
                    }
                }
            }
        }
        let mut emitted_vars: HashSet<String> = HashSet::new();
        let mut reordered: Vec<Vec<LogicalAtom>> = Vec::with_capacity(logical_terms.len());
        for latoms in logical_terms {
            if latoms.len() == 1 {
                let target_var = match &latoms[0] {
                    LogicalAtom::SingleLevel { var, .. } if reorder_single_vars.contains(var) => {
                        Some(var.clone())
                    }
                    LogicalAtom::Factor { var, .. } if reorder_single_vars.contains(var) => {
                        Some(var.clone())
                    }
                    _ => None,
                };
                if let Some(var) = target_var {
                    if emitted_vars.insert(var.clone())
                        && let Some(bucket) = grouped.remove(&var)
                    {
                        reordered.extend(bucket);
                    }
                    continue;
                }
            }
            reordered.push(latoms);
        }
        logical_terms = reordered;
    }

    let mut factor_explicit_base_levels: HashMap<String, i64> = HashMap::new();
    for latoms in &logical_terms {
        for atom in latoms {
            if let LogicalAtom::Factor { var, base, .. } = atom
                && !matches!(*base, BaseSpec::Default | BaseSpec::None)
                && let Some(b_lvl) = resolve_explicit_base(var, *base)
            {
                factor_explicit_base_levels.insert(var.clone(), b_lvl);
            }
        }
    }

    // Group, collapse, deduplicate, and ascending-sort interaction terms sharing the exact same
    // `(factor_vars, cont_vars)` signature at their FIRST appearance when any term in that
    // signature contains a `SingleLevel` atom:
    // - Pure default/none-base `Factor` terms (`i.g#i.h`, `i.g#c.z`, `ibn.g#i.h`) are narrowed
    //   away by `SingleLevel` terms, whereas explicit-base `Factor` terms (`ib2.g#i.h`,
    //   `ib2.g#c.z`) survive.
    // - Any `Factor` atom whose variable is narrowed by a `SingleLevel` elsewhere in the same
    //   signature collapses to its own base level (`ib2.g#i.h 1.g#i.h` -> `1.g#i.h 2b.g#i.h`,
    //   `1.g#c.z ib2.g#c.z` -> `1.g#c.z 2b.g#c.z`, `i.g#1.h 2.g#i.h` -> `0b.g#1.h 2.g#0b.h`).
    {
        let has_single_atom = |latoms: &[LogicalAtom]| -> bool {
            latoms.len() > 1
                && latoms
                    .iter()
                    .any(|a| matches!(a, LogicalAtom::SingleLevel { .. }))
        };
        let has_explicit_base_factor = |latoms: &[LogicalAtom]| -> bool {
            latoms.len() > 1
                && latoms.iter().any(|a| {
                    matches!(
                        a,
                        LogicalAtom::Factor {
                            base: BaseSpec::Level(_),
                            ..
                        }
                    )
                })
        };
        let mut sigs_with_single: HashSet<TermVarSignature> = HashSet::new();
        let mut sig_first_order: HashMap<TermVarSignature, Vec<String>> = HashMap::new();
        for latoms in &logical_terms {
            if latoms.len() > 1 {
                let sig = logical_term_sig(latoms);
                sig_first_order.entry(sig.clone()).or_insert_with(|| {
                    latoms
                        .iter()
                        .filter_map(|a| match a {
                            LogicalAtom::SingleLevel { var, .. }
                            | LogicalAtom::Factor { var, .. } => Some(var.clone()),
                            LogicalAtom::Continuous { .. } => None,
                        })
                        .collect()
                });
                if has_single_atom(latoms) {
                    sigs_with_single.insert(sig);
                }
            }
        }
        let mut sig_buckets: HashMap<TermVarSignature, Vec<Vec<LogicalAtom>>> = HashMap::new();
        for latoms in &logical_terms {
            if latoms.len() > 1 {
                let sig = logical_term_sig(latoms);
                if sigs_with_single.contains(&sig)
                    && (has_single_atom(latoms) || has_explicit_base_factor(latoms))
                {
                    sig_buckets.entry(sig).or_default().push(latoms.clone());
                }
            }
        }
        let reorder_sigs: HashSet<TermVarSignature> = sig_buckets
            .iter()
            .filter(|(sig, v)| {
                v.len() >= 2
                    || logical_terms.iter().any(|lt| {
                        lt.len() > 1 && !has_single_atom(lt) && logical_term_sig(lt) == **sig
                    })
            })
            .map(|(sig, _)| sig.clone())
            .collect();
        if !reorder_sigs.is_empty() {
            for (sig, bucket) in &mut sig_buckets {
                if !reorder_sigs.contains(sig) {
                    continue;
                }
                // Collapse any `Factor` atom whose variable appears as a `SingleLevel` elsewhere
                // in this interaction signature to its own base level.
                let mut narrowed_vars_in_sig: HashSet<String> = HashSet::new();
                for latoms in bucket.iter() {
                    for atom in latoms {
                        if let LogicalAtom::SingleLevel { var, .. } = atom {
                            narrowed_vars_in_sig.insert(var.clone());
                        }
                    }
                }
                for latoms in bucket.iter_mut() {
                    for atom in latoms.iter_mut() {
                        if let LogicalAtom::Factor {
                            var,
                            base,
                            omitted_all,
                            ..
                        } = atom
                            && narrowed_vars_in_sig.contains(var.as_str())
                        {
                            let is_bn = *base == BaseSpec::None;
                            // Only `ib#.g` names a level. The others stand for level 0, which is
                            // an empty cell in most data (`2.g#i.h 3.g#1.h` has `2o.g#0o.h`).
                            let is_own_explicit = matches!(*base, BaseSpec::Level(_));
                            let b_lvl_opt = if is_own_explicit {
                                resolve_explicit_base(var, *base)
                            } else {
                                Some(0)
                            };
                            if let Some(b_lvl) = b_lvl_opt {
                                *atom = LogicalAtom::SingleLevel {
                                    var: var.clone(),
                                    level: b_lvl,
                                    base: is_own_explicit,
                                    base_none: is_bn,
                                    omitted: *omitted_all,
                                };
                            }
                        }
                    }
                }
                // Preserve the factor-variable ordering of the first term in the signature (e.g.,
                // `i.h#i.g` orders by `(h, g)`, NOT alphabetically `(g, h)`).
                let var_order = sig_first_order.get(sig).cloned().unwrap_or_default();
                let sort_key = |latoms: &[LogicalAtom]| -> Vec<(usize, i64, bool)> {
                    let mut ks: Vec<(usize, i64, bool)> = latoms
                        .iter()
                        .filter_map(|a| match a {
                            LogicalAtom::SingleLevel {
                                var, level, base, ..
                            } => {
                                let pos = var_order
                                    .iter()
                                    .position(|v| v == var)
                                    .unwrap_or(usize::MAX);
                                Some((pos, *level, !*base))
                            }
                            _ => None,
                        })
                        .collect();
                    ks.sort_by_key(|k| k.0);
                    ks
                };
                bucket.sort_by_key(|latoms| sort_key(latoms));
                // Deduplicate identical non-omitted interaction terms within the same signature
                // bucket (`1.g##c.z 2.g#c.z 1.g#c.z`, `ib2.g#ib1.h 2.g#i.h`, `2.g##i.h 2b.g#i.h`),
                // merging explicit `base` flags and non-default `Factor` bases into the survivor.
                bucket.dedup_by(|b, a| {
                    let any_omitted = |xs: &[LogicalAtom]| {
                        xs.iter().any(|x| match x {
                            LogicalAtom::SingleLevel { omitted, base, .. } => *omitted && !*base,
                            LogicalAtom::Continuous { omitted, .. } => *omitted,
                            LogicalAtom::Factor { omitted_all, .. } => *omitted_all,
                        })
                    };
                    if any_omitted(a) || any_omitted(b) {
                        return false;
                    }
                    let single_lvls = |xs: &[LogicalAtom]| -> Vec<(String, i64)> {
                        let mut v: Vec<(String, i64)> = xs
                            .iter()
                            .filter_map(|x| match x {
                                LogicalAtom::SingleLevel { var, level, .. } => {
                                    Some((var.clone(), *level))
                                }
                                _ => None,
                            })
                            .collect();
                        v.sort();
                        v
                    };
                    let factor_vars = |xs: &[LogicalAtom]| -> Vec<String> {
                        let mut v: Vec<String> = xs
                            .iter()
                            .filter_map(|x| match x {
                                LogicalAtom::Factor { var, .. } => Some(var.clone()),
                                _ => None,
                            })
                            .collect();
                        v.sort();
                        v
                    };
                    if single_lvls(a) == single_lvls(b) && factor_vars(a) == factor_vars(b) {
                        for ba in b.iter() {
                            match ba {
                                LogicalAtom::SingleLevel {
                                    var: bv,
                                    level: bl,
                                    base: bb,
                                    base_none: bbn,
                                    ..
                                } => {
                                    for aa in a.iter_mut() {
                                        if let LogicalAtom::SingleLevel {
                                            var: av,
                                            level: al,
                                            base: ab,
                                            base_none: abn,
                                            ..
                                        } = aa
                                            && av == bv
                                            && al == bl
                                        {
                                            // Black-box Stata 19.5: an explicit non-base selector
                                            // (`4.g4#1.h`, `2.g#i.h`) takes precedence over a
                                            // duplicate base-marked cell (`4b.g4#1b.h`,
                                            // `2b.g#i.h`).
                                            *ab &= *bb;
                                            *abn |= *bbn;
                                        }
                                    }
                                }
                                LogicalAtom::Factor {
                                    var: bv, base: bb, ..
                                } if *bb != BaseSpec::Default => {
                                    for aa in a.iter_mut() {
                                        if let LogicalAtom::Factor {
                                            var: av, base: ab, ..
                                        } = aa
                                            && av == bv
                                            && *ab == BaseSpec::Default
                                        {
                                            *ab = *bb;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        return true;
                    }
                    false
                });
            }
            let mut emitted_sigs: HashSet<TermVarSignature> = HashSet::new();
            let mut reordered: Vec<Vec<LogicalAtom>> = Vec::with_capacity(logical_terms.len());
            for latoms in logical_terms {
                if latoms.len() > 1 {
                    let sig = logical_term_sig(&latoms);
                    if reorder_sigs.contains(&sig) {
                        if emitted_sigs.insert(sig.clone())
                            && let Some(bucket) = sig_buckets.remove(&sig)
                        {
                            reordered.extend(bucket);
                        }
                        continue;
                    }
                }
                reordered.push(latoms);
            }
            logical_terms = reordered;
            mark_listed_base(&mut logical_terms, &based, default_base);
        }
    }

    let mut surviving_factor_explicit_base_levels: HashMap<String, i64> = HashMap::new();
    for latoms in &logical_terms {
        for atom in latoms {
            if let LogicalAtom::Factor { var, base, .. } = atom
                && !matches!(*base, BaseSpec::Default | BaseSpec::None)
                && let Some(b_lvl) = resolve_explicit_base(var, *base)
            {
                surviving_factor_explicit_base_levels.insert(var.clone(), b_lvl);
            }
        }
    }

    // Track distinct `SingleLevel` levels appearing within each multi-atom interaction signature so
    // `1.g 2.g x 1.g#c.x 2.g#c.x` recognizes `(g, x)` as a multi-level interaction (omitting
    // `1b.g#co.x` when `x` is also present, while `1b.g##c.x` and `1.g 2.g x 1.g#c.x` stay active).
    let mut interaction_sig_single_levels: HashMap<(TermVarSignature, String), BTreeSet<i64>> =
        HashMap::new();
    for latoms in &logical_terms {
        if latoms.len() > 1 {
            let sig = logical_term_sig(latoms);
            for atom in latoms {
                if let LogicalAtom::SingleLevel { var, level, .. } = atom {
                    interaction_sig_single_levels
                        .entry((sig.clone(), var.clone()))
                        .or_default()
                        .insert(*level);
                }
            }
        }
    }

    // Apply merged standalone factor main specs (`o2.g1 2.g1` -> `2o.g1`; `i.g1 o2.g1` -> merged),
    // and propagate explicit factor base specifications (`bn.`, `b3.`, etc.) bidirectionally.
    for latoms in &mut logical_terms {
        if latoms.len() == 1 {
            match &mut latoms[0] {
                LogicalAtom::Factor {
                    var,
                    base,
                    omitted_all,
                    omitted_levels,
                } => {
                    if let Some((mb, mo, ml)) = merged_factor_mains.get(var) {
                        *base = *mb;
                        *omitted_all = *mo;
                        *omitted_levels = ml.clone();
                    }
                    if *base == BaseSpec::Default
                        && let Some(&eb) = explicit_factor_bases.get(var)
                    {
                        *base = eb;
                    }
                    // Black-box Stata 19.5: a standalone full factor main effect (`i.g`, `ib1.g`)
                    // establishes its resolved base level for multi-level interactions such as
                    // `regress y ib1.g x 1.g#c.x 2.g#c.x` -> `1b.g#co.x`.
                    if !standalone_single_vars.contains(var) {
                        let effective_base = if *base == BaseSpec::Default {
                            resolve_fvset_base_spec(dataset, var)
                        } else {
                            *base
                        };
                        let mut levels = factor_levels.get(var).cloned().unwrap_or_default();
                        for &ol in omitted_levels.iter() {
                            if levels.binary_search(&ol).is_err() {
                                levels.push(ol);
                            }
                        }
                        if let BaseSpec::Level(lvl) = effective_base
                            && levels.binary_search(&lvl).is_err()
                        {
                            levels.push(lvl);
                        }
                        levels.sort_unstable();
                        levels.dedup();
                        let single_level = levels.len() == 1;
                        let chosen_base: Option<i64> = match effective_base {
                            BaseSpec::Default
                            | BaseSpec::First
                            | BaseSpec::Last
                            | BaseSpec::Freq
                                if single_level =>
                            {
                                None
                            }
                            BaseSpec::Default | BaseSpec::First => levels.first().copied(),
                            BaseSpec::Last => levels.last().copied(),
                            BaseSpec::Freq => factor_counts.get(var).and_then(|c| {
                                c.iter()
                                    .max_by(|(l1, c1), (l2, c2)| {
                                        c1.total_cmp(c2).then_with(|| l2.cmp(l1))
                                    })
                                    .map(|(&lvl, _)| lvl)
                            }),
                            BaseSpec::None => None,
                            BaseSpec::Level(lvl) => Some(lvl),
                        };
                        if let Some(b) = chosen_base {
                            standalone_base_levels.insert(var.clone(), b);
                        }
                    }
                }
                LogicalAtom::SingleLevel {
                    var,
                    level,
                    omitted,
                    ..
                } => {
                    if let Some((_, mo, ml)) = merged_factor_mains.get(var)
                        && (*mo || ml.contains(level))
                    {
                        *omitted = true;
                    }
                }
                LogicalAtom::Continuous { .. } => {}
            }
        } else {
            for atom in latoms.iter_mut() {
                if let LogicalAtom::Factor { var, base, .. } = atom
                    && *base == BaseSpec::Default
                {
                    if let Some(&eb) = explicit_factor_bases.get(var) {
                        *base = eb;
                    } else if let Some(&ib) = standalone_single_implicit_base.get(var) {
                        *base = BaseSpec::Level(ib);
                    }
                }
            }
        }
    }

    // Black-box Stata 19.5: when a factor variable appears with 2+ distinct levels across
    // `SingleLevel` and/or `LogicalAtom::Factor` terms and has NO base level anywhere in the model
    // (e.g. `2.g 1.g#c.z` -> `2bn.g 1.g#c.z`, `1.g i.g#i.h` -> `1bn.g 0o.g#0b.h ... 1bno.g#0b.h
    // 1bn.g#1.h ...`, `2.g i.g#i.h` -> `2bn.g ... 2bno.g#0b.h 2bn.g#1.h ...`), Stata attaches `bn.`
    // to the level of the first term referencing that variable (smallest level if that first term
    // is a multi-level bucket) across all occurrences of that level, and uses `BaseSpec::None` on
    // any default-base `LogicalAtom::Factor` of that variable.
    let mut single_level_bn_target: HashMap<String, i64> = HashMap::new();
    {
        let mut all_single_lvls: HashMap<String, BTreeSet<i64>> = HashMap::new();
        let mut first_single_lvl: HashMap<String, i64> = HashMap::new();
        let mut has_default_factor_atom: HashSet<String> = HashSet::new();
        let mut has_open_cell_and_base: HashMap<String, (bool, bool)> = HashMap::new();
        for latoms in &logical_terms {
            let sig_opt = if latoms.len() > 1 {
                Some(logical_term_sig(latoms))
            } else {
                None
            };
            for atom in latoms {
                match atom {
                    LogicalAtom::SingleLevel {
                        var, level, base, ..
                    } => {
                        let found = has_open_cell_and_base.entry(var.clone()).or_default();
                        found.0 |= *level == 0 && latoms.len() > 1;
                        found.1 |= *base;
                        all_single_lvls
                            .entry(var.clone())
                            .or_default()
                            .insert(*level);
                        first_single_lvl.entry(var.clone()).or_insert_with(|| {
                            if let Some(sig) = &sig_opt
                                && let Some(lvls) =
                                    interaction_sig_single_levels.get(&(sig.clone(), var.clone()))
                                && let Some(&min_l) = lvls.first()
                            {
                                min_l
                            } else {
                                *level
                            }
                        });
                    }
                    LogicalAtom::Factor { var, base, .. }
                        if latoms.len() > 1
                            && matches!(*base, BaseSpec::Default | BaseSpec::None)
                            && factor_levels.get(var).is_some_and(|lvls| lvls.len() >= 2) =>
                    {
                        has_default_factor_atom.insert(var.clone());
                        // Black-box StataNow/SE 19.5: when `i.g#...` precedes standalone `1.g`/`2.g`
                        // (including explicit `1bn.g`), the first occurrence of `g` is the `Factor`
                        // atom, so `bn.` attaches to its smallest level (`0bn.g`), whereas `1bn.g
                        // i.g#...` attaches `bn.` to `1` across both main and interaction terms.
                        if let Some(&min_l) = factor_levels.get(var).and_then(|v| v.first()) {
                            first_single_lvl.entry(var.clone()).or_insert(min_l);
                        }
                    }
                    _ => {}
                }
            }
        }
        for (var, lvls) in all_single_lvls {
            let has_non_none_explicit = explicit_factor_bases
                .get(&var)
                .is_some_and(|&spec| spec != BaseSpec::None);
            let multi_via_factor =
                has_default_factor_atom.contains(&var) && standalone_single_vars.contains(&var);
            if ((lvls.len() >= 2 && !has_default_factor_atom.contains(&var)) || multi_via_factor)
                && !standalone_base_levels.contains_key(&var)
                && !has_non_none_explicit
                && has_open_cell_and_base.get(&var) != Some(&(true, true))
                && let Some(&target_lvl) = first_single_lvl.get(&var)
            {
                single_level_bn_target.insert(var, target_lvl);
            }
        }
    }

    // Pre-collect active term signatures across the ENTIRE model so structural omission in
    // interactions (`i.z#c.x x` omitting `0b.z#co.x` regardless of order, `2.g1##i.g2` omitting
    // `2o.g1#1b.g2`, and `i.g#i.h 2b.g` omitting `0o.g#0b.h 1o.g#0b.h 2b.g#0b.h`) matches Stata
    // 19.5. Base-marked single levels (`2b.g`) still represent a main-effect term in the model.
    // Omitted terms and levels count: with `o.x`, `i.z#c.x` omits `0b.z#co.x` too.
    let skip_omitted = SKIP_OMITTED_TERMS.with(Cell::get);
    struct ActiveTermEntry {
        sig: TermVarSignature,
        omitted_levels_by_var: HashMap<String, BTreeSet<i64>>,
    }
    let mut all_term_sigs: Vec<ActiveTermEntry> = Vec::new();
    for latoms in &logical_terms {
        let term_all_omitted = !latoms.is_empty()
            && latoms.iter().all(|a| match a {
                LogicalAtom::Continuous { omitted, .. } => *omitted,
                // A lone `3o.g` is still a main effect of `g`.
                LogicalAtom::SingleLevel { omitted, base, .. } => {
                    *omitted && !*base && latoms.len() > 1
                }
                LogicalAtom::Factor { omitted_all, .. } => *omitted_all,
            });
        if skip_omitted && term_all_omitted {
            continue;
        }
        // Skip standalone factors that were narrowed by a standalone SingleLevel (`1.z i.z`).
        if latoms.len() == 1
            && let LogicalAtom::Factor { var, .. } = &latoms[0]
            && standalone_single_vars.contains(var)
        {
            continue;
        }
        let mut omitted_levels_by_var: HashMap<String, BTreeSet<i64>> = HashMap::new();
        for atom in latoms {
            if let LogicalAtom::Factor {
                var,
                omitted_levels,
                ..
            } = atom
                && skip_omitted
                && !omitted_levels.is_empty()
            {
                omitted_levels_by_var
                    .entry(var.clone())
                    .or_default()
                    .extend(omitted_levels.iter().copied());
            }
        }
        all_term_sigs.push(ActiveTermEntry {
            sig: logical_term_sig(latoms),
            omitted_levels_by_var,
        });
    }

    // 3. Expand each term into columns with exact Stata ordering, base/empty/structural-omit
    //    marking, and duplicate handling.
    let mut columns: Vec<FittedColumnSpec> = Vec::new();
    let mut full_columns: Vec<DesignColumnView<'a>> = Vec::new();
    let mut seen_factor_mains: HashSet<String> = HashSet::new();
    let mut seen_interaction_sigs: HashSet<TermVarSignature> = HashSet::new();
    let mut seen_col_keys: HashSet<ColumnIdentityKey> = HashSet::new();
    let mut seen_base_keys: HashSet<ColumnIdentityKey> = HashSet::new();
    // The columns of every interaction with listed levels.
    let mut listed: Vec<(TermVarSignature, std::ops::Range<usize>)> = Vec::new();

    for latoms in &logical_terms {
        // Deduplicate repeated standalone factor main effects (`i.g i.g`, `o2.g i.g`, `1.z i.z`).
        if latoms.len() == 1 {
            match &latoms[0] {
                LogicalAtom::Factor { var, .. } => {
                    if standalone_single_vars.contains(var)
                        || !seen_factor_mains.insert(var.clone())
                    {
                        continue;
                    }
                }
                LogicalAtom::SingleLevel { var, .. } => {
                    seen_factor_mains.insert(var.clone());
                }
                LogicalAtom::Continuous { .. } => {}
            }
        } else {
            let sig = logical_term_sig(latoms);
            let has_single = latoms
                .iter()
                .any(|a| matches!(a, LogicalAtom::SingleLevel { .. }));
            // A full interaction is narrowed away if a SingleLevel interaction of the exact same
            // signature is also present (`i.g1#c.x1 2o.g1#co.x1` -> `2o.g1#co.x1`).
            if !has_single && narrowed_interaction_sigs.contains(&sig) {
                continue;
            }
            // Deduplicate identical interaction terms across tokens (`c.x1#c.x2 c.x2#c.x1`,
            // `i.g1#i.g2 i.g2#i.g1`, `c.x1#i.g1 i.g1#c.x1`).
            if !has_single && !seen_interaction_sigs.insert(sig) {
                continue;
            }
        }

        // Build signature for this term to check structural collinearity against lower-order terms.
        let term_sig = logical_term_sig(latoms);
        let term_factor_vars = &term_sig.factor_vars;
        let term_cont_vars = &term_sig.cont_vars;

        // Build per-atom choice lists for Cartesian product expansion (factor-before-continuous).
        let mut atom_choices: Vec<Vec<AtomChoice>> = Vec::with_capacity(latoms.len());
        for atom in latoms {
            match atom {
                LogicalAtom::Continuous { var, omitted } => {
                    atom_choices.push(vec![AtomChoice::Continuous {
                        var: var.clone(),
                        explicit_omitted: *omitted,
                    }]);
                }
                LogicalAtom::SingleLevel {
                    var,
                    level,
                    base,
                    base_none,
                    omitted,
                } => {
                    // Black-box Stata 19.5: standalone `1b.g1` is base-omitted (`1b.g1`), whereas
                    // inside `#` (`1b.g1#c.x1`, `c.x1#1b.g1`, `1b.g1#i.g2`) a single-level
                    // selector is NOT base-omitted and keeps `b.` only when a standalone `1b.g1`
                    // base also appears (`1b.g1##c.x1` -> `1b.g1#c.x1`, active).
                    let in_interaction = latoms.len() > 1;
                    let (tag, is_base, explicit_omitted) = if in_interaction {
                        let sig = logical_term_sig(latoms);
                        let sig_lvls = interaction_sig_single_levels.get(&(sig, var.clone()));
                        let multi_in_sig = sig_lvls.is_some_and(|s| s.len() >= 2);
                        let has_standalone_base = standalone_base_levels.get(var) == Some(level);
                        let has_explicit_base = explicit_factor_bases
                            .get(var)
                            .and_then(|&spec| resolve_explicit_base(var, spec))
                            == Some(*level);
                        let has_factor_explicit_base =
                            surviving_factor_explicit_base_levels.get(var) == Some(level)
                                || (*base && factor_explicit_base_levels.get(var) == Some(level));
                        let has_factor_atom_in_term = latoms
                            .iter()
                            .any(|a| matches!(a, LogicalAtom::Factor { .. }));
                        let all_factors_explicit_base = latoms
                            .iter()
                            .filter(|a| !matches!(a, LogicalAtom::Continuous { .. }))
                            .all(|a| match a {
                                LogicalAtom::SingleLevel {
                                    var: av,
                                    level: al,
                                    base: ab,
                                    ..
                                } => *ab && factor_explicit_base_levels.get(av) == Some(al),
                                LogicalAtom::Factor { var: av, .. } => {
                                    factor_explicit_base_levels.contains_key(av)
                                }
                                LogicalAtom::Continuous { .. } => true,
                            });
                        let is_lone_standalone_base = has_standalone_base
                            && !merged_factor_mains.contains_key(var)
                            && standalone_single_levels
                                .get(var)
                                .is_some_and(|s| s.len() == 1);
                        if has_standalone_base
                            || has_factor_explicit_base
                            || (multi_in_sig && has_explicit_base)
                        {
                            let mark_is_base = multi_in_sig
                                || all_factors_explicit_base
                                || (has_factor_atom_in_term
                                    && has_standalone_base
                                    && caller == Caller::Regress
                                    && settled.from_double.contains(var))
                                || (is_lone_standalone_base
                                    && has_factor_atom_in_term
                                    && has_factor_explicit_base);
                            (LevelTag::Base, mark_is_base, *omitted)
                        } else if *base && multi_in_sig {
                            // Explicit `1b.g4#c.z` in a multi-level interaction keeps its `b.`
                            // label and structural base status (`1b.g4#c.z` stays active when `z`
                            // is absent, and becomes `1b.g4#co.x` when `x` is present), unless
                            // the whole cell is typed as omitted (`1b.g4#co.z`).
                            (LevelTag::Base, true, *omitted)
                        } else if let Some(&bn_lvl) = single_level_bn_target.get(var) {
                            (
                                if *level == bn_lvl {
                                    LevelTag::BaseNone
                                } else {
                                    LevelTag::Normal
                                },
                                false,
                                *omitted,
                            )
                        } else if *base_none {
                            (LevelTag::BaseNone, false, *omitted)
                        } else if *omitted
                            && (!*base
                                || latoms.iter().all(|a| match a {
                                    LogicalAtom::SingleLevel {
                                        omitted: ao,
                                        base: ab,
                                        ..
                                    } => *ao || *ab,
                                    LogicalAtom::Continuous { omitted: ao, .. } => *ao,
                                    LogicalAtom::Factor { .. } => false,
                                }))
                        {
                            (LevelTag::Omitted, false, true)
                        } else {
                            (LevelTag::Normal, false, false)
                        }
                    } else {
                        let is_standalone_base = standalone_base_levels.get(var) == Some(level);
                        if *base || is_standalone_base {
                            (LevelTag::Base, true, true)
                        } else if let Some(&bn_lvl) = single_level_bn_target.get(var) {
                            (
                                if *level == bn_lvl {
                                    LevelTag::BaseNone
                                } else {
                                    LevelTag::Normal
                                },
                                false,
                                *omitted,
                            )
                        } else if *base_none {
                            (LevelTag::BaseNone, false, *omitted)
                        } else if *omitted {
                            (LevelTag::Omitted, false, true)
                        } else {
                            (LevelTag::Normal, false, false)
                        }
                    };
                    atom_choices.push(vec![AtomChoice::FactorLevel {
                        var: var.clone(),
                        level: *level,
                        tag,
                        is_base,
                        explicit_omitted,
                    }]);
                }
                LogicalAtom::Factor {
                    var,
                    base,
                    omitted_all,
                    omitted_levels,
                } => {
                    let observed = factor_levels.get(var).cloned().unwrap_or_default();
                    let counts = factor_counts.get(var);
                    let bn_override = if matches!(*base, BaseSpec::Default | BaseSpec::None) {
                        single_level_bn_target.get(var).copied()
                    } else {
                        None
                    };
                    let effective_base = if bn_override.is_some() {
                        BaseSpec::None
                    } else if *base == BaseSpec::Default {
                        resolve_fvset_base_spec(dataset, var)
                    } else {
                        *base
                    };
                    let mut levels = observed.clone();
                    for &ol in omitted_levels {
                        if levels.binary_search(&ol).is_err() {
                            levels.push(ol);
                        }
                    }
                    if let BaseSpec::Level(lvl) = effective_base
                        && levels.binary_search(&lvl).is_err()
                        && !(latoms.len() > 1 && settled.without_cells.contains(var))
                    {
                        levels.push(lvl);
                    }
                    levels.sort_unstable();
                    levels.dedup();
                    // Black-box Stata 19.5: a factor with a single level (after adding any
                    // explicit `ib#.` / `o#.` levels) gets no automatic base and no `bn` marker.
                    let single_level = levels.len() == 1;
                    let chosen_base: Option<i64> = match effective_base {
                        BaseSpec::Default | BaseSpec::First | BaseSpec::Last | BaseSpec::Freq
                            if single_level =>
                        {
                            None
                        }
                        BaseSpec::Default | BaseSpec::First => levels.first().copied(),
                        BaseSpec::Last => levels.last().copied(),
                        BaseSpec::Freq => counts.and_then(|c| {
                            c.iter()
                                .max_by(|(l1, c1), (l2, c2)| {
                                    c1.total_cmp(c2).then_with(|| l2.cmp(l1))
                                })
                                .map(|(&lvl, _)| lvl)
                        }),
                        BaseSpec::None => None,
                        BaseSpec::Level(lvl) => Some(lvl),
                    };
                    let bn_marker_level = bn_override.or_else(|| levels.first().copied());
                    let choices = levels
                        .into_iter()
                        .map(|lvl| {
                            let is_base = chosen_base == Some(lvl);
                            let level_omitted = *omitted_all || omitted_levels.contains(&lvl);
                            let tag = if is_base {
                                LevelTag::Base
                            } else if effective_base == BaseSpec::None
                                && bn_marker_level == Some(lvl)
                                && !single_level
                            {
                                LevelTag::BaseNone
                            } else if level_omitted {
                                LevelTag::Omitted
                            } else {
                                LevelTag::Normal
                            };
                            AtomChoice::FactorLevel {
                                var: var.clone(),
                                level: lvl,
                                tag,
                                is_base,
                                explicit_omitted: level_omitted,
                            }
                        })
                        .collect();
                    atom_choices.push(choices);
                }
            }
        }

        let first_column = columns.len();
        // Cartesian product across all atoms in this term.
        let mut combos: Vec<Vec<AtomChoice>> = vec![Vec::new()];
        for choices in &atom_choices {
            let mut next = Vec::with_capacity(combos.len() * choices.len());
            for prefix in &combos {
                for ch in choices {
                    let mut row = prefix.clone();
                    row.push(ch.clone());
                    next.push(row);
                }
            }
            combos = next;
        }
        let cell_rows = (!term_factor_vars.is_empty()
            && !combos.is_empty()
            && (combos.len() >= MIN_LISTED_CELLS || n_rows >= MIN_LISTED_ROWS))
            .then(|| {
                let cells = cell_of_rows(&atom_choices, &factor_int_cache, n_rows);
                let conts: Vec<&[f64]> = atom_choices
                    .iter()
                    .filter_map(|choices| match choices.first() {
                        Some(AtomChoice::Continuous { var, .. }) => Some(cont_cache[var].as_ref()),
                        _ => None,
                    })
                    .collect();
                let product = |row: usize| conts.iter().fold(1.0, |prod, c| prod * c[row]);
                let value = (!conts.is_empty()).then_some(&product as &dyn Fn(usize) -> f64);
                Arc::new(CellRows::new(&cells, combos.len(), value))
            });

        for (cell, combo) in combos.into_iter().enumerate() {
            // Check cell non-empty count and compute raw values for all kept rows.
            let mut factor_count = 0usize;
            let mut cont_count = 0usize;
            let mut all_factors_base = true;
            // Black-box Stata 19.5: an interaction cell is explicitly omitted iff EVERY atom in
            // the cell is marked omitted (`o2.g1#co.x1` omits only `2o.g1#co.x1`; `o2.g1#c.x1`,
            // `co.x1#i.g1`, `2o.g1#c.x1`, `co.x1#c.x2` remain active).
            let mut all_explicit_omitted = !combo.is_empty();
            let mut nonbase_factor_vars: BTreeSet<String> = BTreeSet::new();
            let mut col_key_factors: BTreeMap<String, i64> = BTreeMap::new();
            let mut col_key_conts: BTreeMap<String, usize> = BTreeMap::new();
            let mut contradictory_same_var_levels = false;

            for ch in &combo {
                match ch {
                    AtomChoice::Continuous {
                        var,
                        explicit_omitted,
                    } => {
                        cont_count += 1;
                        all_explicit_omitted &= *explicit_omitted;
                        *col_key_conts.entry(var.clone()).or_insert(0) += 1;
                    }
                    AtomChoice::FactorLevel {
                        var,
                        level,
                        is_base,
                        explicit_omitted,
                        ..
                    } => {
                        factor_count += 1;
                        all_explicit_omitted &= *explicit_omitted;
                        if !*is_base {
                            all_factors_base = false;
                            nonbase_factor_vars.insert(var.clone());
                        }
                        if let Some(&prev) = col_key_factors.get(var)
                            && prev != *level
                        {
                            contradictory_same_var_levels = true;
                        }
                        col_key_factors.insert(var.clone(), *level);
                    }
                }
            }

            // Count matching observations for factor cells — hoist `cont_cache`/`factor_int_cache`
            // slice lookups out of the `0..n_rows` loop to eliminate per-row string hashing.
            let mut cell_nonempty = !contradictory_same_var_levels;
            let mut values = if !cell_nonempty {
                DesignColumnView::Zero
            } else if factor_count == 0 && combo.len() == 1 {
                let AtomChoice::Continuous { var, .. } = &combo[0] else {
                    unreachable!()
                };
                DesignColumnView::from_cow(cont_cache[var].clone())
            } else if let Some(cell_rows) = &cell_rows {
                cell_nonempty = cell_rows.count(cell) > 0;
                DesignColumnView::Cell(CellColumn::new(cell_rows.clone(), cell))
            } else {
                let mut cont_slices: Vec<&[f64]> = Vec::with_capacity(cont_count);
                let mut factor_slices: Vec<(&[i64], i64)> = Vec::with_capacity(factor_count);
                for ch in &combo {
                    match ch {
                        AtomChoice::Continuous { var, .. } => {
                            cont_slices.push(cont_cache[var].as_ref());
                        }
                        AtomChoice::FactorLevel { var, level, .. } => {
                            factor_slices.push((factor_int_cache[var].as_slice(), *level));
                        }
                    }
                }
                let mut vals = vec![0.0f64; n_rows];
                let mut matched_rows = 0usize;
                if cont_slices.is_empty() && factor_slices.len() == 1 {
                    let (fslice, target) = factor_slices[0];
                    for (dst, &fv) in vals.iter_mut().zip(fslice.iter()) {
                        if fv == target {
                            *dst = 1.0;
                            matched_rows += 1;
                        }
                    }
                } else {
                    for (row_idx, dst) in vals.iter_mut().enumerate() {
                        let mut ok = true;
                        for &(fslice, target) in &factor_slices {
                            if fslice[row_idx] != target {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let mut prod = 1.0f64;
                            for cslice in &cont_slices {
                                prod *= cslice[row_idx];
                            }
                            matched_rows += 1;
                            *dst = prod;
                        }
                    }
                }
                if factor_count > 0 && matched_rows == 0 {
                    cell_nonempty = false;
                }
                DesignColumnView::Owned(vals)
            };

            // Determine base, structural omission, empty cell, and duplicate status.
            let is_base_cell = factor_count > 0 && cont_count == 0 && all_factors_base;
            let is_empty = factor_count > 0 && !cell_nonempty;

            // Structural omission by any lower-order term in the model (e.g. `x` alongside
            // `i.g#c.x` omits `1b.g#co.x` whether `x` comes before or after, `i.g` / `1.g` /
            // `1.g 2.g` alongside `i.g#i.h` or `2.g#i.h` omits ALL `*.g#0b.h` cells because
            // the lower-order `{g}` term is a strict subset of `{g, h}` and `h` is at its base):
            let structurally_omitted = if factor_count > 0 && !is_base_cell {
                all_term_sigs.iter().any(|other| {
                    other.sig.cont_vars == *term_cont_vars
                        && other.sig.factor_vars.len() < term_factor_vars.len()
                        && other.sig.factor_vars.is_subset(term_factor_vars)
                        && nonbase_factor_vars.is_subset(&other.sig.factor_vars)
                        && nonbase_factor_vars.iter().all(|v| {
                            other
                                .omitted_levels_by_var
                                .get(v)
                                .is_none_or(|omits| !omits.contains(&col_key_factors[v]))
                        })
                })
            } else {
                false
            };

            let col_key = ColumnIdentityKey {
                factor_levels: col_key_factors,
                cont_vars: col_key_conts,
            };
            // Deduplicate repeated standalone base indicators (e.g. `1b.g 2.g 1.g` or `1.g 1b.g 2.g`
            // -> single `1b.g 2.g`, matching Stata 19.5).
            if is_base_cell && !seen_base_keys.insert(col_key.clone()) {
                continue;
            }
            // Explicitly omitted terms (e.g. `o.x`) do NOT claim the key, so `o.x x` keeps `x`!
            let is_duplicate =
                if !is_base_cell && !is_empty && !structurally_omitted && !all_explicit_omitted {
                    !seen_col_keys.insert(col_key)
                } else {
                    false
                };

            let is_omitted = is_base_cell
                || is_empty
                || structurally_omitted
                || is_duplicate
                || all_explicit_omitted;

            if is_omitted {
                values = DesignColumnView::Zero;
            }

            let components: Vec<FittedComponent> = combo
                .into_iter()
                .map(|ch| match ch {
                    AtomChoice::Continuous { var, .. } => FittedComponent::Continuous {
                        var,
                        omitted_tag: is_omitted,
                    },
                    AtomChoice::FactorLevel {
                        var,
                        level,
                        mut tag,
                        ..
                    } => {
                        if is_omitted {
                            if tag == LevelTag::Normal {
                                tag = LevelTag::Omitted;
                            }
                        } else if tag == LevelTag::Omitted {
                            tag = LevelTag::Normal;
                        }
                        FittedComponent::FactorLevel { var, level, tag }
                    }
                })
                .collect();

            let stripe_term = FittedColumnSpec::format_stripe_term(&components, is_omitted);
            columns.push(FittedColumnSpec {
                stripe: (equation.to_string(), stripe_term),
                components,
                is_base: is_base_cell,
                is_empty,
                is_duplicate,
                is_omitted,
                drops_predicted_obs: false,
                perfect_pred_kept_value: 0.0,
            });
            full_columns.push(values);
        }
        let lists = |a: &LogicalAtom| matches!(a, LogicalAtom::SingleLevel { .. });
        if latoms.len() > 1 && latoms.iter().any(lists) {
            listed.push((term_sig, first_column..columns.len()));
        }
    }
    sort_listed_cells(&mut columns, &mut full_columns, &listed);

    // 4. Append `_cons` column if requested.
    if include_constant {
        columns.push(FittedColumnSpec {
            stripe: (equation.to_string(), "_cons".to_string()),
            components: vec![FittedComponent::Constant],
            is_base: false,
            is_empty: false,
            is_duplicate: false,
            is_omitted: false,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        });
        full_columns.push(DesignColumnView::Constant);
    }

    Ok(BorrowedDesignMatrix {
        spec: FittedDesignSpec {
            equation: equation.to_string(),
            columns,
            factor_levels: observed_levels,
            include_constant,
            aliases: None,
            alias_snapshot: None,
        },
        n_rows,
        full_columns,
    })
}

/// Borrow `&[f64]` directly from a missing-free `ColumnData::Double` when `all_rows == true` or
/// when `kept_rows` is a contiguous ascending slice (such as a `by:` group), falling back to
/// [`extract_finite_column`] otherwise.
pub(crate) fn borrow_finite_column<'a>(
    col: &'a ColumnData,
    kept_rows: &[usize],
    all_rows: bool,
    var_name: &str,
) -> Result<Cow<'a, [f64]>, SessionError> {
    if let Some(slice) = col.as_finite_f64_slice() {
        if all_rows {
            return Ok(Cow::Borrowed(slice));
        }
        if kept_rows.is_empty() {
            return Ok(Cow::Borrowed(&[]));
        }
        let start = kept_rows[0];
        let end = start.saturating_add(kept_rows.len());
        if end <= slice.len()
            && kept_rows[kept_rows.len() - 1] + 1 == end
            && kept_rows.iter().enumerate().all(|(i, &r)| r == start + i)
        {
            return Ok(Cow::Borrowed(&slice[start..end]));
        }
    }
    extract_finite_column(col, kept_rows, all_rows, var_name).map(Cow::Owned)
}

/// Extract finite `f64` values for `kept_rows` with a single outer `ColumnData` dispatch.
pub(crate) fn extract_finite_column(
    col: &ColumnData,
    kept_rows: &[usize],
    all_rows: bool,
    var_name: &str,
) -> Result<Vec<f64>, SessionError> {
    let err = || {
        SessionError::runtime(
            198,
            format!("missing value encountered in variable {var_name} inside kept sample"),
        )
    };
    if all_rows && let Some(slice) = col.as_finite_f64_slice() {
        return Ok(slice.to_vec());
    }
    let mut vals = Vec::with_capacity(kept_rows.len());
    macro_rules! extract_typed {
        ($slice:expr) => {
            if all_rows {
                for &cell in $slice.iter() {
                    let Some(f) = cell.finite_f64() else {
                        return Err(err());
                    };
                    vals.push(f);
                }
            } else {
                for &orig_row in kept_rows {
                    let Some(f) = $slice.get(orig_row).and_then(|c| c.finite_f64()) else {
                        return Err(err());
                    };
                    vals.push(f);
                }
            }
        };
    }
    match col {
        ColumnData::Double(v) => extract_typed!(v),
        ColumnData::Float(v) => extract_typed!(v),
        ColumnData::Long(v) => extract_typed!(v),
        ColumnData::Int(v) => extract_typed!(v),
        ColumnData::Byte(v) => extract_typed!(v),
        ColumnData::Str(_) | ColumnData::StrL(_) => return Err(err()),
    }
    Ok(vals)
}

#[derive(Debug, Clone)]
enum LogicalAtom {
    Continuous {
        var: String,
        omitted: bool,
    },
    Factor {
        var: String,
        base: BaseSpec,
        omitted_all: bool,
        omitted_levels: BTreeSet<i64>,
    },
    SingleLevel {
        var: String,
        level: i64,
        base: bool,
        base_none: bool,
        omitted: bool,
    },
}

/// Black-box Stata 19.5: the cells of adjacent terms of one interaction come in ascending order of
/// their levels (`i.d#0.g i.d#1.g` is `0.d#0.g 0.d#1.g 1.d#0.g 1.d#1.g`).
fn sort_listed_cells(
    columns: &mut Vec<FittedColumnSpec>,
    values: &mut Vec<DesignColumnView<'_>>,
    terms: &[(TermVarSignature, std::ops::Range<usize>)],
) {
    let level_of = |column: &FittedColumnSpec, name: &str| {
        column.components.iter().find_map(|part| match part {
            FittedComponent::FactorLevel { var, level, .. } if var == name => Some(*level),
            _ => None,
        })
    };
    for run in terms.chunk_by(|a, b| a.0 == b.0 && a.1.end == b.1.start) {
        let cells = run[0].1.start..run[run.len() - 1].1.end;
        if run.len() < 2 || cells.is_empty() {
            continue;
        }
        let vars: Vec<String> = (columns[cells.start].components.iter())
            .filter_map(|part| match part {
                FittedComponent::FactorLevel { var, .. } => Some(var.clone()),
                _ => None,
            })
            .collect();
        let mut sorted: Vec<_> = columns
            .drain(cells.clone())
            .zip(values.drain(cells.clone()))
            .collect();
        sorted.sort_by_cached_key(|(column, _)| -> Vec<Option<i64>> {
            vars.iter().map(|var| level_of(column, var)).collect()
        });
        let (specs, views): (Vec<_>, Vec<_>) = sorted.into_iter().unzip();
        columns.splice(cells.start..cells.start, specs);
        values.splice(cells.start..cells.start, views);
    }
}

type LogicalTerms = Vec<Vec<LogicalAtom>>;

/// Omitted levels beside listed ones, as black-box Stata 19.5 reads them: `o3.g` is the level `3o.g`
/// when the same term lists levels of `g` (`2.g#c.x o3.g#c.x`). Of a cell typed plain and omitted
/// the first counts in an interaction, and the omitted one outside (`2.g 2o.g` is `2o.g`); the marks
/// `b` and `bn` of either stay. Also returns the full factors whose explicit base (`ib2o3.g`) still
/// holds for the variable.
fn merge_omitted_levels(
    terms: LogicalTerms,
    sample_base: impl Fn(&str, BaseSpec) -> Option<i64>,
    base_among: impl Fn(&str, BaseSpec, &BTreeSet<i64>) -> Option<i64>,
) -> Result<(LogicalTerms, LogicalTerms), SessionError> {
    let is_omitted = |latoms: &[LogicalAtom]| {
        latoms.iter().any(|atom| match atom {
            LogicalAtom::SingleLevel { omitted, base, .. } => *omitted && !*base,
            LogicalAtom::Factor { omitted_levels, .. } => !omitted_levels.is_empty(),
            LogicalAtom::Continuous { omitted, .. } => *omitted,
        })
    };
    if !terms.iter().any(|latoms| is_omitted(latoms)) {
        return Ok((terms, Vec::new()));
    }
    let level_of = |atom: &LogicalAtom| match atom {
        LogicalAtom::SingleLevel { var, level, .. } => Some((var.clone(), *level)),
        _ => None,
    };
    let mut listed: HashMap<(String, TermVarSignature), BTreeSet<i64>> = HashMap::new();
    for latoms in &terms {
        for (var, level) in latoms.iter().filter_map(level_of) {
            let key = (var, logical_term_sig(latoms));
            listed.entry(key).or_default().insert(level);
        }
    }
    let mut bases: BTreeMap<String, BaseSpec> = BTreeMap::new();
    for latoms in &terms {
        let is_partly = |atom: &&LogicalAtom| {
            matches!(atom, LogicalAtom::Factor { var, omitted_levels, .. }
            if !omitted_levels.is_empty() && listed.contains_key(&(var.clone(), logical_term_sig(latoms))))
        };
        for atom in latoms.iter().filter(is_partly) {
            if let LogicalAtom::Factor { var, .. } = atom {
                bases.insert(var.clone(), BaseSpec::Default);
            }
        }
    }
    // The explicit base of such a variable is the same everywhere, `2b.g` and `2bn.g` included.
    for atom in terms.iter().flatten() {
        let (var, spec) = match atom {
            LogicalAtom::Factor { var, base, .. } => (var, *base),
            LogicalAtom::SingleLevel {
                var,
                base_none: true,
                ..
            } => (var, BaseSpec::None),
            LogicalAtom::SingleLevel {
                var,
                level,
                base: true,
                ..
            } => (var, BaseSpec::Level(*level)),
            _ => continue,
        };
        if let Some(earlier) = bases.get_mut(var)
            && spec != BaseSpec::Default
        {
            if *earlier != BaseSpec::Default && *earlier != spec {
                return Err(SessionError::syntax(format!(
                    "conflicting base levels specified for factor variable {var}"
                )));
            }
            *earlier = spec;
        }
    }
    bases.retain(|_, spec| *spec != BaseSpec::Default);
    let mut seen: HashMap<(TermVarSignature, Vec<(String, i64)>), usize> = HashMap::new();
    let mut out: Vec<Vec<LogicalAtom>> = Vec::with_capacity(terms.len());
    for latoms in terms {
        let sig = logical_term_sig(&latoms);
        let alone = latoms.len() == 1;
        // `ib2o3.g#1.h` lists its base too, and so does `ib2o3.g` before the levels of `g`.
        let factors = latoms
            .iter()
            .filter(|atom| !matches!(atom, LogicalAtom::Continuous { .. }));
        let with_base = match latoms.iter().filter_map(level_of).count() {
            0 => alone && !seen.keys().any(|(other, _)| *other == sig),
            levels => levels + 1 == factors.count(),
        };
        let mut cells: Vec<Vec<LogicalAtom>> = vec![Vec::new()];
        for atom in latoms {
            let mut atoms = vec![atom];
            if let LogicalAtom::Factor {
                var,
                base,
                omitted_levels,
                ..
            } = &atoms[0]
                && !omitted_levels.is_empty()
                && let key = (var.clone(), sig.clone())
                && let Some(levels) = listed.get_mut(&key)
            {
                let mut own = omitted_levels.clone();
                if let BaseSpec::Level(level) = *base
                    && with_base
                {
                    own.insert(level);
                }
                levels.extend(&own);
                let level = |&level: &i64| LogicalAtom::SingleLevel {
                    var: var.clone(),
                    level,
                    base: false,
                    base_none: false,
                    omitted: true,
                };
                atoms = own.iter().map(level).collect();
            }
            check_crossing(cells.len(), atoms.len())?;
            let with = |cell: &[LogicalAtom], atom| [cell, std::slice::from_ref(atom)].concat();
            cells = (cells.iter())
                .flat_map(|cell| atoms.iter().map(|atom| with(cell, atom)))
                .collect();
        }
        for cell in cells {
            let mut levels: Vec<_> = cell.iter().filter_map(level_of).collect();
            levels.sort();
            let is_special = |atom: &LogicalAtom| {
                matches!(atom, LogicalAtom::Factor { base, omitted_levels, .. }
                    if *base != BaseSpec::Default || !omitted_levels.is_empty())
            };
            if !levels.is_empty() && !cell.iter().any(is_special) {
                let at = *seen.entry((sig.clone(), levels)).or_insert(out.len());
                if at < out.len() && (is_omitted(&cell) || is_omitted(&out[at])) {
                    merge_level_marks(&mut out[at], &cell)?;
                    continue;
                }
            }
            out.push(cell);
        }
    }
    let mut based = Vec::with_capacity(bases.len());
    for (name, spec) in bases {
        let level_in = |cell: &Vec<LogicalAtom>| {
            let mut levels = cell.iter().filter_map(level_of);
            levels.find_map(|(var, level)| (var == name).then_some(level))
        };
        let is_full =
            |atom: &LogicalAtom| matches!(atom, LogicalAtom::Factor { var, .. } if *var == name);
        // The main effect decides if it lists levels, and else the sample.
        let main: BTreeSet<i64> = (out.iter().filter(|cell| cell.len() == 1))
            .filter_map(level_in)
            .collect();
        let level =
            if main.is_empty() || out.iter().any(|cell| cell.len() == 1 && is_full(&cell[0])) {
                sample_base(&name, spec)
            } else if main.len() == 1
                && matches!(spec, BaseSpec::First | BaseSpec::Last | BaseSpec::Freq)
            {
                continue;
            } else {
                base_among(&name, spec, &main)
            };
        // The main effect shows the base if it lists it, and an interaction only beside other levels.
        // Otherwise the first level of the first term is marked `bn`.
        let shows = |((var, sig), levels): (&(String, TermVarSignature), &BTreeSet<i64>)| {
            let is_main = sig.factor_vars.len() == 1 && sig.cont_vars.is_empty();
            let is_listed = level.is_some_and(|level| levels.contains(&level));
            *var == name && is_listed && (is_main || levels.len() > 1)
        };
        let unlisted = spec != BaseSpec::None
            && !out.iter().flatten().any(is_full)
            && !listed.iter().any(shows);
        let first = (out.iter().find(|cell| level_in(cell).is_some())).and_then(|cell| {
            listed
                .get(&(name.clone(), logical_term_sig(cell)))?
                .first()
                .copied()
        });
        let several = out
            .iter()
            .filter_map(level_in)
            .any(|own| Some(own) != first);
        for cell in &mut out {
            let alone = cell.len() == 1;
            for atom in cell {
                if let LogicalAtom::SingleLevel {
                    var,
                    level: own,
                    base,
                    base_none,
                    omitted,
                } = atom
                    && *var == name
                {
                    if unlisted {
                        *base_none |= several && first == Some(*own);
                    } else if level == Some(*own) {
                        *base = true;
                        *omitted |= alone;
                    }
                }
            }
        }
        if unlisted {
            continue;
        }
        based.push(vec![LogicalAtom::Factor {
            var: name,
            base: level.map_or(spec, BaseSpec::Level),
            omitted_all: false,
            omitted_levels: BTreeSet::new(),
        }]);
    }
    Ok((out, based))
}

/// Give a cell the `b` and `bn` marks of its repetition, and omit it if it is a lone level.
fn merge_level_marks(cell: &mut [LogicalAtom], other: &[LogicalAtom]) -> Result<(), SessionError> {
    let alone = cell.len() == 1;
    for atom in cell {
        let LogicalAtom::SingleLevel {
            var,
            base,
            base_none,
            omitted,
            ..
        } = atom
        else {
            continue;
        };
        for repeated in other {
            if let LogicalAtom::SingleLevel {
                var: name,
                base: also_base,
                base_none: also_none,
                ..
            } = repeated
                && name == var
            {
                *base |= *also_base;
                *base_none |= *also_none;
            }
        }
        *omitted |= *base || alone;
        if *base && *base_none {
            return Err(SessionError::runtime(
                198,
                format!("conflicting base levels specified for factor variable {var}"),
            ));
        }
    }
    Ok(())
}

/// Black-box Stata 19.5: when an interaction lists two or more levels of a variable that has no
/// term of its own, and the default base is among them, that level is the base everywhere
/// (`1.g#i.h 2.g#i.h` is `1b.g#i.h 2.g#i.h`).
fn mark_listed_base(
    terms: &mut [Vec<LogicalAtom>],
    based: &[Vec<LogicalAtom>],
    default_base: impl Fn(&str) -> Option<i64>,
) {
    let mut listed: HashMap<(String, TermVarSignature), BTreeSet<i64>> = HashMap::new();
    let mut settled: HashSet<String> = HashSet::new();
    for latoms in terms.iter().chain(based) {
        for atom in latoms {
            match atom {
                LogicalAtom::SingleLevel {
                    var,
                    level,
                    base: false,
                    base_none: false,
                    ..
                } if latoms.len() > 1 => {
                    let key = (var.clone(), logical_term_sig(latoms));
                    listed.entry(key).or_default().insert(*level);
                }
                LogicalAtom::Factor {
                    base: BaseSpec::Default,
                    ..
                } if latoms.len() > 1 => {}
                LogicalAtom::SingleLevel { var, .. } | LogicalAtom::Factor { var, .. } => {
                    settled.insert(var.clone());
                }
                LogicalAtom::Continuous { .. } => {}
            }
        }
    }
    let mut bases: HashMap<String, i64> = HashMap::new();
    for ((var, _), levels) in listed {
        if let Some(level) = default_base(&var)
            && levels.len() > 1
            && levels.contains(&level)
            && !settled.contains(&var)
        {
            bases.insert(var, level);
        }
    }
    for atom in terms.iter_mut().flatten() {
        if let LogicalAtom::SingleLevel {
            var, level, base, ..
        } = atom
            && bases.get(var) == Some(level)
        {
            *base = true;
        }
    }
}

/// Unpack a term's [`FactorAtom`]s into [`LogicalAtom`]s:
/// - Attach `o#.` companion `SingleLevel { base: false, omitted: true }` atoms onto their parent
///   `Factor` of the same variable;
/// - Collapse any duplicate `Factor` atoms of the same variable;
/// - Canonicalize factor-before-continuous order (stable partition preserving relative order among
///   factors and relative order among continuous variables, matching Stata 19.5).
fn unpack_and_canonicalize_term(atoms: &[FactorAtom]) -> Vec<LogicalAtom> {
    let mut factor_indices: HashMap<String, usize> = HashMap::new();
    let mut unpacked: Vec<LogicalAtom> = Vec::with_capacity(atoms.len());

    // Pass 1: collect all non-companion atoms (attaching `Factor` atoms first).
    let factor_vars: HashSet<&str> = atoms
        .iter()
        .filter_map(|a| match a {
            FactorAtom::Factor { var, .. } => Some(var.as_str()),
            _ => None,
        })
        .collect();

    for atom in atoms {
        match atom {
            FactorAtom::Continuous { var, omitted, .. } => {
                unpacked.push(LogicalAtom::Continuous {
                    var: var.clone(),
                    omitted: *omitted,
                });
            }
            FactorAtom::Factor { var, base, omitted } => {
                if let Some(&idx) = factor_indices.get(var) {
                    if let LogicalAtom::Factor {
                        base: eb,
                        omitted_all: eo,
                        ..
                    } = &mut unpacked[idx]
                    {
                        if *eb == BaseSpec::Default && *base != BaseSpec::Default {
                            *eb = *base;
                        }
                        *eo = *eo && *omitted;
                    }
                } else {
                    let idx = unpacked.len();
                    factor_indices.insert(var.clone(), idx);
                    unpacked.push(LogicalAtom::Factor {
                        var: var.clone(),
                        base: *base,
                        omitted_all: *omitted,
                        omitted_levels: BTreeSet::new(),
                    });
                }
            }
            FactorAtom::SingleLevel {
                var,
                level,
                base: false,
                omitted: true,
                ..
            } if factor_vars.contains(var.as_str()) => {
                if let Some(&idx) = factor_indices.get(var)
                    && let LogicalAtom::Factor { omitted_levels, .. } = &mut unpacked[idx]
                {
                    omitted_levels.insert(*level);
                }
            }
            FactorAtom::SingleLevel {
                var,
                level,
                base,
                base_none,
                omitted,
            } => {
                unpacked.push(LogicalAtom::SingleLevel {
                    var: var.clone(),
                    level: *level,
                    base: *base,
                    base_none: *base_none,
                    omitted: *omitted,
                });
            }
        }
    }

    // Pass 2: attach any `o#.` companions that appeared before their `Factor` atom.
    for atom in atoms {
        if let FactorAtom::SingleLevel {
            var,
            level,
            base: false,
            omitted: true,
            ..
        } = atom
            && let Some(&idx) = factor_indices.get(var)
            && let LogicalAtom::Factor { omitted_levels, .. } = &mut unpacked[idx]
        {
            omitted_levels.insert(*level);
        }
    }

    // Pass 3: stable partition — all factor/single-level atoms before all continuous atoms.
    let mut factors = Vec::with_capacity(unpacked.len());
    let mut conts = Vec::new();
    for atom in unpacked {
        match atom {
            LogicalAtom::Continuous { .. } => conts.push(atom),
            LogicalAtom::Factor { .. } | LogicalAtom::SingleLevel { .. } => factors.push(atom),
        }
    }
    factors.extend(conts);
    factors
}

fn logical_term_sig(latoms: &[LogicalAtom]) -> TermVarSignature {
    let mut factor_vars = BTreeSet::new();
    let mut cont_vars: BTreeMap<String, usize> = BTreeMap::new();
    for atom in latoms {
        match atom {
            LogicalAtom::Continuous { var, .. } => {
                *cont_vars.entry(var.clone()).or_insert(0) += 1;
            }
            LogicalAtom::Factor { var, .. } | LogicalAtom::SingleLevel { var, .. } => {
                factor_vars.insert(var.clone());
            }
        }
    }
    TermVarSignature {
        factor_vars,
        cont_vars,
    }
}

#[derive(Debug, Clone)]
enum AtomChoice {
    Continuous {
        var: String,
        explicit_omitted: bool,
    },
    FactorLevel {
        var: String,
        level: i64,
        tag: LevelTag,
        is_base: bool,
        explicit_omitted: bool,
    },
}

/// Terms with fewer cells on fewer than [`MIN_LISTED_ROWS`] rows compare every row with every cell and
/// store the columns; the others keep the rows of every cell.
const MIN_LISTED_CELLS: usize = 8;
const MIN_LISTED_ROWS: usize = 10_000;

/// One `Option<T>` per nonnegative level: small levels in a table, the others in a map.
struct LevelTable<T> {
    near: Vec<Option<T>>,
    near_limit: usize,
    far: BTreeMap<i64, Option<T>>,
}

impl<T: Copy> LevelTable<T> {
    /// The table never gets much longer than the `n_rows` rows that are looked up in it.
    fn for_rows(n_rows: usize) -> Self {
        Self {
            near: Vec::new(),
            near_limit: (n_rows + 1_024).min(65_536),
            far: BTreeMap::new(),
        }
    }

    #[inline]
    fn entry(&mut self, level: i64) -> &mut Option<T> {
        let place = level as usize;
        if place >= self.near_limit {
            return self.far.entry(level).or_insert(None);
        }
        if place >= self.near.len() {
            self.near.resize(place + 1, None);
        }
        &mut self.near[place]
    }

    #[inline]
    fn get(&self, level: i64) -> Option<T> {
        match self.near.get(level as usize) {
            Some(entry) => *entry,
            None => self.far.get(&level).copied().flatten(),
        }
    }

    /// The levels that have an entry, ascending.
    fn into_levels(self) -> impl Iterator<Item = (i64, T)> {
        let near = self.near.into_iter().zip(0..).map(|(entry, l)| (l, entry));
        near.chain(self.far)
            .filter_map(|(level, entry)| entry.map(|entry| (level, entry)))
    }
}

/// The cell of every row. Cells are numbered like the Cartesian product of `atoms`: the last atom
/// varies fastest.
fn cell_of_rows(
    atoms: &[Vec<AtomChoice>],
    factor_ints: &HashMap<String, Vec<i64>>,
    n_rows: usize,
) -> Vec<u32> {
    let mut cell_of_row = vec![0u32; n_rows];
    for choices in atoms {
        // A continuous atom is one choice that every row has.
        let Some(AtomChoice::FactorLevel { var, .. }) = choices.first() else {
            continue;
        };
        let mut places = LevelTable::for_rows(n_rows);
        for (place, choice) in (0u32..).zip(choices) {
            if let AtomChoice::FactorLevel { level, .. } = choice {
                *places.entry(*level) = Some(place);
            }
        }
        let n_choices = choices.len() as u32;
        for (cell, &value) in cell_of_row.iter_mut().zip(&factor_ints[var]) {
            *cell = match places.get(value) {
                Some(place) if *cell != CellRows::NO_CELL => *cell * n_choices + place,
                _ => CellRows::NO_CELL,
            };
        }
    }
    cell_of_row
}

fn resolve_fvset_base_spec(dataset: &StataDataset, var: &str) -> BaseSpec {
    let raw = dataset
        .characteristic(var, "_fv_base")
        .or_else(|| parse_ts_varname(var).and_then(|r| dataset.characteristic(&r.var, "_fv_base")));
    match raw.map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("first") => BaseSpec::First,
        Some(s) if s.eq_ignore_ascii_case("last") => BaseSpec::Last,
        Some(s) if s.eq_ignore_ascii_case("freq") || s.eq_ignore_ascii_case("frequent") => {
            BaseSpec::Freq
        }
        Some(s) if s.eq_ignore_ascii_case("none") => BaseSpec::None,
        Some(s) => s.parse::<i64>().map_or(BaseSpec::Default, BaseSpec::Level),
        None => BaseSpec::Default,
    }
}

fn as_nonneg_integer(v: f64) -> Option<i64> {
    if !v.is_finite() || v < 0.0 || v > (i64::MAX as f64) || v.fract() != 0.0 {
        return None;
    }
    Some(v as i64)
}

/// Extract `(optional_ts_chain, base_var_name)` references for every `#`-separated component of
/// a factor/continuous expression (`1.L.a`, `1.g#c.x`) so AST walkers (`expr_may_reference_col`,
/// `observation_dependence`, `expr_mentions_ident`, `expr_is_schema_pure`) see exact variable
/// and time-series dependencies automatically.
pub(crate) fn factor_expr_var_refs(
    raw: &str,
) -> Vec<(Option<crate::dataset::ts_ops::TsChain>, String)> {
    let mut out = Vec::new();
    for piece in raw.split('#') {
        if let Ok(bundle) = parse_single_atom_bundle(piece, false)
            && !bundle.is_empty()
        {
            for atom in bundle {
                let var = match atom {
                    FactorAtom::Continuous { var, .. }
                    | FactorAtom::SingleLevel { var, .. }
                    | FactorAtom::Factor { var, .. } => var,
                };
                if let Some(ts) = parse_ts_varname(&var) {
                    out.push((Some(ts.chain), ts.var));
                } else {
                    out.push((None, var));
                }
            }
        } else {
            let tail = piece.rsplit_once('.').map_or(piece, |(_, t)| t);
            if !tail.is_empty() {
                out.push((None, tail.to_string()));
            }
        }
    }
    out
}

/// The components of a factor expression and whether the whole term is omitted: every component
/// carries a base (`b`, not `bn`) or omit (`o`) mark.
fn factor_expr_atoms(raw: &str) -> Result<(Vec<FactorAtom>, bool), SessionError> {
    let mut atoms = Vec::new();
    for piece in raw.split('#') {
        if piece.is_empty() {
            return Err(SessionError::syntax(format!(
                "invalid factor expression `{raw}`"
            )));
        }
        let bundle = parse_single_atom_bundle(piece, false)?;
        if bundle.len() != 1 || matches!(bundle[0], FactorAtom::Factor { .. }) {
            return Err(SessionError::syntax(format!(
                "factor-variable operator not allowed in expression `{raw}`"
            )));
        }
        atoms.extend(bundle);
    }
    let omitted = atoms.iter().all(|a| match a {
        FactorAtom::Continuous { omitted, .. } => *omitted,
        FactorAtom::SingleLevel {
            base,
            base_none,
            omitted,
            ..
        } => (*base && !*base_none) || *omitted,
        FactorAtom::Factor { .. } => false,
    });
    Ok((atoms, omitted))
}

/// A factor expression over plain numeric columns, for the compiled form of an expression.
pub(crate) struct FactorExprColumns {
    /// Column index and level of each component (`None`: continuous).
    pub(crate) parts: Vec<(usize, Option<i64>)>,
    /// The whole term is omitted (`0` unless a component is missing).
    pub(crate) omitted: bool,
}

/// The columns [`eval_factor_expr`] reads for `raw`. `None` for terms only that function
/// evaluates: time-series operators, errors, and three or more components of which two or more
/// are continuous, where rounding each product to Stata's range could change the result.
pub(crate) fn factor_expr_columns(ds: &StataDataset, raw: &str) -> Option<FactorExprColumns> {
    let (atoms, omitted) = factor_expr_atoms(raw).ok()?;
    let mut parts = Vec::with_capacity(atoms.len());
    for atom in &atoms {
        let var = atom.var_name();
        if parse_ts_varname(var).is_some() {
            return None;
        }
        let idx = match ds.variable_index(var) {
            Some(idx) => idx,
            None => crate::commands::abbreviated_variable_index(ds, var).ok()?,
        };
        if !ds.variables()[idx].storage_type().is_numeric() {
            return None;
        }
        let level = match atom {
            FactorAtom::SingleLevel { level, .. } => Some(*level),
            _ => None,
        };
        parts.push((idx, level));
    }
    let continuous = parts.iter().filter(|(_, level)| level.is_none()).count();
    (continuous < 2 || parts.len() == 2).then_some(FactorExprColumns { parts, omitted })
}

/// Evaluate a Stata single-level factor / continuous / `#`-interaction expression at `row`
/// (`1.g`, `1.g#c.x`, `1.L.g`, `1L.g`, `L.1.g`, `c.x`, `c.L.x`, `1b.g`, `1o.g`, `1bn.g`, `o.x`).
///
/// Black-box Stata 19.5:
/// - Multi-level operators (`i.g`, `ib2.g`) are `r(198)` in expressions.
/// - Bare variables inside `#` (`1.g#x`) evaluate as continuous values.
/// - Missing values in any component propagate `.` to the product.
/// - A term is omitted (`0.0` when all components are non-missing) iff every component carries
///   a base (`b`, not `bn`) or omit (`o`) mark (`1b.g`, `1o.g`, `o.x`, `0b.g#0b.h`, `0b.g#co.x`);
///   partially-marked interactions (`0b.g#c.x`, `0o.g#c.x`, `0b.g#1.h`) evaluate actively.
pub(crate) fn eval_factor_expr(
    session: &crate::session::StataSession,
    raw: &str,
    row: Option<usize>,
) -> Result<crate::dataset::StataNum, SessionError> {
    use crate::dataset::{StataNum, StataValue};
    use crate::session::StataMissing;

    let ds = session.dataset();
    // Scientific notation ambiguity (`1.e2`): if no `#`, parses as float, and the tail after `.`
    // is not a dataset variable (or unique abbreviation), evaluate as the numeric literal.
    if !raw.contains('#')
        && let Some((head, tail)) = raw.split_once('.')
        && !head.is_empty()
        && head.bytes().all(|b| b.is_ascii_digit())
        && tail
            .strip_prefix(['e', 'E'])
            .is_some_and(|exp| !exp.is_empty() && exp.bytes().all(|b| b.is_ascii_digit()))
        && ds.variable_index(tail).is_none()
        && crate::commands::abbreviated_variable_index(ds, tail).is_err()
        && let Ok(v) = raw.parse::<f64>()
    {
        return Ok(StataNum::from_f64(v));
    }

    let (atoms, all_marked_omitted) = factor_expr_atoms(raw)?;

    let mut prod = 1.0f64;
    let mut missing = false;
    for atom in &atoms {
        let var = match atom {
            FactorAtom::Continuous { var, .. } | FactorAtom::SingleLevel { var, .. } => {
                var.as_str()
            }
            FactorAtom::Factor { .. } => unreachable!(),
        };
        let num = if let Some(ts) = parse_ts_varname(var) {
            match crate::dataset::ts_ops::eval_ts_chain(ds, &ts.chain, &ts.var, row)? {
                StataValue::Numeric(n) => n,
                StataValue::Str(_) | StataValue::StrBytes(_) | StataValue::StrL(_) => {
                    return Err(SessionError::type_mismatch(format!(
                        "variable {var} is string; numeric variable required"
                    )));
                }
            }
        } else {
            let idx = match ds.variable_index(var) {
                Some(idx) => idx,
                None => crate::commands::abbreviated_variable_index(ds, var)?,
            };
            let col = ds.variables()[idx].data();
            if !col.storage_type().is_numeric() {
                return Err(SessionError::type_mismatch(format!(
                    "variable {var} is string; numeric variable required"
                )));
            }
            if ds.n_obs() == 0 {
                StataNum::Missing(StataMissing::Dot)
            } else {
                let r = row.unwrap_or(0);
                if r >= ds.n_obs() {
                    StataNum::Missing(StataMissing::Dot)
                } else {
                    col.get_num(r)
                        .unwrap_or(StataNum::Missing(StataMissing::Dot))
                }
            }
        };
        let Some(v) = num.finite() else {
            missing = true;
            continue;
        };
        match atom {
            FactorAtom::Continuous { .. } => prod *= v,
            FactorAtom::SingleLevel { level, .. } => {
                prod *= if v == (*level as f64) { 1.0 } else { 0.0 };
            }
            FactorAtom::Factor { .. } => unreachable!(),
        }
    }
    if missing {
        Ok(StataNum::Missing(StataMissing::Dot))
    } else if all_marked_omitted {
        Ok(StataNum::Finite(0.0))
    } else {
        Ok(StataNum::from_f64(prod))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{StataStorageType, StataVariable};

    fn make_test_dataset() -> StataDataset {
        let mut ds = StataDataset::with_obs(4);
        ds.add_variable(StataVariable::new(
            "x",
            ColumnData::from_finite_doubles([2.0, 3.0, f64::NAN, 5.0]),
        ))
        .unwrap();
        ds.add_variable(StataVariable::new(
            "g",
            ColumnData::from_finite_doubles([1.0, 2.0, 2.0, 9.0]),
        ))
        .unwrap();
        ds.add_variable(StataVariable::new(
            "s",
            ColumnData::empty_of_type(StataStorageType::Str(4), 4),
        ))
        .unwrap();
        ds
    }

    /// 150 rows (past two 64-row blocks) of every storage type with zeros, fractions, values
    /// near Stata's limits and all kinds of missing codes.
    fn factor_expr_session() -> crate::session::StataSession {
        let mut session = crate::session::StataSession::new(".");
        session
            .run_script(
                "set obs 150\n\
                 gen byte g = mod(_n, 5)\n\
                 gen int h = mod(_n, 3) - 1\n\
                 gen long k = cond(mod(_n, 4), _n, 100000)\n\
                 gen float ff = cond(mod(_n, 2), _n / 7, 2)\n\
                 gen double dd = -_n * 1.1\n\
                 gen double big = cond(mod(_n, 2), 8e307, -1e300)\n\
                 gen str2 s = \"a\"\n\
                 gen byte abc1 = 1\n\
                 gen byte abc2 = 2\n\
                 replace g = .z in 9\n\
                 replace g = . in 70\n\
                 replace h = .b in 11\n\
                 replace k = .c in 12/14\n\
                 replace ff = .a in 3\n\
                 replace ff = .z in 65/67\n\
                 replace ff = . in 150\n\
                 replace ff = 0 in 8\n\
                 replace dd = .d in 5\n\
                 replace dd = 0 in 6\n\
                 replace dd = 2 in 7\n\
                 replace big = 0 in 16\n",
            )
            .expect("setup");
        session
    }

    /// Every compiled form of `src` against the row-by-row evaluator, bit for bit.
    fn assert_compiled_matches(session: &crate::session::StataSession, src: &str) {
        use crate::runtime::expr::{BoundEvalCtx, BoundNumExpr, eval_expr, parse_expr};
        let ast = parse_expr(src).expect(src);
        let bound = BoundNumExpr::compile(&ast, session, None, false)
            .unwrap_or_else(|| panic!("`{src}` does not compile"));
        let ctx = BoundEvalCtx::from_session(session);
        let prep = bound.prepare_cols(&ctx);
        let rows: Vec<usize> = (0..ctx.n_obs).collect();
        for (chunk, reversed) in rows.chunks(64).flat_map(|c| [(c, false), (c, true)]) {
            let mut out = vec![0.0f64; chunk.len()];
            let mut order = chunk.to_vec();
            if reversed {
                order.reverse();
                bound.eval_rows_packed_prepared(&prep, &ctx, &order, &mut out);
            } else {
                bound.eval_block_packed_prepared(&prep, &ctx, chunk[0], &mut out);
            }
            for (&row, got) in order.iter().zip(out) {
                let expected = eval_expr(&ast, session, Some(row))
                    .and_then(|v| v.as_num())
                    .expect(src)
                    .to_packed_double()
                    .to_bits();
                assert_eq!(got.to_bits(), expected, "block `{src}` row {row}");
                let single = bound.eval_pure_packed(&ctx, row).to_bits();
                assert_eq!(single, expected, "single `{src}` row {row}");
            }
        }
    }

    #[test]
    fn compiled_factor_terms_match_the_row_evaluator() {
        let session = factor_expr_session();
        let vars = ["g", "h", "k", "ff", "dd", "big"];
        let mut terms: Vec<String> = Vec::new();
        for v in vars {
            for mark in ["0.", "1.", "2.", "1b.", "1o.", "1bn.", "c.", "o.", "co."] {
                terms.push(format!("{mark}{v}"));
            }
            for w in vars {
                terms.extend([
                    format!("1.{v}#c.{w}"),
                    format!("c.{v}#c.{w}"),
                    format!("0b.{v}#c.{w}"),
                    format!("0b.{v}#1o.{w}"),
                    format!("o.{v}#co.{w}"),
                    format!("2.{v}#2.{w}"),
                ]);
            }
        }
        terms.extend(
            ["1.g#1.h#c.big", "0b.g#0b.h#co.dd", "1.g#dd", "2.g#0.h#1.k"].map(String::from),
        );
        for term in &terms {
            assert_compiled_matches(&session, term);
        }
        for src in [
            "1.g*dd + 2.g*ff - 3.g#c.dd",
            "exp(1.g#c.ff) / (1 + 2.h)",
            "-1.g#c.dd",
            "1.g == 1 & c.ff > 2",
            "cond(1.g, ff, dd)",
            "missing(c.ff#c.dd)",
            "ff",
            "ff + 0",
        ] {
            assert_compiled_matches(&session, src);
        }
    }

    /// A pinned loop gives the bits of the walk over all columns, and visits only the cells of a row.
    #[test]
    fn pinned_rows_match_the_walk_over_all_columns() {
        let mut session = crate::session::StataSession::new(".");
        session
            .run_script(
                "set obs 1200\n\
                 gen a = mod(_n * 7, 23)\n\
                 gen b = 1 + mod(floor(_n / 3), 9)\n\
                 gen double x = sin(_n) * 10\n\
                 gen double y = cos(_n * 1.7) + a / 5 + x\n\
                 gen byte d = y > 2 | a == 4\n\
                 replace a = 99 in 1\n\
                 replace a = -1 in 2\n\
                 replace a = 1.5 in 3\n\
                 replace b = .a in 4\n\
                 replace x = . in 5\n",
            )
            .expect("setup");
        let bits = |v: Option<f64>| v.map(f64::to_bits);
        for (fit, rules) in [
            ("regress y x i.a##i.b i.a#c.x in 6/l", false),
            ("regress y ibn.a#i.b in 6/l, noconstant", false),
            ("regress y i.a#c.x#i.b 1.b#c.x x c.x#c.x in 6/l", false),
            ("logit d i.a i.b#c.x in 6/l", true),
        ] {
            session.run_script(fit).expect(fit);
            let est = session.active_estimation().expect("active").clone();
            let ds = session.dataset();
            let design = &est.design;
            assert_eq!(
                design.columns.iter().any(|c| c.drops_predicted_obs),
                rules,
                "{fit}"
            );
            let mut infinite = est.b.clone();
            infinite[2] = f64::INFINITY;
            let walk = || {
                let mut out = Vec::new();
                for policy in [UnseenLevelPolicy::Zero, UnseenLevelPolicy::Missing] {
                    for row in 0..ds.n_obs() {
                        for beta in [&est.b, &infinite] {
                            out.push(bits(design.evaluate_xb(ds, row, beta, policy).unwrap()));
                            out.push(bits(
                                design.evaluate_xb_asif(ds, row, beta, policy).unwrap(),
                            ));
                        }
                        let values = design.evaluate_row(ds, row, policy).unwrap();
                        out.extend(values.into_iter().flatten().map(|v| Some(v.to_bits())));
                    }
                }
                out
            };
            let plain = walk();
            let pinned = design.pin_rows(ds, &est.b).expect("many columns");
            assert!(plain == walk(), "{fit}: pinned rows differ");
            let mut vals = vec![0.0; pinned.plan.var_sources.len()];
            assert!(populate_design_row_vals(&pinned.plan, ds, 700, &mut vals).unwrap());
            let mut visited = 0;
            let cells = pinned.plan.cells.as_ref().expect("cells");
            cells.for_each_value(design, &pinned.plan, &vals, |_, _| visited += 1);
            assert!(visited <= 6, "{fit}: {visited} columns visited for one row");
            drop(pinned);
            assert!(plain == walk(), "{fit}: rows differ after the loop");
        }
    }

    /// Rows read into one buffer are the rows of [`FittedDesignSpec::evaluate_row`].
    #[test]
    fn rows_in_one_buffer_match_single_rows() {
        let mut session = crate::session::StataSession::new(".");
        session
            .run_script(
                "set obs 300\n\
                 gen a = mod(_n * 7, 23)\n\
                 gen b = 1 + mod(floor(_n / 3), 4)\n\
                 gen double x = sin(_n) * 10\n\
                 gen float z = cos(_n * 1.7)\n\
                 gen double y = x + z + a / 5\n\
                 replace a = 1.5 in 3\n\
                 replace b = .a in 4\n\
                 replace x = . in 5\n",
            )
            .expect("setup");
        for fit in [
            "regress y x z in 6/l",
            "regress y x z x c.x#c.z i.b in 6/l",
            "regress y i.a##i.b i.a#c.x z in 6/l",
        ] {
            session.run_script(fit).expect(fit);
            let est = session.active_estimation().expect("active").clone();
            let ds = session.dataset();
            let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let single: Vec<_> = (0..ds.n_obs())
                .map(|row| {
                    let values = est.design.evaluate_row(ds, row, UnseenLevelPolicy::Zero);
                    values.unwrap().map(|v| bits(&v))
                })
                .collect();
            assert_eq!(
                single.iter().filter(|v| v.is_none()).count(),
                2 - usize::from(!fit.contains("i.b"))
            );
            let mut rows = est.design.rows(ds);
            for (row, single) in single.iter().enumerate() {
                assert_eq!(&rows.get(row).unwrap().map(bits), single, "{fit}: {row}");
            }
            assert!(rows.get(ds.n_obs()).is_err());
        }
    }

    #[test]
    fn compiled_lngamma_matches_the_row_evaluator() {
        let session = factor_expr_session();
        for v in [
            "g",
            "h",
            "k",
            "ff",
            "dd",
            "big",
            "ff / 1e9",
            "abs(dd) * 1e303",
        ] {
            assert_compiled_matches(&session, &format!("lngamma({v})"));
            assert_compiled_matches(
                &session,
                &format!("lngamma({v} + 0.5) - lngamma(2.5) * 1.g"),
            );
        }
    }

    /// Terms that raise an error, or that only the row evaluator computes, stay with it.
    #[test]
    fn other_factor_terms_are_left_to_the_row_evaluator() {
        use crate::runtime::expr::{BoundNumExpr, eval_expr, parse_expr};
        let session = factor_expr_session();
        for (src, rc) in [
            ("i.g", Some(198)),
            ("ib1.g#c.dd", Some(198)),
            ("1.s", Some(109)),
            ("1.g#c.s", Some(109)),
            ("1.nope", Some(111)),
            ("1.abc", Some(111)),
            ("1.e2", None),
            ("1.g#c.big#c.big", None),
        ] {
            let ast = parse_expr(src).expect(src);
            assert!(
                BoundNumExpr::compile(&ast, &session, None, false).is_none(),
                "`{src}` compiled"
            );
            assert_eq!(
                eval_expr(&ast, &session, Some(0)).err().map(|e| e.rc()),
                rc,
                "{src}"
            );
        }
    }

    #[test]
    fn aie279_m7_fitted_design_cached_plan_and_error_precedence() {
        let mut ds = make_test_dataset();
        let mut spec = FittedDesignSpec {
            equation: String::new(),
            columns: vec![
                FittedColumnSpec {
                    stripe: (String::new(), "x".to_string()),
                    is_omitted: false,
                    is_base: false,
                    is_empty: false,
                    is_duplicate: false,
                    drops_predicted_obs: false,
                    perfect_pred_kept_value: 0.0,
                    components: vec![FittedComponent::Continuous {
                        var: "x".to_string(),
                        omitted_tag: false,
                    }],
                },
                FittedColumnSpec {
                    stripe: (String::new(), "1b.g".to_string()),
                    is_omitted: true,
                    is_base: true,
                    is_empty: false,
                    is_duplicate: false,
                    drops_predicted_obs: true,
                    perfect_pred_kept_value: 0.0,
                    components: vec![FittedComponent::FactorLevel {
                        var: "g".to_string(),
                        level: 1,
                        tag: LevelTag::Base,
                    }],
                },
                FittedColumnSpec {
                    stripe: (String::new(), "2.g#c.x".to_string()),
                    is_omitted: false,
                    is_base: false,
                    is_empty: false,
                    is_duplicate: false,
                    drops_predicted_obs: false,
                    perfect_pred_kept_value: 0.0,
                    components: vec![
                        FittedComponent::FactorLevel {
                            var: "g".to_string(),
                            level: 2,
                            tag: LevelTag::Normal,
                        },
                        FittedComponent::Continuous {
                            var: "x".to_string(),
                            omitted_tag: false,
                        },
                    ],
                },
                FittedColumnSpec {
                    stripe: (String::new(), "_cons".to_string()),
                    is_omitted: false,
                    is_base: false,
                    is_empty: false,
                    is_duplicate: false,
                    drops_predicted_obs: false,
                    perfect_pred_kept_value: 0.0,
                    components: vec![FittedComponent::Constant],
                },
            ],
            factor_levels: BTreeMap::from([("g".to_string(), vec![1, 2])]),
            include_constant: true,
            aliases: None,
            alias_snapshot: None,
        };
        let beta = [1.5, 99.0, -2.0, 0.25];

        // Row 0: perfect-prediction rule drops obs when `apply_rules = true`, keeps when `asif`.
        assert_eq!(
            spec.evaluate_row(&ds, 0, UnseenLevelPolicy::Zero).unwrap(),
            None
        );
        assert_eq!(
            spec.evaluate_xb(&ds, 0, &beta, UnseenLevelPolicy::Zero)
                .unwrap(),
            None
        );
        assert_eq!(
            spec.evaluate_xb_asif(&ds, 0, &beta, UnseenLevelPolicy::Zero)
                .unwrap(),
            Some(3.25)
        );

        // Row 1: cache hit; compare cached vs slow path bit-for-bit.
        for _ in 0..3 {
            let fast_row = spec
                .evaluate_row(&ds, 1, UnseenLevelPolicy::Missing)
                .unwrap();
            let slow_row = spec
                .evaluate_row_with_slow(&ds, 1, UnseenLevelPolicy::Missing, true)
                .unwrap();
            assert_eq!(fast_row, slow_row);
            let fast_xb = spec
                .evaluate_xb(&ds, 1, &beta, UnseenLevelPolicy::Missing)
                .unwrap();
            assert_eq!(fast_xb, slow_row.as_deref().map(|r| dot_row(r, &beta)));
        }

        // Row 2: missing x -> Ok(None).
        assert_eq!(
            spec.evaluate_xb(&ds, 2, &beta, UnseenLevelPolicy::Zero)
                .unwrap(),
            None
        );

        // Row 3: unseen factor level 9 -> None under Missing, 0 indicator under Zero.
        assert_eq!(
            spec.evaluate_xb(&ds, 3, &beta, UnseenLevelPolicy::Missing)
                .unwrap(),
            None
        );
        assert_eq!(
            spec.evaluate_xb(&ds, 3, &beta, UnseenLevelPolicy::Zero)
                .unwrap(),
            Some(5.0 * 1.5 + 0.25)
        );

        // Schema mutation (drop `g`) must invalidate cached plan and return _rc = 111.
        ds.remove_variable("g").unwrap();
        assert_eq!(
            spec.evaluate_row(&ds, 1, UnseenLevelPolicy::Zero)
                .unwrap_err()
                .rc(),
            111
        );

        // Error precedence: row 2 has missing `x` BEFORE later string variable `s` ->
        // must still return `Ok(None)` on row 2 and `Err(109)` on row 0.
        spec.columns[1].components[0] = FittedComponent::Continuous {
            var: "s".to_string(),
            omitted_tag: false,
        };
        spec.columns[2].components[0] = FittedComponent::Continuous {
            var: "x".to_string(),
            omitted_tag: false,
        };
        spec.factor_levels.clear();
        assert_eq!(
            spec.evaluate_xb(&ds, 2, &beta, UnseenLevelPolicy::Zero)
                .unwrap(),
            None
        );
        assert_eq!(
            spec.evaluate_xb(&ds, 0, &beta, UnseenLevelPolicy::Zero)
                .unwrap_err()
                .rc(),
            109
        );
    }
}
