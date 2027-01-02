//! Unified [`EstimationResult`], `e()` publication, and Stata-like regression table formatting.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use rustata_mata::stdlib::elementary;
use serde::{Deserialize, Serialize};
use statrs::distribution::{Continuous, ContinuousCDF, Normal};

use crate::commands::result_tables::show;
use crate::dataset::{
    ColumnData, FixedStrColumn, FxBuildHasher, StataDataset, StataNum, StataValue,
};
use crate::estimation::coefficient_table::{self, Bases, Style, fit_lines};
use crate::estimation::factor::FittedDesignSpec;
use crate::runtime::ado_support::{find_notes, fit_notes};
use crate::session::{MatrixCell, SessionError, StataMatrix, StataScalar, StataSession};

mod group_effects;
mod sample_signature;

pub use group_effects::GroupEffects;

/// Prediction link function attached to an estimation result for `predict`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PredictionLink {
    /// Linear response (`regress`, `areg`, `reghdfe`, `ivreg2`, `ivreghdfe`).
    #[default]
    Linear,
    /// Log-link / Poisson (`ppmlhdfe`: `mu = exp(xb + d)`).
    PoissonExp,
    /// Logistic link (`logit`: `pr = 1 / (1 + exp(-(xb + d)))`).
    Logistic,
    /// Probit link (`probit`: `pr = normal(xb)`).
    Probit,
    /// Non-standard link or non-unit binomial denominator (e.g. `glm, link(cloglog)` or
    /// `glm, family(binomial n)`): handled by the estimator's own `predict`, not generic
    /// `margins` response shortcuts.
    Unsupported,
}

/// Why a level or cell among the names of a matrix has no estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorNote {
    Base,
    Empty,
    Omitted,
}

/// By [`note_key`].
type Notes = BTreeMap<String, FactorNote>;

/// What a matrix remembers of the levels and cells among its row or column names.
///
/// Black-box StataNow/SE 19.5: estimates and `matrix accum` write it, and it goes wherever the names
/// go, whatever happens to the estimates or the data later. Names set by hand have none.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NameNotes {
    /// In `e()` and `r()`: those of the estimates, which nobody has looked up yet.
    #[default]
    Unknown,
    /// The names were set by hand.
    Lost,
    Known(#[serde(with = "shared_notes")] Arc<Notes>),
}

mod shared_notes {
    use std::sync::Arc;

    use serde::{Deserialize, Serialize};

    use super::Notes;

    pub fn serialize<S: serde::Serializer>(notes: &Arc<Notes>, to: S) -> Result<S::Ok, S::Error> {
        notes.as_ref().serialize(to)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(from: D) -> Result<Arc<Notes>, D::Error> {
        Notes::deserialize(from).map(Arc::new)
    }
}

impl NameNotes {
    /// Those of names set by hand. Without a level among them there is nothing to lose.
    #[must_use]
    pub(crate) fn by_hand(names: &[(String, String)]) -> Self {
        if names.iter().any(|(_, name)| has_level(name)) {
            Self::Lost
        } else {
            Self::Unknown
        }
    }

    pub(crate) fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    #[must_use]
    pub(crate) fn get(&self, name: &str) -> Option<FactorNote> {
        match self {
            Self::Known(notes) => notes.get(&note_key(name)).copied(),
            _ => None,
        }
    }

    /// The notes of names followed by the names `others`: those of the latter count for both.
    /// Black-box Stata 19.5: `2.g#c.x` tells about the level `2.g`, too, estimated or not.
    #[must_use]
    pub(crate) fn join(&self, notes: &Self, others: &[(String, String)]) -> Self {
        let Self::Known(first) = self else {
            return notes.clone();
        };
        let mut joined = first.clone();
        let cells = others.iter().flat_map(|(_, name)| cell_and_levels(name));
        for name in cells.collect::<BTreeSet<_>>() {
            let (key, note) = (note_key(name), notes.get(name));
            if joined.get(&key).copied() != note {
                let joined = Arc::make_mut(&mut joined);
                match note {
                    Some(note) => joined.insert(key, note),
                    None => joined.remove(&key),
                };
            }
        }
        Self::Known(joined)
    }
}

/// The parts of `1bno.g`: the level `1`, the marks `bno` and the rest `.g`. A variable without a level
/// has an empty one.
fn split_level(part: &str) -> [&str; 3] {
    let rest = part.trim_start_matches(|c: char| c.is_ascii_digit());
    let level = &part[..part.len() - rest.len()];
    let name = rest.trim_start_matches(['b', 'n', 'o']);
    if level.is_empty() || !name.contains('.') {
        return ["", "", part];
    }
    [level, &rest[..rest.len() - name.len()], name]
}

/// Whether a name like `1b.g` or `2.g#c.x` has a level.
#[must_use]
pub(crate) fn has_level(name: &str) -> bool {
    name.split('#').any(|part| !split_level(part)[0].is_empty())
}

/// A name with a level, and its levels: also `1b.g` and `2.h` for `1b.g#2.h#c.x`.
pub(crate) fn cell_and_levels(name: &str) -> impl Iterator<Item = &str> {
    let levels = name.split('#').filter(|part| has_level(part));
    let whole = (name.contains('#') && has_level(name)).then_some(name);
    whole.into_iter().chain(levels)
}

/// A name without its marks: black-box Stata 19.5 takes `1b.g` and the `1bno.g` of `margins` for the
/// same level when it joins matrices.
#[must_use]
pub(crate) fn note_key(name: &str) -> String {
    let parts = name.split('#').map(|part| {
        let [level, _, name] = split_level(part);
        let name = name
            .strip_prefix("co.")
            .or(name.strip_prefix("c."))
            .unwrap_or(name);
        format!("{level}{name}")
    });
    parts.collect::<Vec<_>>().join("#")
}

/// The [`NameNotes`] of both sides of a matrix.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatrixNotes {
    #[serde(default, skip_serializing_if = "NameNotes::is_unknown")]
    pub(crate) rows: NameNotes,
    #[serde(default, skip_serializing_if = "NameNotes::is_unknown")]
    pub(crate) cols: NameNotes,
}

impl MatrixNotes {
    pub(crate) fn is_unknown(&self) -> bool {
        self.rows.is_unknown() && self.cols.is_unknown()
    }

    /// Outside `e()` and `r()` nobody can look up the notes of the names any more.
    pub(crate) fn settle(&mut self, rows: &[(String, String)], cols: &[(String, String)]) {
        for (notes, names) in [(&mut self.rows, rows), (&mut self.cols, cols)] {
            if notes.is_unknown() {
                *notes = NameNotes::by_hand(names);
            }
        }
    }
}

/// Key identifying a fixed-effect group level for out-of-sample `predict, d` / `xbd` lookup.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FeGroupKey {
    /// One or more key components (single FE variable or interaction like `id#year`).
    Tuple(Vec<FeKeyAtom>),
}

/// Single key component inside an absorbed fixed effect.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FeKeyAtom {
    Int(i64),
    FloatBits(u64),
    Str(String),
}

impl FeKeyAtom {
    /// Convert a non-missing [`StataValue`] into a canonical deterministic key atom.
    #[must_use]
    pub fn from_stata_value(val: &StataValue) -> Option<Self> {
        match val {
            StataValue::Numeric(StataNum::Finite(v)) => Self::from_number(*v),
            StataValue::Numeric(StataNum::Missing(_)) => None,
            StataValue::Str(s) => {
                if s.is_empty() {
                    None
                } else {
                    Some(Self::Str(s.clone()))
                }
            }
            StataValue::StrBytes(b) => {
                if b.is_empty() {
                    None
                } else {
                    Some(Self::Str(crate::byte_text::bytes_to_text(b).into_owned()))
                }
            }
            StataValue::StrL(v) => match v {
                crate::dataset::StrLValue::Text(s) => {
                    if s.is_empty() {
                        None
                    } else {
                        Some(Self::Str(s.clone()))
                    }
                }
                crate::dataset::StrLValue::Binary(b) => {
                    if b.is_empty() {
                        None
                    } else {
                        Some(Self::Str(crate::byte_text::bytes_to_text(b).into_owned()))
                    }
                }
            },
        }
    }

    fn from_number(v: f64) -> Option<Self> {
        if !v.is_finite() {
            return None;
        }
        if v.fract() == 0.0 && v >= (i64::MIN as f64) && v <= (i64::MAX as f64) {
            Some(Self::Int(v as i64))
        } else {
            let norm = if v == 0.0 { 0.0 } else { v };
            Some(Self::FloatBits(norm.to_bits()))
        }
    }

    /// [`Self::from_stata_value`] of the cell in `row`, without a copy of the value.
    pub(crate) fn from_cell(col: &ColumnData, row: usize) -> Option<Self> {
        match col {
            ColumnData::Str(col) => Some(Self::Str(str_cell_text(col, row)?.into_owned())),
            ColumnData::StrL(_) => Self::from_stata_value(&col.get(row)?),
            _ => match col.get_num(row)? {
                StataNum::Finite(v) => Self::from_number(v),
                StataNum::Missing(_) => None,
            },
        }
    }
}

/// The text by which [`FeKeyAtom::Str`] names a `str#` cell; `None` for an empty one.
fn str_cell_text(col: &FixedStrColumn, row: usize) -> Option<Cow<'_, str>> {
    let bytes = col.get_bytes(row).filter(|bytes| !bytes.is_empty())?;
    Some(match std::str::from_utf8(bytes) {
        Ok(text) => Cow::Borrowed(text),
        Err(_) => crate::byte_text::bytes_to_text(bytes),
    })
}

/// Stored absorbed fixed-effect estimates for one FE dimension (used by `areg`, `reghdfe`,
/// `ivreghdfe`, `ppmlhdfe`, and FE `logit` so `predict, d` and `predict, xbd` work even after
/// `sort`/`keep`/`drop` and on out-of-sample rows with seen FE levels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbsorbedFeEstimate {
    /// Group variable names defining this FE (e.g. `["firm"]` or `["firm", "year"]` for `firm#year`).
    pub group_vars: Vec<String>,
    /// Optional continuous slope variable for interacted FE (`firm#c.t`).
    pub slope_var: Option<String>,
    /// Optional dataset variable name if saved via `savefe` / `absorb(fe1=firm)`.
    pub saved_var: Option<String>,
    /// Estimated fixed effect (or slope) per observed group key.
    pub group_values: GroupEffects,
}

impl AbsorbedFeEstimate {
    /// Evaluate this absorbed FE's contribution on `dataset` row `row`.
    /// Returns `Ok(None)` if any key/slope variable is missing or the group key was unseen in estimation.
    pub fn evaluate_row(
        &self,
        dataset: &StataDataset,
        row: usize,
    ) -> Result<Option<f64>, SessionError> {
        let mut atoms = Vec::with_capacity(self.group_vars.len());
        for gvar in &self.group_vars {
            let var = dataset
                .variable(gvar)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {gvar} not found")))?;
            let Some(val) = var.data().get(row) else {
                return Ok(None);
            };
            let Some(atom) = FeKeyAtom::from_stata_value(&val) else {
                return Ok(None);
            };
            atoms.push(atom);
        }
        let key = FeGroupKey::Tuple(atoms);
        let Some(&coef) = self.group_values.get(&key) else {
            return Ok(None);
        };
        if let Some(svar) = &self.slope_var {
            let var = dataset
                .variable(svar)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {svar} not found")))?;
            let Some(StataNum::Finite(val)) = var.data().get_num(row) else {
                return Ok(None);
            };
            Ok(Some(coef * val))
        } else {
            Ok(Some(coef))
        }
    }
}

/// [`AbsorbedFeEstimate::evaluate_row`] for a loop over rows: a single group variable is looked up
/// by hash, without a key to build and search in every row.
pub(crate) struct AbsorbedFeRows<'a> {
    effect: &'a AbsorbedFeEstimate,
    dataset: &'a StataDataset,
    groups: GroupLookup<'a>,
}

enum GroupLookup<'a> {
    /// By the bits of the number.
    Number(&'a ColumnData, HashMap<u64, f64, FxBuildHasher>),
    Text(
        &'a FixedStrColumn,
        HashMap<Cow<'a, str>, f64, FxBuildHasher>,
    ),
    /// Several group variables, a slope, a `strL` variable, or one that is gone.
    ByKey,
}

/// The bits of `v`, the same ones for `0` and `-0`.
fn number_bits(v: f64) -> u64 {
    if v == 0.0 { 0.0f64 } else { v }.to_bits()
}

impl<'a> AbsorbedFeRows<'a> {
    pub(crate) fn new(effect: &'a AbsorbedFeEstimate, dataset: &'a StataDataset) -> Self {
        let column = match (effect.group_vars.as_slice(), &effect.slope_var) {
            ([name], None) => dataset.variable(name).map(|var| var.data()),
            _ => None,
        };
        let effects = &effect.group_values;
        let groups = match column {
            None | Some(ColumnData::StrL(_)) => GroupLookup::ByKey,
            Some(ColumnData::Str(col)) => GroupLookup::Text(col, effects.by_text()),
            Some(col) => GroupLookup::Number(col, effects.by_number()),
        };
        Self {
            effect,
            dataset,
            groups,
        }
    }

    pub(crate) fn evaluate_row(&self, row: usize) -> Result<Option<f64>, SessionError> {
        match &self.groups {
            GroupLookup::Number(col, effects) => Ok(match col.get_num(row) {
                Some(StataNum::Finite(v)) => effects.get(&number_bits(v)).copied(),
                _ => None,
            }),
            GroupLookup::Text(col, effects) => {
                Ok(str_cell_text(col, row).and_then(|text| effects.get(text.as_ref()).copied()))
            }
            GroupLookup::ByKey => self.effect.evaluate_row(self.dataset, row),
        }
    }
}

/// Order-invariant fingerprint of the estimation sample (`y`, active `X`, absorbed FE key,
/// and optional weight expression) used by `areg` `predict` (`d`, `xbd`, `residuals`) to return
/// `_rc = 459` when an estimation-sample observation has been dropped or modified, while remaining
/// invariant to `sort` and out-of-sample edits/drops.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AregSampleSignature {
    pub n_esample: usize,
    pub absorb_var: String,
    pub weight_expr: Option<String>,
    pub hash_sum: u64,
    pub hash_xor: u64,
}

/// The matrix with the degrees of freedom of every coefficient after `dfadjust`.
pub(crate) const ADJUSTED_DF: &str = "adj_df";

/// Where `extra_matrices` keeps `(X'WX)^{-1}` of an exact `regress`, `areg` or `xtreg, fe` fit, whose
/// `e(V)` is zero, for `predict, hat` and `test`. As in Stata it is not among the results: `e()` does
/// not list it, and `ereturn repost V` makes it zero.
pub(crate) const UNSCALED_INVERSE: &str = "(X'WX)^-1";

/// Marks in `macros` a record whose `e(V)` came with `ereturn post, noclear`, for `test`. `e()` does
/// not list it either.
pub(crate) const POSTED_VARIANCE: &str = "(posted V)";

/// Keeps in `scalars` the `e(df_r)` of the fit itself when `ereturn repost` takes over a new one.
/// `e()` does not list it either.
pub(crate) const FITTED_DF_R: &str = "(fitted df_r)";

/// Unified pure-Rust estimation result shared by `regress`, `areg`, `reghdfe`, `ivreg2`,
/// `ivreghdfe`, `ppmlhdfe`, `logit`, `predict`, `estimates store`/`restore`, and `estout`/`esttab`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EstimationResult {
    pub cmd: String,
    pub depvar: String,
    pub title: String,
    /// Ordered canonical Stata `(equation, term)` stripes (`len() == k`).
    pub stripes: Vec<(String, String)>,
    /// Coefficient vector `e(b)` (`len() == k`; `0.0` for base/omitted/collinear terms).
    #[serde(with = "crate::session::json_form::numbers")]
    pub b: Vec<f64>,
    /// Row-major `k × k` covariance matrix `e(V)` (`len() == k * k`; `0.0` rows/cols for omitted terms).
    #[serde(with = "crate::session::json_form::numbers")]
    pub v: Vec<f64>,
    /// `e()` scalar store (`N`, `df_m`, `df_r`, `rank`, `r2`, `r2_a`, `F`, `rss`, `mss`, `rmse`, etc.).
    pub scalars: BTreeMap<String, StataScalar>,
    /// `e()` macro store (`cmd`, `depvar`, `vce`, `vcetype`, `clustvar`, `wtype`, `wexp`, `predict`, etc.).
    pub macros: BTreeMap<String, String>,
    /// Optional auxiliary `e()` matrices beyond `e(b)` and `e(V)`.
    pub extra_matrices: BTreeMap<String, StataMatrix>,
    /// Original-dataset-aligned `e(sample)` boolean mask at fit time.
    pub esample: Vec<bool>,
    /// Reusable fitted design metadata for `predict` (even after `sort`/`keep`/`drop`).
    pub design: FittedDesignSpec,
    /// Optional absorbed fixed-effect estimates for `predict, d` / `xbd`.
    pub absorbed_fe: Vec<AbsorbedFeEstimate>,
    /// Optional grand constant offset absorbed into fixed effects (`reghdfe`/`ppmlhdfe` `d` shift).
    #[serde(with = "crate::session::json_form::number")]
    pub absorbed_constant_shift: f64,
    /// Response link for `predict`.
    pub prediction_link: PredictionLink,
    /// True when inference table uses Student-t (`df_r`), false when asymptotic z-normal.
    pub use_t_dist: bool,
    /// Optional order-invariant estimation-sample signature for `areg` postestimation verification.
    #[serde(default)]
    pub areg_sample_signature: Option<AregSampleSignature>,
    /// Optional fitted `ml` model specification paired with this `EstimationResult` so
    /// `estimates store`/`restore`, `estimates save`/`use`, and `predict`/`ml score` always
    /// resolve the exact model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ml_model: Option<Box<crate::estimation::ml::MlModelState>>,
    /// Optional fitted ANOVA Goodnight/Type III postestimation state paired with this
    /// `EstimationResult` so `test` after `anova` works identically after `sort`/`replace`/
    /// `drop`/`expand`/`clear`/`rename`/`estimates restore`/`estimates use` without rescanning
    /// the live dataset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anova_state: Option<Box<crate::estimation::anova::AnovaTestState>>,
}

impl EstimationResult {
    /// A copy without the sample and the columns of the data.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn without_data(&self) -> Self {
        Self {
            v: self.v.clone(),
            extra_matrices: self.extra_matrices.clone(),
            ..self.without_data_and_matrices()
        }
    }

    /// The same, also without `v` and the cells of the other matrices. No `..` here: whoever adds a
    /// field has to say whether it holds any of them.
    pub(crate) fn without_data_and_matrices(&self) -> Self {
        let others = self.extra_matrices.iter();
        Self {
            esample: Vec::new(),
            design: FittedDesignSpec {
                alias_snapshot: None,
                ..self.design.clone()
            },
            cmd: self.cmd.clone(),
            depvar: self.depvar.clone(),
            title: self.title.clone(),
            stripes: self.stripes.clone(),
            b: self.b.clone(),
            v: Vec::new(),
            scalars: self.scalars.clone(),
            macros: self.macros.clone(),
            extra_matrices: others
                .map(|(name, matrix)| (name.clone(), matrix.without_cells()))
                .collect(),
            absorbed_fe: self.absorbed_fe.clone(),
            absorbed_constant_shift: self.absorbed_constant_shift,
            prediction_link: self.prediction_link,
            use_t_dist: self.use_t_dist,
            areg_sample_signature: self.areg_sample_signature.clone(),
            ml_model: self.ml_model.clone(),
            anova_state: self.anova_state.clone(),
        }
    }

    /// Build `e(b)` as a `1 × k` [`StataMatrix`] with canonical Stata stripes.
    #[must_use]
    pub fn b_matrix(&self) -> StataMatrix {
        StataMatrix {
            rows: 1,
            cols: self.stripes.len(),
            row_stripes: vec![(String::new(), "y1".to_string())],
            col_stripes: self.stripes.clone(),
            values: self
                .b
                .iter()
                .map(|&x| {
                    if x.is_finite() {
                        MatrixCell::Finite(x)
                    } else {
                        MatrixCell::Missing(crate::session::StataMissing::Dot)
                    }
                })
                .collect(),
            notes: Default::default(),
        }
    }

    /// Build `e(V)` as a `k × k` [`StataMatrix`] with canonical Stata stripes.
    #[must_use]
    pub fn v_matrix(&self) -> StataMatrix {
        StataMatrix {
            rows: self.stripes.len(),
            cols: self.stripes.len(),
            row_stripes: self.stripes.clone(),
            col_stripes: self.stripes.clone(),
            values: self
                .v
                .iter()
                .map(|&x| {
                    if x.is_finite() {
                        MatrixCell::Finite(x)
                    } else {
                        MatrixCell::Missing(crate::session::StataMissing::Dot)
                    }
                })
                .collect(),
            notes: Default::default(),
        }
    }

    /// Whether `session` has these results, with names that may have notes.
    fn is_active_in(&self, session: &StataSession) -> bool {
        self.stripes.iter().any(|(_, name)| has_level(name))
            && session.estimation_to_compare().is_some_and(|before| {
                let mut pairs = before.b.iter().zip(&self.b);
                before.cmd == self.cmd
                    && before.stripes == self.stripes
                    && before.b.len() == self.b.len()
                    && pairs.all(|(a, b)| a.to_bits() == b.to_bits())
                    && before.macros.get("cmdline") == self.macros.get("cmdline")
                    && before.esample == self.esample
            })
    }

    /// Populate `session`'s `e()` store (`e(b)`, `e(V)`, scalars, macros, extra matrices),
    /// `e(sample)`, and `active_estimation`, and emit the Stata-like summary table to stdout
    /// (respecting `quietly`).
    pub fn publish_to_session(&self, session: &mut StataSession) -> Result<(), SessionError> {
        let level = crate::runtime::ado_spine::confidence_level(session);
        self.publish_to_session_at_level(session, level)
    }

    /// [`Self::publish_to_session`] with the confidence level of the command's `level(#)`
    /// option: it drives the displayed interval, `r(level)` and `r(table)`'s `crit`/`ll`/`ul`.
    pub fn publish_to_session_at_level(
        &self,
        session: &mut StataSession,
        level: f64,
    ) -> Result<(), SessionError> {
        self.publish_with_display(session, level, DisplayOptions::default())
    }

    /// [`Self::publish_to_session_at_level`] honoring the display options `noheader`,
    /// `notable` and `nocoef` (which also decide the `r()` results the display leaves).
    pub fn publish_with_display(
        &self,
        session: &mut StataSession,
        level: f64,
        display: DisplayOptions,
    ) -> Result<(), SessionError> {
        self.clone()
            .publish_owned_with_display(session, level, display)
    }

    /// Consuming version of [`Self::publish_with_display`] that moves `self` directly into
    /// `session` (zero `EstimationResult` clone) and captures an O(1) CoW [`DesignAliasSnapshot`]
    /// for lazy `margins` estimability instead of eagerly running `DesignAliases::compute`.
    pub fn publish_owned_with_display(
        self,
        session: &mut StataSession,
        level: f64,
        display: DisplayOptions,
    ) -> Result<(), SessionError> {
        self.publish_owned_with_display_and_sample_rows(session, level, display, None)
    }

    /// Variant of [`Self::publish_owned_with_display`] that supports deferred `e(sample)`
    /// materialization inside masked `by:` loops: when `session.defer_esample()` is
    /// active and `kept_rows` is provided with an empty `self.esample`, records only the group's
    /// kept row indices (`O(|group|)`) and defers full-length mask materialization until loop exit.
    pub(crate) fn publish_owned_with_display_and_sample_rows(
        mut self,
        session: &mut StataSession,
        level: f64,
        display: DisplayOptions,
        kept_rows: Option<&[usize]>,
    ) -> Result<(), SessionError> {
        // Detect replay-via-publish (`let Some(est) = session.active_estimation().cloned();
        // est.publish_owned_with_display(...)`) BEFORE populating `design.aliases`/`alias_snapshot`:
        // fresh fits (even identical consecutive re-fits) always enter with `aliases == None` and
        // either `alias_snapshot == None` or a freshly allocated `Arc`, whereas a cloned replay
        // carries the previously published `aliases` or identical `Arc` pointer.
        let is_replay_publish = self.cmd != "anova"
            && (self.design.aliases.is_some()
                || self
                    .design
                    .alias_snapshot
                    .as_ref()
                    .zip(
                        session
                            .estimation_to_compare()
                            .and_then(|p| p.design.alias_snapshot.as_ref()),
                    )
                    .is_some_and(|(a, b)| std::sync::Arc::ptr_eq(a, b)));

        // Black-box Stata 19.5: results that are shown again keep their notes, whatever has happened
        // to the data, and stay those of a file.
        let kept = (is_replay_publish && self.is_active_in(session)).then(|| {
            let notes = fit_notes(session, &[]);
            (notes, session.e_returns().is_from_file)
        });
        super::product_factor::settled()?;
        // `subpop(if e(sample))` is about the results that these replace.
        let unused = if self.design.columns.iter().any(|c| c.is_omitted) {
            super::margins::unused_in_survey(session, &self.macros)
        } else {
            Vec::new()
        };
        let e = session.e_returns_mut();
        e.clear();
        e.set_matrix("b", self.b_matrix());
        e.set_matrix("V", self.v_matrix());
        for (name, mat) in &self.extra_matrices {
            if name != UNSCALED_INVERSE {
                e.set_matrix(name.clone(), mat.clone());
            }
        }
        // Post in Stata's order (`: e(scalars)` lists posting order), then the rest sorted.
        let order = stata_scalar_posting_order(&self.cmd);
        for name in order {
            if let Some(val) = self.scalars.get(*name) {
                e.set_scalar((*name).to_string(), val.clone());
            }
        }
        for (name, val) in &self.scalars {
            if !order.contains(&name.as_str()) && name != FITTED_DF_R {
                e.set_scalar(name.clone(), val.clone());
            }
        }
        for (name, val) in &self.macros {
            if name != POSTED_VARIANCE {
                e.set_macro(name.clone(), val.clone());
            }
        }

        // `irr coeflegend`: the table holds the coefficients.
        let mut display = display;
        if display.eform && !is_replay_publish {
            let cmdline = self.macros.get("cmdline").map(String::as_str);
            display.eform = !parse_cmdline_etable_hints(&self.cmd, cmdline).legend;
        }

        let deferred = session.defer_esample() && self.esample.is_empty() && kept_rows.is_some();
        if let Some(rows) = kept_rows.filter(|_| deferred) {
            session.set_deferred_esample_rows(rows.to_vec());
            // Capture O(K) CoW column Arcs now (before `with_ts_columns` tears down temporary
            // time-series columns such as `L.x`) so `materialize_deferred_esample` can attach the
            // final `e(sample)` mask without losing `DesignAliases`, and mark every non-`anova`
            // published estimate so cloned replays are distinguished from fresh identical fits.
            let e_cmd = self
                .macros
                .get("cmd")
                .map_or(self.cmd.as_str(), String::as_str);
            let needs_margins_aliases = crate::estimation::margins::supports_standalone_margins(
                e_cmd,
                self.prediction_link,
            ) || matches!(e_cmd, "ologit" | "oprobit");
            if self.cmd != "anova"
                && self.design.aliases.is_none()
                && self.design.alias_snapshot.is_none()
            {
                let p = self.design.columns.len();
                if p == 0 {
                    if !needs_margins_aliases {
                        self.design.aliases =
                            Some(crate::estimation::estimability::DesignAliases {
                                active: Vec::new(),
                                omitted: Vec::new(),
                            });
                    }
                } else if !self.design.columns.iter().any(|c| c.is_omitted) {
                    self.design.aliases = Some(crate::estimation::estimability::DesignAliases {
                        active: (0..p).collect(),
                        omitted: Vec::new(),
                    });
                } else {
                    let alias_w = crate::estimation::estimability::capture_weights_for_estimation(
                        session,
                        e_cmd,
                        self.macros.get("wtype").map(String::as_str),
                        self.macros.get("wexp").map(String::as_str),
                    );
                    self.design.alias_snapshot =
                        crate::estimation::estimability::DesignAliasSnapshot::capture_columns_deferred(
                            &self.design,
                            session.dataset(),
                        )
                        .map(|snap| {
                            let snap = snap.with_weights(alias_w);
                            super::margins::with_absorbed_groups(snap, &self.macros, &unused, session)
                        });
                    if !needs_margins_aliases && self.design.alias_snapshot.is_none() {
                        self.design.aliases =
                            Some(crate::estimation::estimability::DesignAliases {
                                active: Vec::new(),
                                omitted: Vec::new(),
                            });
                    }
                }
            }
        } else {
            session.set_e_sample(Some(self.esample.clone()))?;
            // Capture the fitted design's estimation-time CoW columns in O(K) Arc clones so `margins`
            // (or `estimates save`) can compute exact `DesignAliases` lazily, while staying immune to
            // later dataset edits, and mark every non-`anova` published estimate for replay detection.
            let e_cmd = self
                .macros
                .get("cmd")
                .map_or(self.cmd.as_str(), String::as_str);
            let needs_margins_aliases = crate::estimation::margins::supports_standalone_margins(
                e_cmd,
                self.prediction_link,
            ) || matches!(e_cmd, "ologit" | "oprobit");
            if self.cmd != "anova"
                && self.design.aliases.is_none()
                && self.design.alias_snapshot.is_none()
            {
                let p = self.design.columns.len();
                if p == 0 {
                    if !needs_margins_aliases {
                        self.design.aliases =
                            Some(crate::estimation::estimability::DesignAliases {
                                active: Vec::new(),
                                omitted: Vec::new(),
                            });
                    }
                } else if !self.design.columns.iter().any(|c| c.is_omitted) {
                    self.design.aliases = Some(crate::estimation::estimability::DesignAliases {
                        active: (0..p).collect(),
                        omitted: Vec::new(),
                    });
                } else {
                    let alias_w = crate::estimation::estimability::capture_weights_for_estimation(
                        session,
                        e_cmd,
                        self.macros.get("wtype").map(String::as_str),
                        self.macros.get("wexp").map(String::as_str),
                    );
                    self.design.alias_snapshot =
                        crate::estimation::estimability::DesignAliasSnapshot::capture(
                            &self.design,
                            session.dataset(),
                            &self.esample,
                        )
                        .map(|snap| {
                            let snap = snap.with_weights(alias_w);
                            super::margins::with_absorbed_groups(
                                snap,
                                &self.macros,
                                &unused,
                                session,
                            )
                        });
                    if !needs_margins_aliases && self.design.alias_snapshot.is_none() {
                        self.design.aliases =
                            Some(crate::estimation::estimability::DesignAliases {
                                active: Vec::new(),
                                omitted: Vec::new(),
                            });
                    }
                }
            }
        }
        // `anova` and others do not keep their data: look the notes of the names up now.
        if !deferred && !is_replay_publish && self.design.alias_snapshot.is_none() {
            let notes = find_notes(session, &self.stripes, session.e_sample());
            session.e_returns_mut().fit_notes = notes.into();
        }
        // Black-box Stata 19.5: `ivreghdfe` sets the names by hand if it absorbs effects.
        if self.cmd == "ivreghdfe" && self.macros.contains_key("absvars") {
            session.e_returns_mut().fit_notes = NameNotes::Lost.into();
        }
        if let Some((notes, is_from_file)) = kept {
            let e = session.e_returns_mut();
            e.fit_notes = notes.into();
            e.is_from_file = is_from_file;
        }
        let level = self.post_table_r_results_for_cmd(
            session,
            self.cmd.as_str(),
            level,
            display,
            false,
            is_replay_publish,
        );

        session.set_active_estimation(Some(self));
        let fit = session.active_estimation();
        let lines = fit.map(|fit| fit.shown(session, &fit.cmd, level, display));
        for line in lines.unwrap_or_default() {
            session.write_output_line(&line);
        }
        session.set_last_rc(0);
        Ok(())
    }

    /// Replay an already-posted estimation table under `table_cmd` (e.g. `regress` replaying
    /// `regress`/`anova`/`areg`/`rreg`/`prais`/`xtreg, fe`) synced from the live `e(b)`, `e(V)`,
    /// `e(df_r)`, and header `e()` results (so `ereturn repost` changes take effect immediately)
    /// without clearing `e()`, mutating `e(sample)`, or failing if the dataset changed.
    pub fn replay_display_as(
        &self,
        session: &mut StataSession,
        table_cmd: &str,
        level: f64,
        display: DisplayOptions,
    ) -> Result<(), SessionError> {
        let mut live = self.clone();
        {
            let e = session.e_returns();
            if let (Some(b_mat), Some(v_mat)) = (e.get_matrix("b"), e.get_matrix("V"))
                && b_mat.rows == 1
                && b_mat.values.len() == b_mat.cols
                && b_mat.col_stripes.len() == b_mat.cols
                && v_mat.rows == b_mat.cols
                && v_mat.cols == b_mat.cols
                && v_mat.values.len() == b_mat.cols * b_mat.cols
            {
                let k = b_mat.cols;
                live.b = b_mat
                    .values
                    .iter()
                    .map(|c| match c {
                        MatrixCell::Finite(v) => *v,
                        MatrixCell::Missing(_) => f64::NAN,
                    })
                    .collect();
                live.stripes = b_mat.col_stripes.clone();
                live.v = v_mat
                    .values
                    .iter()
                    .map(|c| match c {
                        MatrixCell::Finite(v) => *v,
                        MatrixCell::Missing(_) => f64::NAN,
                    })
                    .collect();
                if live.design.columns.len() != k {
                    live.design.columns.clear();
                }
                for (i, col) in live.design.columns.iter_mut().enumerate() {
                    let b_nz = live.b.get(i).is_some_and(|v| v.is_finite() && *v != 0.0);
                    let v_pos = live
                        .v
                        .get(i * k + i)
                        .is_some_and(|v| v.is_finite() && *v > 0.0);
                    if b_nz || v_pos {
                        col.is_omitted = false;
                    }
                }
            }
            for key in ["df_r", "N", "df_m", "F", "r2", "r2_a", "rmse"] {
                if let Some(val) = e.get_scalar(key) {
                    live.scalars.insert(key.to_string(), val.clone());
                } else {
                    live.scalars.remove(key);
                }
            }
            for key in ["vcetype", "depvar", "prefix"] {
                if let Some(val) = e.get_macro(key) {
                    live.macros.insert(key.to_string(), val.to_string());
                    if key == "depvar" {
                        live.depvar = val.to_string();
                    }
                } else {
                    live.macros.remove(key);
                }
            }
            if table_cmd == "regress" {
                live.use_t_dist = live.scalar_f64("df_r").is_some();
            }
        }
        let level =
            live.post_table_r_results_for_cmd(session, table_cmd, level, display, true, false);
        for line in live.shown(session, table_cmd, level, display) {
            session.write_output_line(&line);
        }
        session.set_last_rc(0);
        Ok(())
    }

    /// The `r()` results Stata's coefficient-table display leaves after these estimation
    /// commands, replacing every earlier `r()` result (whether or not the table is shown):
    /// the 9-row `r(table)`, `r(level)` and `r(k_eform)`, plus the table-layout results
    /// `r(PT_has_cnotes)`, `r(PT_has_legend)` and `r(PT_k_ctitles)` (two column-title rows
    /// under a VCE banner such as `Robust`) when the table is actually displayed.
    ///
    /// Black-box Stata 19.5: `notable` / `nocoef` never build the table, so `r(table)` and
    /// `r(level)` are absent (`e()` is unaffected). `regress` then leaves `r()` empty;
    /// `probit` / `logit` leave only `r(is_svysum) = 0`, and so do `mean` / `areg` when the
    /// output is displayed.
    fn post_table_r_results_for_cmd(
        &self,
        session: &mut StataSession,
        cmd_name: &str,
        level: f64,
        display: DisplayOptions,
        is_replay: bool,
        is_replay_publish: bool,
    ) -> f64 {
        let shown = session.output_enabled();
        let session_level = crate::runtime::ado_spine::confidence_level(session);
        let explicit_level_parsed =
            take_last_explicit_level().is_some_and(|lv| (lv - level).abs() < 1e-9);
        let cmdline = self
            .macros
            .get("cmdline")
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty());
        let hints = parse_cmdline_etable_hints(cmd_name, cmdline);
        let is_any_replay = is_replay || is_replay_publish;
        let svy = self
            .macros
            .get("prefix")
            .is_some_and(|prefix| prefix == "svy");
        let is_session_level_aware = !svy
            && matches!(
                cmd_name,
                "regress" | "mean" | "proportion" | "total" | "bootstrap" | "margins"
            );
        // Most estimators pass the default 95 when `level()` was not given: the session's level
        // (`set level`) applies then, on bare replays (`is_replay || is_replay_publish`) without an
        // explicit `level()` option and on fresh fits whose `e(cmdline)` has none.
        let level = if !is_session_level_aware
            && !explicit_level_parsed
            && (level - DEFAULT_CONFIDENCE_LEVEL).abs() < 1e-9
            && (session_level - DEFAULT_CONFIDENCE_LEVEL).abs() > 1e-9
            && (is_any_replay || !hints.has_explicit_level)
        {
            session_level
        } else {
            level
        };
        let effective_notable = display.notable || (!is_any_replay && hints.notable);
        let effective_eform = display.eform || (!is_any_replay && hints.eform);
        let effective_eform_title = if !is_any_replay {
            hints.eform_title
        } else {
            None
        };
        let effective_vsquish = !is_any_replay && hints.vsquish;

        // The `svy` prefix posts its table all the same, except for the summary commands.
        let summary = matches!(cmd_name, "mean" | "total");
        let is_table_command = TABLE_COMMANDS.contains(&cmd_name);
        if display.notable && (!svy || summary || !is_table_command)
            || effective_notable && is_table_command && !svy
        {
            let svysum = match cmd_name {
                "regress" | "xtreg" => false,
                "probit" | "logit" | "logistic" | "ologit" | "oprobit" | "mlogit" | "fracreg" => {
                    true
                }
                _ => shown,
            };
            session.clear_displayed_etable();
            let r = session.r_returns_mut();
            r.clear();
            if svysum {
                let value = f64::from(u8::from(cmd_name == "total" || svy));
                r.set_scalar("is_svysum", StataScalar::from_f64(value));
            }
            return level;
        }
        let etable_state = if cmd_name == "anova" || effective_notable {
            None
        } else {
            let snapshot_est = if shown {
                let mut snap = self.clone();
                snap.esample.clear();
                snap.design.alias_snapshot = None;
                Some(Box::new(snap))
            } else {
                None
            };
            Some(crate::session::DisplayedEtable::Estimation {
                cmd: cmd_name.to_string(),
                level,
                eform: effective_eform,
                eform_title: effective_eform_title,
                vsquish: effective_vsquish,
                beta: false,
                shown,
                replayed_est: snapshot_est,
            })
        };
        // A narrow set of estimators (`sureg`, `reg3`, `streg`, `meglm`/`xtmelogit`, and
        // `mixed`/`me*` replay) perform exactly one post-publish `r_returns_mut()` update after
        // `publish_*`/`replay_display_as` returns; preserve `displayed_etable` across that single
        // immediate call while still clearing it on any subsequent command's `r()` mutation.
        let post_publish_r_grace = if etable_state.is_some()
            && (matches!(
                cmd_name,
                "sureg" | "reg3" | "streg" | "meglm" | "xtmelogit" | "mixed" | "xtmixed"
            ) || (is_replay
                && matches!(
                    cmd_name,
                    "melogit" | "meologit" | "meoprobit" | "mepoisson" | "menbreg" | "metobit"
                ))) {
            1
        } else {
            0
        };
        if !is_table_command {
            if cmd_name == "xtpcse" && !is_any_replay {
                // It shows a table of its own and leaves only the time step behind.
                let delta = crate::dataset::ts_ops::ts_delta(session.dataset());
                let r = session.r_returns_mut();
                r.clear();
                r.set_scalar("tdelta", StataScalar::from_f64(delta));
            }
            session.set_displayed_etable_with_r_grace(etable_state, post_publish_r_grace);
            return level;
        }
        let banner = self
            .macros
            .get("vcetype")
            .is_some_and(|v| !v.trim().is_empty());
        let table = self.displayed_table(cmd_name, level, effective_eform);
        let k_eform = if matches!(cmd_name, "mlogit" | "mprobit" | "var" | "stcox") {
            self.equation_names().len() as f64
        } else {
            1.0
        };
        let r = session.r_returns_mut();
        r.clear();
        r.set_matrix("table", table);
        r.set_scalar("level", StataScalar::from_f64(level));
        r.set_scalar("k_eform", StataScalar::from_f64(k_eform));
        // `anova` displays its own table, so its coefficient table leaves no layout results.
        if shown && cmd_name != "anova" {
            r.set_scalar("PT_has_cnotes", StataScalar::from_f64(0.0));
            r.set_scalar("PT_has_legend", StataScalar::from_f64(0.0));
            r.set_scalar(
                "PT_k_ctitles",
                StataScalar::from_f64(if banner { 2.0 } else { 1.0 }),
            );
        }
        session.set_displayed_etable_with_r_grace(etable_state, post_publish_r_grace);
        level
    }

    /// The lines on screen: the header and the table, whose numbers are those of `r(table)`.
    fn shown(
        &self,
        session: &StataSession,
        cmd: &str,
        level: f64,
        display: DisplayOptions,
    ) -> Vec<String> {
        let mut lines = Vec::new();
        if !session.output_enabled() {
            return lines;
        }
        if !display.noheader {
            lines = self.header_lines();
        }
        if !display.notable && !coefficient_table::is_shown_later(&self.cmd) {
            let stored = TABLE_COMMANDS.contains(&cmd);
            // Another command leaves `r()` as it was: nobody is noted who does not need it.
            let stored = stored.then(|| session.r_returns().get_matrix("table"));
            let table = match stored.flatten() {
                Some(table) => std::borrow::Cow::Borrowed(table),
                None => std::borrow::Cow::Owned(self.displayed_table(cmd, level, display.eform)),
            };
            let style = Style::default();
            lines.push(String::new());
            lines.extend(fit_lines(session, self, &table, level, style));
        }
        lines
    }

    /// The printed table without its header.
    pub(super) fn table_lines(&self, session: &StataSession, level: f64) -> Vec<String> {
        let table = self.displayed_table(&self.cmd, level, false);
        fit_lines(session, self, &table, level, Style::default())
    }

    /// The title, the number of observations and how well the model fits.
    pub(super) fn header_lines(&self) -> Vec<String> {
        let scalar = |name: &str| self.scalar_f64(name);
        let n_obs = scalar("N").unwrap_or(0.0);
        let model = self.macros.get("model").map(String::as_str);
        if let ("xtreg", Some(model @ ("fe" | "re" | "be"))) = (self.cmd.as_str(), model) {
            return self.panel_header(model);
        }
        let mut lines = vec![format!(
            "{:<44} Number of obs   = {n_obs:>10.0}",
            self.title
        )];
        if let (Some(dm), Some(dr), Some(f)) = (scalar("df_m"), scalar("df_r"), scalar("F")) {
            let test = format!("F({dm:>3.0}, {dr:>6.0})");
            lines.push(format!("{:<44} {test}   = {f:>10.2}", ""));
        }
        for (name, value) in [("R-squared", "r2"), ("Adj R-squared", "r2_a")] {
            lines.extend(scalar(value).map(|x| format!("{:<44} {name:<15} = {x:>10.4}", "")));
        }
        let rmse = scalar("rmse").map(|x| show(x, "%10.5g"));
        lines.extend(rmse.map(|x| format!("{:<44} Root MSE        = {x:>10}", "")));
        lines
    }

    /// The header of `xtreg, fe`, `re` and `be`. The test is about `e(df_b)` coefficients:
    /// `e(df_m)` of `fe` counts the panels, too.
    fn panel_header(&self, model: &str) -> Vec<String> {
        let value = |name: &str| self.scalar_f64(name).unwrap_or(f64::NAN);
        let row = |left: String, name: String, x: f64, format: &str| {
            format!("{left:<48}{name:<18}= {:>10}", show(x, format))
        };
        let count = |left: String, name: &str, scalar: &str| {
            row(left, name.to_string(), value(scalar), "%10.0fc")
        };
        let variable = self.macros.get("ivar").map_or("", String::as_str);
        let mut lines = vec![
            count(self.title.clone(), "Number of obs", "N"),
            count(
                format!("Group variable: {variable}"),
                "Number of groups",
                "N_g",
            ),
            String::new(),
            format!("{:<48}Obs per group:", "R-squared:"),
        ];
        let shares = [
            ("Within", "w", "min"),
            ("Between", "b", "avg"),
            ("Overall", "o", "max"),
        ];
        for (name, share, size) in shares {
            let share = show(value(&format!("r2_{share}")), "%6.4f");
            let format = if size == "avg" { "%10.1fc" } else { "%10.0fc" };
            let size_of = show(value(&format!("g_{size}")), format);
            let left = format!("     {name:<7} = {share}");
            lines.push(format!("{left:<62}{size} = {size_of:>10}"));
        }
        lines.push(String::new());
        let [f, df_r] = [value("F"), value("df_r")];
        let (test, x, p) = match model {
            // The bootstrap has no residual degrees of freedom.
            "fe" | "be" if df_r.is_nan() => {
                let test = ["Wald chi2", "Wald chi"][usize::from(model == "be")];
                let k = value(if model == "fe" { "df_b" } else { "df_m" });
                (format!("{test}({k:.0})"), value("chi2"), "Prob > chi2")
            }
            "re" => (
                format!("Wald chi2({:.0})", value("df_m")),
                value("chi2"),
                "Prob > chi2",
            ),
            "fe" => (format!("F({:.0}, {df_r:.0})", value("df_b")), f, "Prob > F"),
            _ => (format!("F({:.0},{df_r:.0})", value("df_m")), f, "Prob > F"),
        };
        let note = match model {
            "re" => "corr(u_i, X) = 0 (assumed)".to_string(),
            "fe" => format!("corr(u_i, Xb) = {}", show(value("corr"), "%6.4f")),
            _ => format!(
                "sd(u_i + avg(e_i.)) = {}",
                show(value("rmse"), "%9.0g").trim()
            ),
        };
        lines.push(row(String::new(), test, x, "%10.2f"));
        lines.push(row(note, p.to_string(), value("p"), "%10.4f"));
        lines
    }

    /// The degrees of freedom of column `i`: `df_r`, or its own after `dfadjust`.
    fn column_df(&self, i: usize, df_r: Option<f64>) -> Option<f64> {
        let adjusted = self.extra_matrices.get(ADJUSTED_DF);
        match adjusted.map(|matrix| matrix.values.get(i)) {
            None => df_r,
            Some(Some(MatrixCell::Finite(df))) => Some(*df),
            // Black-box Stata 19.5: without its own, the coefficient gets the normal distribution.
            _ => None,
        }
    }

    fn scalar_f64(&self, key: &str) -> Option<f64> {
        match self.scalars.get(key) {
            Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
            _ => None,
        }
    }

    /// The two-sided critical value at `level`%: Student-t on `df_r` degrees of freedom for
    /// t-based tables (missing, `None`, when `df_r` is zero), else the standard normal.
    fn critical_value(&self, level: f64, df_r: Option<f64>) -> Option<f64> {
        if self.use_t_dist
            && let Some(df) = df_r
        {
            if df <= 0.0 {
                return None;
            }
            return cached_inv_t_tail(df, tail_at_level(level));
        }
        Some(normal_critical_value(level))
    }

    /// Stata's 9-row `r(table)` (`b se t|z pvalue ll ul df crit eform`) at `level`%, with
    /// `e(b)`'s column stripes. A coefficient without positive variance (omitted, base, or a
    /// degenerate fit) keeps its `b` and shows `.` for `se` through `ul`.
    #[must_use]
    pub fn coefficient_table(&self, level: f64) -> StataMatrix {
        self.coefficient_table_with_eform(level, false)
    }

    /// Whether `r(table)` has no estimate in column `i`. Black-box Stata 19.5: `mean` and `total`
    /// have none for a group whose weights are all zero (`e(error)` = 3), where `e(b)` has a zero.
    pub(crate) fn is_unweighted(cmd: &str, errors: Option<&StataMatrix>, i: usize) -> bool {
        let error = errors.and_then(|errors| errors.values.get(i));
        matches!(cmd, "mean" | "total")
            && matches!(error, Some(MatrixCell::Finite(code)) if *code == 3.0)
    }

    /// Stata's 9-row `r(table)` with optional exponentiated form (`eform = true` for `stcox`
    /// hazard ratios and `logit, or` odds ratios: `b = exp(b)`, `se = exp(b) * se`, `ll/ul =
    /// exp(b +/- crit * se)`, `eform = 1`, omitted/base `b = 1` with missing `se..ul`).
    #[must_use]
    pub fn coefficient_table_with_eform(&self, level: f64, eform: bool) -> StataMatrix {
        let k = self.stripes.len();
        // A t table without `e(df_r)` (never posted by these commands) falls back to z.
        let t_df = if self.use_t_dist {
            self.scalar_f64("df_r")
        } else {
            None
        };
        let cell = |v: Option<f64>| match v {
            Some(x) if x.is_finite() => MatrixCell::Finite(x),
            _ => MatrixCell::Missing(crate::session::StataMissing::Dot),
        };
        let mut values = vec![MatrixCell::Missing(crate::session::StataMissing::Dot); 9 * k];
        for i in 0..k {
            let t_df = self.column_df(i, t_df);
            let crit = self.critical_value(level, t_df);
            let is_cut_aux = matches!(self.cmd.as_str(), "ologit" | "oprobit")
                && self.stripes[i].0 == "/"
                && self.stripes[i].1.starts_with("cut");
            let eq = self.stripes[i].0.as_str();
            let is_sure_zero = eq == "inflate" && matches!(self.cmd.as_str(), "zinb" | "zip");
            let is_cut = self.cmd == "xtologit" && eq != self.depvar;
            let col_eform = eform && !matches!(eq, "/" | "lnalpha") && !is_sure_zero && !is_cut;
            let unweighted = Self::is_unweighted(&self.cmd, self.extra_matrices.get("error"), i);
            let b = self.b.get(i).copied().filter(|_| !unweighted);
            let b = b.unwrap_or(f64::NAN);
            let var = self.v.get(i * k + i).copied().unwrap_or(f64::NAN);
            let se = (var > 0.0 && var.is_finite()).then(|| var.sqrt());
            let stat = se.map(|s| b / s);
            let p = stat.and_then(|t| {
                if self.use_t_dist && t_df.is_some_and(|df| df <= 0.0) {
                    None
                } else {
                    Some(self.two_sided_pvalue(t, t_df))
                }
            });
            let (ll, ul) = match (se, crit) {
                (Some(s), Some(c)) => (Some(b - c * s), Some(b + c * s)),
                _ => (None, None),
            };
            if col_eform {
                let eb = b.exp();
                values[i] = cell(Some(eb));
                values[k + i] = cell(se.map(|s| eb * s));
                values[2 * k + i] = cell(stat);
                values[3 * k + i] = cell(p);
                values[4 * k + i] = cell(ll.map(f64::exp));
                values[5 * k + i] = cell(ul.map(f64::exp));
            } else {
                values[i] = cell(Some(b));
                values[k + i] = cell(se);
                if is_cut_aux {
                    values[2 * k + i] = MatrixCell::Missing(crate::session::StataMissing::B);
                    values[3 * k + i] = MatrixCell::Missing(crate::session::StataMissing::B);
                } else {
                    values[2 * k + i] = cell(stat);
                    values[3 * k + i] = cell(p);
                }
                values[4 * k + i] = cell(ll);
                values[5 * k + i] = cell(ul);
            }
            values[6 * k + i] = cell(t_df);
            values[7 * k + i] = cell(crit);
            values[8 * k + i] = MatrixCell::Finite(if col_eform { 1.0 } else { 0.0 });
        }
        let stat_name = if self.use_t_dist { "t" } else { "z" };
        let row_names = [
            "b", "se", stat_name, "pvalue", "ll", "ul", "df", "crit", "eform",
        ];
        StataMatrix {
            rows: 9,
            cols: k,
            row_stripes: row_names
                .iter()
                .map(|n| (String::new(), (*n).to_string()))
                .collect(),
            col_stripes: self.stripes.clone(),
            values,
            notes: Default::default(),
        }
    }

    /// The distinct equation names of `e(b)`, in order.
    fn equation_names(&self) -> Vec<&str> {
        let mut eqs: Vec<&str> = self.stripes.iter().map(|(eq, _)| eq.as_str()).collect();
        eqs.dedup();
        eqs
    }

    /// The `r(table)` Stata posts when it displays this model: the Wald table of `e(b)`, in which
    /// ancillary scale parameters have no test (`.b` in the statistic and p-value rows) and
    /// variances a log-scale interval, then one column for every function of the ancillary
    /// parameters that the display adds (see [`Self::derived_params`]).
    pub(super) fn displayed_table(&self, cmd: &str, level: f64, eform: bool) -> StataMatrix {
        const NO_TEST: MatrixCell = MatrixCell::Missing(crate::session::StataMissing::B);
        let mut table = self.coefficient_table_with_eform(level, eform);
        let k = self.stripes.len();
        let crit = match table.values.get(7 * k) {
            Some(MatrixCell::Finite(c)) => *c,
            _ => f64::NAN,
        };
        for (j, (eq, name)) in self.stripes.iter().enumerate() {
            let log_interval = (eq == "/" && name.starts_with("var("))
                || (cmd == "xtreg" && matches!(eq.as_str(), "sigma_u" | "sigma_e"))
                || (cmd == "xtologit" && eq == "sigma2_u");
            if log_interval
                || (cmd == "xtologit" && *eq != self.depvar)
                || (eq == "/"
                    && cmd != "zinb"
                    && matches!(
                        name.as_str(),
                        "lnalpha" | "lndelta" | "lnsig2u" | "ln_r" | "ln_s"
                    ))
            {
                table.values[2 * k + j] = NO_TEST;
                table.values[3 * k + j] = NO_TEST;
            }
            if log_interval {
                let (b, se) = self.estimate(j);
                let half = if b > 0.0 { crit * se / b } else { f64::NAN };
                // Black-box: `xtologit` leaves out both limits if the upper one overflows.
                let overflows = cmd == "xtologit" && half.exp().is_infinite();
                let half = if overflows { f64::NAN } else { half };
                table.values[4 * k + j] = finite_cell(b * (-half).exp());
                table.values[5 * k + j] = finite_cell(b * half.exp());
            }
        }
        if let ("arima", Some(j)) = (cmd, k.checked_sub(1)) {
            // Black-box: the test of sigma against 0 is one-sided, and its interval ends there.
            for row in [3, 4] {
                if let MatrixCell::Finite(value) = &mut table.values[row * k + j] {
                    *value = [0.5 * *value, value.max(0.0)][row - 3];
                }
            }
        }
        let derived = self.derived_params(cmd, crit);
        if derived.is_empty() {
            return table;
        }
        let mut values = Vec::with_capacity(9 * (k + derived.len()));
        for row in 0..9 {
            values.extend_from_slice(&table.values[row * k..(row + 1) * k]);
            values.extend(derived.iter().map(|d| match row {
                0 => finite_cell(d.b),
                1 => finite_cell(d.se),
                2 | 3 => NO_TEST,
                4 => finite_cell(d.interval.0),
                5 => finite_cell(d.interval.1),
                8 => MatrixCell::Finite(0.0),
                _ => table.values[row * k],
            }));
        }
        table.values = values;
        table.cols += derived.len();
        // The `rho` of `xtreg, mle` is a function of two parameters.
        let group = if cmd == "xtreg" {
            "_diparm2"
        } else {
            "_diparm1"
        };
        table
            .col_stripes
            .extend(derived.into_iter().map(|d| (group.to_string(), d.name)));
        table
    }

    /// Coefficient `j` and its standard error (NaN without a positive variance).
    fn estimate(&self, j: usize) -> (f64, f64) {
        let var = self.covariance(j, j);
        let se = if var > 0.0 { var.sqrt() } else { f64::NAN };
        (self.b.get(j).copied().unwrap_or(f64::NAN), se)
    }

    fn covariance(&self, i: usize, j: usize) -> f64 {
        let k = self.stripes.len();
        self.v.get(i * k + j).copied().unwrap_or(f64::NAN)
    }

    /// The functions of ancillary parameters that a coefficient table reports below them, with
    /// delta-method standard errors. A function of one parameter takes that parameter's
    /// transformed interval; `lambda` a symmetric one and `rho` of `xtreg, mle` a probit-scale one.
    fn derived_params(&self, cmd: &str, crit: f64) -> Vec<DerivedParam> {
        let one = |j: usize, name: &str, f: &dyn Fn(f64) -> f64, slope: &dyn Fn(f64) -> f64| {
            let (b, se) = self.estimate(j);
            DerivedParam {
                name: name.to_string(),
                b: f(b),
                se: slope(b) * se,
                interval: (f(b - crit * se), f(b + crit * se)),
            }
        };
        // The standard error of a function of parameters `j - 1` and `j` with these slopes.
        let two = |j: usize, g0: f64, g1: f64| {
            (g0 * g0 * self.covariance(j - 1, j - 1)
                + g1 * g1 * self.covariance(j, j)
                + 2.0 * g0 * g1 * self.covariance(j - 1, j))
            .sqrt()
        };
        let exp = |j: usize, name: &str| one(j, name, &f64::exp, &f64::exp);
        let tanh = |j: usize, name: &str| one(j, name, &f64::tanh, &|t| 1.0 - t.tanh().powi(2));
        let eqs = self.equation_names();
        let mut out = Vec::new();
        for (j, (eq, name)) in self.stripes.iter().enumerate() {
            let b = self.estimate(j).0;
            match (cmd, eq.as_str()) {
                // With `het()` sigma varies by observation and is not shown.
                ("intreg", "lnsigma") if !self.macros.contains_key("het") => {
                    out.push(exp(j, "sigma"));
                }
                ("xtreg" | "xttobit", "sigma_e" | "/") if j > 0 && name != "sigma_u" => {
                    let su = self.b[j - 1];
                    let total = su * su + b * b;
                    let rho = su * su / total;
                    let slope = 2.0 * su * b / total.powi(2);
                    let se = two(j, slope * b, -slope * su);
                    let interval = match Normal::new(0.0, 1.0) {
                        Ok(n) if rho > 0.0 && rho < 1.0 => {
                            let z = n.inverse_cdf(rho);
                            let half = crit * se / n.pdf(z);
                            (n.cdf(z - half), n.cdf(z + half))
                        }
                        _ => (f64::NAN, f64::NAN),
                    };
                    out.push(DerivedParam {
                        name: "rho".to_string(),
                        b: rho,
                        se: if se > 0.0 { se } else { f64::NAN },
                        interval,
                    });
                }
                ("ivprobit", "/") => {
                    // `athrho3_1` is the correlation of the third and the first equation's errors.
                    let of = |i: &str| Some(*eqs.get(i.parse::<usize>().ok()?.checked_sub(1)?)?);
                    let pair = name.strip_prefix("athrho").and_then(|s| s.split_once('_'));
                    if let Some((hi, lo)) = pair.and_then(|(hi, lo)| Some((of(hi)?, of(lo)?))) {
                        out.push(tanh(j, &format!("corr(e.{hi},e.{lo})")));
                    } else if let Some(eq) = name.strip_prefix("lnsigma").and_then(of) {
                        out.push(exp(j, &format!("sd(e.{eq})")));
                    }
                }
                ("zinb", "lnalpha") => out.push(exp(j, "alpha")),
                (_, "/") => {
                    if let Some(suffix) = name.strip_prefix("athrho") {
                        out.push(tanh(j, &format!("rho{suffix}")));
                    } else if let Some(suffix) = name.strip_prefix("lnsigma") {
                        out.push(exp(j, &format!("sigma{suffix}")));
                        if j > 0 && self.stripes[j - 1].1 == format!("athrho{suffix}") {
                            let (rho, sigma) = (self.b[j - 1].tanh(), b.exp());
                            let lambda = rho * sigma;
                            let se = two(j, (1.0 - rho * rho) * sigma, lambda);
                            out.push(DerivedParam {
                                name: format!("lambda{suffix}"),
                                b: lambda,
                                se,
                                interval: (lambda - crit * se, lambda + crit * se),
                            });
                        }
                    } else if name == "lnsig2u" {
                        let sd = |t: f64| (0.5 * t).exp();
                        out.push(one(j, "sigma_u", &sd, &|t| 0.5 * sd(t)));
                        // The latent index's own error variance: logistic or standard normal.
                        let own = match cmd {
                            "xtlogit" => std::f64::consts::PI.powi(2) / 3.0,
                            "xtprobit" => 1.0,
                            _ => continue,
                        };
                        let rho = |t: f64| 1.0 / (1.0 + own * (-t).exp());
                        out.push(one(j, "rho", &rho, &|t| rho(t) * (1.0 - rho(t))));
                    } else if let "lnalpha" | "lndelta" | "ln_r" | "ln_s" = name.as_str() {
                        out.push(exp(
                            j,
                            name.trim_start_matches("ln").trim_start_matches('_'),
                        ));
                    }
                }
                _ => {}
            }
        }
        out
    }

    fn two_sided_pvalue(&self, stat: f64, df_r: Option<f64>) -> f64 {
        if !stat.is_finite() {
            return f64::NAN;
        }
        let df = if self.use_t_dist {
            df_r.filter(|df| *df > 0.0)
        } else {
            None
        };
        two_sided_tail(stat, df)
    }
}

/// One column that a coefficient table adds for a function of the ancillary parameters.
struct DerivedParam {
    name: String,
    b: f64,
    se: f64,
    interval: (f64, f64),
}

/// A matrix cell holding `v`, or `.` when it is not finite.
fn finite_cell(v: f64) -> MatrixCell {
    if v.is_finite() {
        MatrixCell::Finite(v)
    } else {
        MatrixCell::Missing(crate::session::StataMissing::Dot)
    }
}

type TInvCache = ([(u64, u64, Option<f64>); 16], usize);

fn cached_inv_t_tail(df: f64, tail: f64) -> Option<f64> {
    use std::cell::RefCell;
    const CAP: usize = 16;
    thread_local! {
        static CACHE: RefCell<TInvCache> =
            const { RefCell::new(([(0, 0, None); CAP], 0)) };
    }
    let key = (tail.to_bits(), df.to_bits());
    CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (entries, cursor) = &mut *guard;
        for &(k0, k1, val) in entries.iter() {
            if k0 == key.0 && k1 == key.1 && val.is_some() {
                return val;
            }
        }
        let val = crate::runtime::expr_ext::eval_inv_t_tail_pub(df, tail);
        if val.is_some() {
            let slot = *cursor % CAP;
            entries[slot] = (key.0, key.1, val);
            *cursor = cursor.wrapping_add(1);
        }
        val
    })
}

/// The share of a distribution above the upper limit of a `level`% confidence interval. Black-box
/// Stata 19.5: it is this quotient; `(1 - level / 100) / 2` gives other last digits.
#[must_use]
pub(crate) fn tail_at_level(level: f64) -> f64 {
    (100.0 - level) / 200.0
}

/// The normal critical value of a `level`% confidence interval, every digit as in Stata 19.5.
#[must_use]
pub(crate) fn normal_critical_value(level: f64) -> f64 {
    -elementary::inv_normal(tail_at_level(level))
}

/// Stata's default confidence level (`c(level)`).
pub const DEFAULT_CONFIDENCE_LEVEL: f64 = 95.0;

/// Coefficient-table display options of an estimation command.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayOptions {
    /// `noheader`: suppress the header above the coefficient table.
    pub noheader: bool,
    /// `notable` / `nocoef`: suppress the coefficient table (and its `r()` results).
    pub notable: bool,
    /// Exponentiated reporting (`stcox` default hazard ratios, `logit, or` odds ratios).
    pub eform: bool,
}

/// The estimation commands whose coefficient-table display posts `r(table)`, `r(level)` and
/// `r(k_eform)` through [`EstimationResult::displayed_table`], each checked against black-box
/// Stata 19.5. (`mixed`, `sem`, `streg`, `sureg` and others post their own.)
const TABLE_COMMANDS: &[&str] = &[
    "anova",
    "areg",
    "arima",
    "biprobit",
    "clogit",
    "cloglog",
    "etregress",
    "fracreg",
    "glm",
    "gmm",
    "gnbreg",
    "heckman",
    "heckprobit",
    "intreg",
    "ivprobit",
    "ivreg",
    "ivreghdfe",
    "ivregress",
    "logistic",
    "logit",
    "mean",
    "mlogit",
    "mprobit",
    "nbreg",
    "newey",
    "nl",
    "ologit",
    "oprobit",
    "poisson",
    "ppmlhdfe",
    "probit",
    "qreg",
    "regress",
    "reghdfe",
    "rreg",
    "stcox",
    "tnbreg",
    "tobit",
    "total",
    "truncreg",
    "var",
    "xtabond",
    "xtgee",
    "xtgls",
    "xtivreg",
    "xtlogit",
    "xtnbreg",
    "xtologit",
    "xtpoisson",
    "xtprobit",
    "xtreg",
    "xtregar",
    "xttobit",
    "zinb",
    "zip",
    "ztp",
];

/// Which display option a (lower-cased) option name is, for commands taking the spellings
/// black-box verified on Stata 19.5 `regress`, `mean` and `areg`: `noheader` (minimum `noh`)
/// and `notable` (minimum `notab`; `not` is `r(198)`).
#[must_use]
pub fn abbreviated_display_option(lower: &str) -> Option<DisplayOption> {
    if lower.len() >= 3 && "noheader".starts_with(lower) {
        Some(DisplayOption::NoHeader)
    } else if lower.len() >= 5 && "notable".starts_with(lower) {
        Some(DisplayOption::NoTable)
    } else if lower == "vsquish" {
        Some(DisplayOption::Vsquish)
    } else {
        None
    }
}

/// The options that only change how a coefficient table looks, with their shortest spellings:
/// those of black-box Stata 19.5 in `logit`, `probit`, `areg`, `xtreg`, `ivregress` and `newey`.
const TABLE_SWITCHES: &[(&str, usize)] = &[
    ("baselevels", 4),
    ("nobaselevels", 6),
    ("allbaselevels", 7),
    ("noallbaselevels", 9),
    ("omitted", 4),
    ("noomitted", 6),
    ("emptycells", 5),
    ("noemptycells", 7),
    ("fvlabel", 5),
    ("nofvlabel", 7),
    ("cnsreport", 4),
    ("nocnsreport", 6),
    ("noci", 4),
    ("nopvalues", 4),
    ("coeflegend", 5),
    ("nocoeflegend", 7),
    ("selegend", 8),
    ("noselegend", 10),
    ("vsquish", 7),
    ("novsquish", 9),
    ("lstretch", 8),
    ("nolstretch", 10),
];

/// `logit, or`: the table of the last results once more. `None` when `main` holds a model.
pub(crate) fn replay_table(
    session: &mut StataSession,
    cmd: &str,
    main: &str,
    options: &str,
) -> Option<Result<(), SessionError>> {
    if !main.trim().is_empty() {
        return None;
    }
    let shown = session.e_returns().get_macro("cmd").unwrap_or_default();
    let known = shown == cmd || (cmd == "logit" && shown == "logistic");
    let Some(est) = session.active_estimation().filter(|_| known).cloned() else {
        return Some(Err(SessionError::runtime(301, "last estimates not found")));
    };
    if session.row_restriction().is_some() {
        return Some(Err(SessionError::runtime(
            190,
            "request may not be combined with by",
        )));
    }
    // Black-box Stata 19.5: the options and the letters each needs.
    let allowed: &[(&str, usize)] = match cmd {
        "logit" => &[("or", 2), ("nocoef", 6), ("notable", 7), ("noheader", 3)],
        "logistic" => &[("or", 2), ("coef", 4), ("nocoef", 6)],
        "probit" => &[("nocoef", 6), ("notable", 7), ("noheader", 3)],
        "areg" => &[("notable", 5), ("noheader", 4)],
        "ivregress" => &[("first", 5), ("noheader", 4)],
        _ => &[],
    };
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut display = DisplayOptions {
        eform: cmd == "logistic",
        ..DisplayOptions::default()
    };
    let mut coefficients = false;
    for opt in crate::runtime::ado_loader::split_option_tokens(options) {
        let lower = opt.name.to_ascii_lowercase();
        let named =
            (allowed.iter()).find(|(full, min)| super::ml_common::abbrev(&lower, full, *min));
        if is_level_option(&lower) {
            match parse_level_option(opt.arg.as_deref()) {
                Ok(value) => level = value,
                Err(err) => return Some(Err(err)),
            }
        } else if let Some((name, _)) = named.filter(|_| opt.arg.is_none()) {
            coefficients |= *name == "coef";
            display.eform |= *name == "or";
            display.noheader |= *name == "noheader";
            display.notable |= cmd != "logistic" && matches!(*name, "nocoef" | "notable");
        } else if is_table_option(&lower, opt.arg.is_some()) {
            coefficients |= is_legend_option(&lower);
        } else {
            return Some(Err(SessionError::option_not_allowed(&opt.name)));
        }
    }
    display.eform &= !coefficients;
    Some(est.replay_display_as(session, cmd, level, display))
}

/// Whether a (lower-cased) option only changes how a coefficient table looks.
#[must_use]
pub fn is_table_option(lower: &str, has_arg: bool) -> bool {
    if has_arg {
        return matches!(
            lower,
            "cformat" | "pformat" | "sformat" | "fvwrap" | "fvwrapon"
        );
    }
    TABLE_SWITCHES
        .iter()
        .any(|(name, min)| lower.len() >= *min && name.starts_with(lower))
}

/// `coeflegend` or `selegend`: the table holds coefficients then, also after `or`.
#[must_use]
pub fn is_legend_option(lower: &str) -> bool {
    is_table_option(lower, false) && (lower.starts_with("coefl") || lower == "selegend")
}

/// One display option (see [`DisplayOptions`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayOption {
    NoHeader,
    NoTable,
    Vsquish,
}

impl DisplayOptions {
    /// Record one parsed display option.
    pub fn set(&mut self, option: DisplayOption) {
        match option {
            DisplayOption::NoHeader => self.noheader = true,
            DisplayOption::NoTable => self.notable = true,
            DisplayOption::Vsquish => {}
        }
    }
}

#[derive(Default)]
struct CmdlineEtableHints {
    has_explicit_level: bool,
    eform: bool,
    eform_title: Option<String>,
    vsquish: bool,
    notable: bool,
    /// `coeflegend` or `selegend`.
    legend: bool,
    bases: Bases,
}

fn parse_cmdline_etable_hints(cmd_name: &str, cmdline: Option<&str>) -> CmdlineEtableHints {
    let mut hints = CmdlineEtableHints::default();
    let Some(cl) = cmdline else {
        return hints;
    };
    // Scan prefix options before any top-level `:` (e.g. `svy, level(95): logit d x`) as well
    // as the main command options after `:`.
    let mut scan_segments: Vec<&str> = Vec::new();
    let mut rest = cl;
    while let Some(colon_pos) = crate::estimation::bootstrap::find_top_level(rest, ':') {
        scan_segments.push(&rest[..colon_pos]);
        rest = &rest[colon_pos + 1..];
    }
    scan_segments.push(rest);

    let mut explicit_coef = false;
    for seg in scan_segments {
        let (_, opts_raw) = crate::commands::split_options(seg);
        if opts_raw.trim().is_empty() {
            continue;
        }
        let Ok(opts) = crate::commands::parse_options(opts_raw) else {
            continue;
        };
        for opt in opts {
            let lower = opt.name.to_ascii_lowercase();
            if is_level_option(&lower) {
                hints.has_explicit_level = true;
            } else if lower == "vsquish" && opt.arg.is_none() {
                hints.vsquish = true;
            } else if is_legend_option(&lower) && opt.arg.is_none() {
                hints.legend = true;
            } else if lower.len() >= 4 && "baselevels".starts_with(&lower) {
                if hints.bases == Bases::None {
                    hints.bases = Bases::Factors;
                }
            } else if lower.len() >= 7 && "allbaselevels".starts_with(&lower) {
                hints.bases = Bases::All;
            } else if (lower == "nocoef"
                || (lower.len() >= 5 && "notable".starts_with(&lower))
                || (matches!(cmd_name, "mixed" | "xtmixed")
                    && lower.len() >= 5
                    && "nofetable".starts_with(&lower)))
                && opt.arg.is_none()
                && cmd_name != "logistic"
            {
                hints.notable = true;
            // Black-box: `xtologit` takes it, but shows no odds ratios.
            } else if lower == "eform" && cmd_name != "xtologit" {
                hints.eform = true;
                if let Some(a) = opt.arg.as_deref() {
                    let t = a.trim().trim_matches('"').trim();
                    if !t.is_empty() {
                        hints.eform_title = Some(t.to_string());
                    }
                }
            } else if opt.arg.is_none() {
                match (cmd_name, lower.as_str()) {
                    (
                        "poisson" | "nbreg" | "ppmlhdfe" | "xtpoisson" | "xtnbreg" | "mepoisson"
                        | "menbreg",
                        "irr",
                    )
                    | (
                        "logit" | "logistic" | "ologit" | "clogit" | "xtlogit" | "melogit"
                        | "meologit",
                        "or",
                    )
                    | ("mlogit", "rrr")
                    | ("stcox" | "streg", "hr") => hints.eform = true,
                    ("logistic", "coef") | ("stcox" | "streg", "nohr") => explicit_coef = true,
                    _ => {}
                }
            }
        }
    }
    if explicit_coef || hints.legend {
        hints.eform = false;
    }
    hints
}

/// The base levels that the options of a command line ask for.
pub(super) fn cmdline_bases(cmdline: &str) -> Bases {
    parse_cmdline_etable_hints("", Some(cmdline)).bases
}

/// The title that `eform()` names for the first column.
pub(super) fn cmdline_eform_title(cmdline: &str) -> Option<String> {
    parse_cmdline_etable_hints("", Some(cmdline)).eform_title
}

/// Two-sided tail probability `P(|T| >= |stat|)`: Student-t on `df` degrees of freedom, or the
/// standard normal when `df` is `None`. Computed directly from the upper tail (`erfc` /
/// the regularized incomplete beta), never as `1 - cdf`, so tiny p-values keep full relative
/// precision down to the double range (black-box Stata 19.5 `2*ttail(df, |t|)` and
/// `2*normal(-|z|)`).
#[must_use]
pub fn two_sided_tail(stat: f64, df: Option<f64>) -> f64 {
    let a = stat.abs();
    if a.is_nan() {
        return f64::NAN;
    }
    let p = match df {
        Some(df) if df > 0.0 && df.is_finite() => {
            if a.is_infinite() {
                0.0
            } else {
                // P(|T| >= a) = I_{df / (df + a^2)}(df / 2, 1 / 2); `df / (df + a^2)` is
                // formed as `1 / (1 + (a^2 / df))` to stay accurate when `a^2` dwarfs `df`.
                let x = 1.0 / (1.0 + (a / df.sqrt()).powi(2));
                statrs::function::beta::beta_reg(df / 2.0, 0.5, x)
            }
        }
        _ => 2.0 * elementary::normal(-a),
    };
    // Stata has no subnormal results: `2*normal(-38)` is `0`, not `5.8e-317`.
    if p.is_nan() {
        f64::NAN
    } else if p < f64::MIN_POSITIVE {
        0.0
    } else {
        p.min(1.0)
    }
}

thread_local! {
    static LAST_EXPLICIT_LEVEL: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn clear_last_explicit_level() {
    LAST_EXPLICIT_LEVEL.with(|c| c.set(None));
}

fn take_last_explicit_level() -> Option<f64> {
    LAST_EXPLICIT_LEVEL.with(|c| c.take())
}

/// The `level()` that waits for the command that shows results.
pub(crate) fn last_explicit_level() -> Option<f64> {
    LAST_EXPLICIT_LEVEL.with(std::cell::Cell::get)
}

pub(crate) fn set_last_explicit_level(level: Option<f64>) {
    LAST_EXPLICIT_LEVEL.with(|c| c.set(level));
}

/// Parse a `level(#)` argument: a number with `10 <= # <= 99.99` in plain notation and with at
/// most two decimals (`r(198)` otherwise).
pub fn parse_level_option(arg: Option<&str>) -> Result<f64, SessionError> {
    let text = arg.map(str::trim).unwrap_or_default();
    let decimals = text.split_once('.').map_or(0, |(_, d)| d.len());
    let level = text
        .parse::<f64>()
        .ok()
        .filter(|_| decimals <= 2 && !text.contains(['e', 'E']))
        .ok_or_else(|| SessionError::runtime(198, format!("level({text}) invalid")))?;
    if !(10.0..=99.99).contains(&level) {
        return Err(SessionError::runtime(
            198,
            "level() must be between 10 and 99.99 inclusive",
        ));
    }
    LAST_EXPLICIT_LEVEL.with(|c| c.set(Some(level)));
    Ok(level)
}

/// Whether an option name is an abbreviation of `level` (minimum `l`).
#[must_use]
pub fn is_level_option(lower: &str) -> bool {
    !lower.is_empty() && "level".starts_with(lower)
}

/// `95`, `90`, `99.5`: the level as Stata prints it in an interval header.
pub(super) fn fmt_level(level: f64) -> String {
    if level.fract() == 0.0 {
        format!("{level:.0}")
    } else {
        let s = format!("{level:.2}");
        s.trim_end_matches('0').to_string()
    }
}

/// Black-box Stata 19.5 `: e(scalars)` order after the command (posting order).
fn stata_scalar_posting_order(cmd: &str) -> &'static [&'static str] {
    match cmd {
        "regress" => &[
            "N", "sum_w", "df_m", "df_r", "F", "r2", "rmse", "mss", "rss", "r2_a", "ll", "ll_0",
            "rank",
        ],
        "mean" => &["df_r", "N_over", "N", "version", "k_eq", "rank"],
        _ => &[],
    }
}

#[cfg(test)]
mod table_r_results_tests {
    use crate::session::{StataScalar, StataSession};

    const DATA: &str = "set obs 60\n\
        gen double x = mod(_n * 7, 13) / 3\n\
        gen double z = mod(_n * 5, 11) / 2\n\
        gen int g = mod(_n, 6) + 1\n\
        gen double y = 1 + 0.5 * x - 0.25 * z + g / 3 + mod(_n * 3, 7) / 4\n";

    fn r_scalars(session: &StataSession) -> Vec<(String, f64)> {
        session
            .r_returns()
            .scalars
            .iter()
            .map(|(name, value)| match value {
                StataScalar::Float(v) => (name.clone(), *v),
                other => panic!("r({name}) is not numeric: {other:?}"),
            })
            .collect()
    }

    fn pairs(items: &[(&str, f64)]) -> Vec<(String, f64)> {
        items.iter().map(|(n, v)| ((*n).to_string(), *v)).collect()
    }

    /// Black-box Stata 19: an estimation command replaces `r()` with its table results; the
    /// table-layout `r(PT_*)` results exist only when the table is displayed, with two
    /// column-title rows under a VCE banner.
    #[test]
    fn estimation_commands_replace_r_with_coefficient_table_results() {
        let mut session = StataSession::new(".");
        session
            .run_script(&format!("{DATA}summarize y\nquietly regress y x z\n"))
            .unwrap();
        assert_eq!(
            r_scalars(&session),
            pairs(&[("k_eform", 1.0), ("level", 95.0)])
        );

        session.run_script("regress y x z, vce(robust)\n").unwrap();
        assert_eq!(
            r_scalars(&session),
            pairs(&[
                ("PT_has_cnotes", 0.0),
                ("PT_has_legend", 0.0),
                ("PT_k_ctitles", 2.0),
                ("k_eform", 1.0),
                ("level", 95.0),
            ])
        );

        session.run_script("mean y x\n").unwrap();
        assert_eq!(
            r_scalars(&session),
            pairs(&[
                ("PT_has_cnotes", 0.0),
                ("PT_has_legend", 0.0),
                ("PT_k_ctitles", 1.0),
                ("k_eform", 1.0),
                ("level", 95.0),
            ])
        );
    }

    /// Black-box Stata 19: `mean`'s `e(rank)` is the rank of `e(V)`.
    #[test]
    fn mean_rank_excludes_constant_variables() {
        let mut session = StataSession::new(".");
        session
            .run_script(&format!("{DATA}gen double k = 3\nquietly mean y k x\n"))
            .unwrap();
        assert!(matches!(
            session.e_returns().get_scalar("rank"),
            Some(StataScalar::Float(r)) if *r == 2.0
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every bit of `r(crit)` and of `r(table)`'s p-values, recorded from Stata 19.5 after
    /// `ereturn post` of made-up estimates.
    #[test]
    fn critical_values_and_normal_tails_have_every_digit() {
        for (level, bits) in [
            (10.0, 0x3FC0_15AB_C78E_92CF_u64),
            (33.3, 0x3FDB_8986_D75D_02B1),
            (50.0, 0x3FE5_956B_8752_8A49),
            (90.0, 0x3FFA_5152_0967_6ABD),
            (95.0, 0x3FFF_5C03_31EE_FF83),
            (99.0, 0x4004_9B4C_64D6_915F),
            (99.99, 0x400F_1FEE_A391_D02E),
        ] {
            let crit = normal_critical_value(level);
            assert_eq!(crit.to_bits(), bits, "level {level}: {crit}");
        }
        for (z, p) in [
            (0x3FEF_A57D_7FD6_9CF1_u64, 0x3FD4_A6E6_F34F_7A28_u64),
            (0xBFF7_B33D_ACB2_F49C, 0x3FC1_BB97_272C_C649),
            (0xC034_E421_F0C8_6BAB, 0x2BF6_0775_6B00_4D3A),
        ] {
            let got = two_sided_tail(f64::from_bits(z), None);
            assert_eq!(got.to_bits(), p, "z = {}: {got}", f64::from_bits(z));
        }
    }

    #[test]
    fn notes_of_joined_names_are_those_of_the_last_matrix() {
        let names = |all: &[&str]| -> Vec<_> {
            (all.iter().map(|name| (String::new(), (*name).to_string()))).collect()
        };
        let known = |all: &[(&str, FactorNote)]| {
            let notes = all.iter().map(|(name, note)| (note_key(name), *note));
            NameNotes::Known(Arc::new(notes.collect()))
        };
        let fit = known(&[("1b.g", FactorNote::Base), ("3o.g", FactorNote::Empty)]);
        let other = known(&[("3o.g", FactorNote::Omitted), ("0b.h", FactorNote::Base)]);
        let get = |notes: &NameNotes| ["1b.g", "3o.g", "0b.h"].map(|name| notes.get(name));
        let (base, omitted) = (Some(FactorNote::Base), Some(FactorNote::Omitted));
        let joined = fit.join(&other, &names(&["3o.g", "0b.h", "x"]));
        assert_eq!(get(&joined), [base, omitted, base]);
        // Names set by hand take the note away; other names do not.
        for by_hand in [&["1b.g", "2.g"][..], &["1.g#c.x"], &["1b.g#2.h"]] {
            let by_hand = names(by_hand);
            let joined = fit.join(&NameNotes::by_hand(&by_hand), &by_hand);
            assert_eq!(get(&joined), [None, Some(FactorNote::Empty), None]);
        }
        let by_hand = names(&["1b.g", "2.g"]);
        let joined = NameNotes::by_hand(&by_hand).join(&fit, &names(&["1b.g", "3o.g"]));
        assert_eq!(get(&joined), get(&fit));
    }

    #[test]
    fn only_levels_have_notes() {
        for name in ["1b.g", "2.g", "1bn.g", "c.x#1b.h", "0b.g#co.x", "1bL2.g"] {
            assert!(has_level(name), "{name}");
        }
        for name in ["o.x", "co.x", "b", "x1b", "c.x#c.x", "_cons", "L2.x"] {
            assert!(!has_level(name), "{name}");
            assert_eq!(cell_and_levels(name).count(), 0);
        }
        for (name, all) in [
            ("1b.g#2.h#co.x", &["1b.g#2.h#co.x", "1b.g", "2.h"][..]),
            ("1b.g", &["1b.g"]),
        ] {
            assert_eq!(cell_and_levels(name).collect::<Vec<_>>(), all);
        }
        for (name, key) in [
            ("1bno.g#2o.h", "1.g#2.h"),
            ("1bL2.g#co.x", "1L2.g#x"),
            ("o.x", "o.x"),
        ] {
            assert_eq!(note_key(name), key);
        }
    }

    #[test]
    fn saved_matrices_have_notes_only_if_there_are_any() {
        let names = vec![(String::new(), "1b.g".to_string())];
        let mut matrix =
            StataMatrix::new(1, 1, names.clone(), names, vec![MatrixCell::Finite(0.0)]);
        let plain = serde_json::to_string(&matrix).unwrap();
        assert!(!plain.contains("notes"));
        let back: StataMatrix = serde_json::from_str(&plain).unwrap();
        assert!(back.notes.is_unknown());
        let base = BTreeMap::from([(note_key("1b.g"), FactorNote::Base)]);
        matrix.notes.cols = NameNotes::Known(Arc::new(base));
        let text = serde_json::to_string(&matrix).unwrap();
        let back: StataMatrix = serde_json::from_str(&text).unwrap();
        assert_eq!(back.notes.cols.get("1b.g"), Some(FactorNote::Base));
        assert!(back.notes.rows.is_unknown());
    }

    /// The lookup by hash finds what a key searched for every row finds.
    #[test]
    fn effects_of_many_rows_match_single_rows() {
        let mut session = StataSession::new(std::env::temp_dir());
        session.set_output_enabled(false);
        session
            .run_script(
                "set obs 120
gen id = 1 + mod(_n, 13)
gen double x = _n / 7
gen byte small = id
gen double third = id / 3
gen double zero = cond(mod(_n, 2), 0, 0 * -1) * id
gen double edge = cond(id == 1, 2^63, cond(id == 2, -(2^63), id * 1e19))
gen double gaps = cond(id == 3, .a, id)
gen str text = \"firm \" + string(id)
gen str bytes = char(200) + string(id)
gen str escapes = uchar(1113856 + id)
gen str empty = cond(id == 4, \"\", string(id))
gen strL blob = \"firm \" + string(id)
",
            )
            .unwrap();
        let ds = session.dataset();
        let mut found = 0;
        for vars in [
            "small", "third", "zero", "edge", "gaps", "text", "bytes", "escapes", "empty", "blob",
            "id text", "gone",
        ] {
            let group_vars: Vec<String> = vars.split(' ').map(String::from).collect();
            let key = |row: usize| {
                let atom = |name: &String| {
                    FeKeyAtom::from_stata_value(&ds.variable(name)?.data().get(row)?)
                };
                let atoms: Option<Vec<_>> = group_vars.iter().map(atom).collect();
                atoms.map(FeGroupKey::Tuple)
            };
            // Some groups, and keys that no cell of these variables can have.
            let mut group_values: BTreeMap<_, _> = (0..100)
                .step_by(3)
                .filter(|&row| mod_13(row) < 9)
                .filter_map(|row| Some((key(row)?, row as f64 + 0.5)))
                .collect();
            for (at, atoms) in [
                vec![FeKeyAtom::Int(i64::MAX - 5)],
                vec![FeKeyAtom::FloatBits(3.0f64.to_bits())],
                vec![FeKeyAtom::Int(3), FeKeyAtom::Int(3)],
                vec![FeKeyAtom::Str("1".to_string())],
                vec![],
            ]
            .into_iter()
            .enumerate()
            {
                group_values
                    .entry(FeGroupKey::Tuple(atoms))
                    .or_insert(-(at as f64));
            }
            for slope_var in [None, Some("x".to_string())] {
                let effect = AbsorbedFeEstimate {
                    group_vars: group_vars.clone(),
                    slope_var,
                    saved_var: None,
                    group_values: group_values.clone().into(),
                };
                let rows = AbsorbedFeRows::new(&effect, ds);
                for row in 0..=ds.n_obs() {
                    match (rows.evaluate_row(row), effect.evaluate_row(ds, row)) {
                        (Ok(many), Ok(single)) => {
                            let bits = |v: Option<f64>| v.map(f64::to_bits);
                            assert_eq!(bits(many), bits(single), "{vars}: {row}");
                            found += usize::from(many.is_some());
                        }
                        (Err(many), Err(single)) => assert_eq!(many.rc(), single.rc()),
                        _ => panic!("{vars}: {row}"),
                    }
                }
            }
            for var in group_vars.iter().filter_map(|name| ds.variable(name)) {
                for row in 0..=ds.n_obs() {
                    let single = var.data().get(row);
                    let single = single.and_then(|cell| FeKeyAtom::from_stata_value(&cell));
                    assert_eq!(FeKeyAtom::from_cell(var.data(), row), single);
                }
            }
        }
        assert!(found > 1000, "{found}");
    }

    /// The expected sums come from a separate program for the same formula.
    #[test]
    fn the_sample_signature_keeps_its_value() {
        let mut session = StataSession::new(std::env::temp_dir());
        session.set_output_enabled(false);
        session
            .run_script(
                "input double y byte x byte w double number str5 text
1 3 1 1 a
2.5 0 2 1.5 \"é b\"
0 -1 3 0 c
4 2 4 9223372036854775808 d
end
replace y = 0 * -1 in 3
replace number = 0 * -1 in 3
replace text = char(200) + \"c\" in 3
regress y x
",
            )
            .unwrap();
        let design = session.active_estimation().unwrap().design.clone();
        for (group, weight, sum, xor) in [
            ("number", None, 0x0ba7_984a_2fd2_7514, 0x2818_7b4a_2e5a_858c),
            (
                "text",
                Some("w * 2"),
                0xdb2e_29b5_fd9d_129a,
                0x2572_2370_8586_5294,
            ),
        ] {
            let signature =
                AregSampleSignature::compute(&session, "y", &design, group, weight, &[0, 1, 2, 3])
                    .unwrap()
                    .unwrap();
            assert_eq!(
                (signature.hash_sum, signature.hash_xor),
                (sum, xor),
                "{group}"
            );
        }
    }

    fn mod_13(row: usize) -> usize {
        (row + 1) % 13
    }
}
