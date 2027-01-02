//! Survey design declaration (`svyset`) and Taylor-linearized survey estimation (`svy:`).
//!
//! Stores survey design metadata in `_dta[_svy_*]` dataset characteristics (matching Stata's
//! persistent `save`/`use` and `preserve`/`restore` semantics) and computes exact stratified
//! clustered Taylor-linearized sandwich covariances with optional finite population correction
//! (`fpc()`) and subpopulation (`subpop()`) estimation.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use crate::commands::stats::resolve_varlist_as_listed;
use crate::commands::{
    eval_row_mask, extract_if_in, parse_options, resolve_varlist, split_options,
};
use crate::dataset::{StataNum, StataValue, StataVariable};
use crate::estimation::coefficient_table::{Style, fit_lines};
use crate::estimation::design_rows::DesignRows;
use crate::estimation::factor::{
    ExpandedDesignMatrix, FittedDesignSpec, expand_design_matrix, expand_design_matrix_of_regress,
    expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::mean::OverCells;
use crate::estimation::ordered_sums::{
    add_products, add_shares, column_products, row_products, rows_at_once,
};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink,
    abbreviated_display_option, parse_level_option,
};
use crate::estimation::sample::{
    SampleIndexMap, WeightKind, extract_weight_clause, extract_weight_clause_with_default,
};
use crate::runtime::expr::{Expr, eval_expr, parse_expr};
use crate::session::{MatrixCell, SessionError, StataMatrix, StataScalar, StataSession};

fn opt_is(name: &str, full: &str, min: usize) -> bool {
    name.len() >= min && full.starts_with(name)
}

const CH_VERSION: &str = "_svy_version";
const CH_STAGES: &str = "_svy_stages";
const CH_SU1: &str = "_svy_su1";
const CH_STRATA1: &str = "_svy_strata1";
const CH_FPC1: &str = "_svy_fpc1";
const CH_WTYPE: &str = "_svy_wtype";
const CH_WVAR: &str = "_svy_wvar";
const CH_WEXP: &str = "_svy_wexp";
const CH_VCE: &str = "_svy_vce";
const CH_SINGLEUNIT: &str = "_svy_singleunit";
const CH_DOF: &str = "_svy_dof";

const ALL_SVY_CHARS: [&str; 11] = [
    CH_VERSION,
    CH_STAGES,
    CH_SU1,
    CH_STRATA1,
    CH_FPC1,
    CH_WTYPE,
    CH_WVAR,
    CH_WEXP,
    CH_VCE,
    CH_SINGLEUNIT,
    CH_DOF,
];

/// Survey design read from `_dta[_svy_*]` characteristics.
#[derive(Debug, Clone, Default)]
pub struct SvyDesign {
    pub stages: usize,
    pub su1: Option<String>,
    pub strata1: Option<String>,
    pub fpc1: Option<String>,
    pub wtype: Option<String>,
    pub wvar: Option<String>,
    pub wexp: Option<String>,
    pub vce: String,
    pub singleunit: String,
    pub dof: Option<f64>,
}

impl SvyDesign {
    pub fn load(session: &StataSession) -> Option<Self> {
        let ds = session.dataset();
        let get = |k: &str| {
            ds.characteristics()
                .get(&("_dta".to_string(), k.to_string()))
                .cloned()
        };
        let stages = get(CH_STAGES)?.parse::<usize>().ok()?;
        if stages == 0 {
            return None;
        }
        let wvar = get(CH_WVAR).filter(|s| !s.is_empty());
        let wexp = get(CH_WEXP)
            .filter(|s| !s.is_empty())
            .or_else(|| wvar.as_ref().map(|v| format!("= {v}")));
        let dof = get(CH_DOF)
            .filter(|s| !s.is_empty())
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|d| d.is_finite() && *d > 0.0);
        Some(Self {
            stages,
            su1: get(CH_SU1).filter(|s| !s.is_empty()),
            strata1: get(CH_STRATA1).filter(|s| !s.is_empty()),
            fpc1: get(CH_FPC1).filter(|s| !s.is_empty()),
            wtype: get(CH_WTYPE).filter(|s| !s.is_empty()),
            wvar,
            wexp,
            vce: get(CH_VCE)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "linearized".to_string()),
            singleunit: get(CH_SINGLEUNIT)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "missing".to_string()),
            dof,
        })
    }

    fn save(&self, session: &mut StataSession) {
        Self::clear(session);
        let ds = session.dataset_mut();
        ds.set_characteristic("_dta", CH_VERSION, "3".to_string());
        ds.set_characteristic("_dta", CH_STAGES, self.stages.to_string());
        if let Some(v) = &self.su1 {
            ds.set_characteristic("_dta", CH_SU1, v.clone());
        }
        if let Some(v) = &self.strata1 {
            ds.set_characteristic("_dta", CH_STRATA1, v.clone());
        }
        if let Some(v) = &self.fpc1 {
            ds.set_characteristic("_dta", CH_FPC1, v.clone());
        }
        if let Some(v) = &self.wtype {
            ds.set_characteristic("_dta", CH_WTYPE, v.clone());
        }
        if let Some(v) = &self.wvar {
            ds.set_characteristic("_dta", CH_WVAR, v.clone());
        }
        if self.vce != "linearized" {
            ds.set_characteristic("_dta", CH_VCE, self.vce.clone());
        }
        if self.singleunit != "missing" {
            ds.set_characteristic("_dta", CH_SINGLEUNIT, self.singleunit.clone());
        }
        if let Some(d) = self.dof {
            ds.set_characteristic("_dta", CH_DOF, format!("{d}"));
        }
    }

    fn clear(session: &mut StataSession) {
        let ds = session.dataset_mut();
        for ch in ALL_SVY_CHARS {
            ds.set_characteristic("_dta", ch, String::new());
        }
    }

    fn settings_string(&self) -> String {
        let mut s = self.su1.clone().unwrap_or_else(|| "_n".to_string());
        if let (Some(wt), Some(we)) = (&self.wtype, &self.wexp) {
            s.push_str(&format!(" [{wt}{we}]"));
        }
        s.push_str(", ");
        let dof = self.dof.map(|dof| dof.to_string());
        let options = [
            ("strata", &self.strata1),
            ("fpc", &self.fpc1),
            ("dof", &dof),
        ];
        for (name, value) in options {
            if let Some(value) = value {
                s.push_str(&format!("{name}({value}) "));
            }
        }
        s + &format!("singleunit({}) vce({})", self.singleunit, self.vce)
    }

    fn post_r_returns(&self, session: &mut StataSession) {
        let settings = self.settings_string();
        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("stages", StataScalar::Float(self.stages as f64));
        r.set_scalar("stages_wt", StataScalar::Float(0.0));
        if let Some(d) = self.dof {
            r.set_scalar("dof", StataScalar::Float(d));
        }
        r.set_macro("settings", settings);
        r.set_macro("vce", self.vce.clone());
        r.set_macro("singleunit", self.singleunit.clone());
        if let Some(v) = self.su1.as_ref().filter(|name| *name != "_n") {
            r.set_macro("su1", v.clone());
        }
        if let Some(v) = &self.strata1 {
            r.set_macro("strata1", v.clone());
        }
        if let Some(v) = &self.fpc1 {
            r.set_macro("fpc1", v.clone());
        }
        if let Some(v) = &self.wtype {
            r.set_macro("wtype", v.clone());
        }
        if let Some(v) = &self.wvar {
            r.set_macro("wvar", v.clone());
        }
        if let Some(v) = &self.wexp {
            r.set_macro("wexp", v.clone());
        }
    }
}

/// Execute `svyset [psu] [weight] [, strata(var) fpc(var) vce(linearized) singleunit(...) clear]`.
pub fn exec_svyset(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest.trim());
    let options = parse_options(opts_raw)?;
    if main_raw.trim().is_empty() && options.is_empty() {
        if let Some(design) = SvyDesign::load(session) {
            design.post_r_returns(session);
            session.write_output_line(&format!("Sampling design: {}", design.settings_string()));
        } else {
            let r = session.r_returns_mut();
            r.clear();
            r.set_macro("settings", ", clear".to_string());
            session.write_output_line("no survey characteristics have been set");
        }
        return Ok(());
    }

    // Multi-stage survey designs (`||`) are not yet implemented; fail closed instead of
    // silently discarding stage 2+ sampling units and FPC corrections.
    if rest.contains("||") {
        return Err(SessionError::not_implemented("multi-stage svyset (||)"));
    }
    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Probability)?;
    let (psu, condition, range) = extract_if_in(&body)?;
    if condition.is_some() || range.is_some() {
        return Err(SessionError::runtime(101, "if and in not allowed"));
    }

    // Each option can be given once. An empty one is as if it was not given.
    let mut given: BTreeMap<&str, String> = BTreeMap::new();
    for opt in options {
        let known = [
            ("clear", 5),
            ("psu", 3),
            ("strata", 3),
            ("fpc", 3),
            ("vce", 3),
            ("singleunit", 6),
            ("dof", 3),
        ];
        let mut known = known.into_iter();
        let known = known.find(|(full, least)| opt_is(&opt.raw_name, full, *least));
        let Some((name, _)) = known.filter(|(name, _)| (*name == "clear") == opt.arg.is_none())
        else {
            let later = [
                ("poststrata", 5),
                ("postweight", 5),
                ("weight", 1),
                ("srsweight", 4),
                ("brrweight", 4),
                ("jkrweight", 4),
                ("bsrweight", 4),
                ("sdrweight", 4),
                ("mse", 3),
                ("fay", 3),
                ("noclear", 7),
            ];
            let mut later = later.into_iter();
            return Err(
                match later.any(|(full, least)| opt_is(&opt.raw_name, full, least)) {
                    true => SessionError::not_implemented(format!("svyset {}", opt.name)),
                    false => SessionError::option_not_allowed(&opt.name),
                },
            );
        };
        let arg = opt.arg.unwrap_or_default().trim().to_string();
        if given.insert(name, arg).is_some() {
            let text = format!("option {name}() specified more than once");
            return Err(SessionError::runtime(198, text));
        }
    }
    let psu = psu.trim();
    if given.len() == 1 && given.contains_key("clear") && psu.is_empty() && weight.is_none() {
        SvyDesign::clear(session);
        let r = session.r_returns_mut();
        r.clear();
        r.set_macro("settings", ", clear".to_string());
        return Ok(());
    }
    given.retain(|_, arg| !arg.is_empty());

    let one_variable = |names: &str, what: &str| -> Result<String, SessionError> {
        let mut found = resolve_varlist(session.dataset(), names, false)?;
        match (found.pop(), found.is_empty()) {
            (Some(name), true) => Ok(name),
            _ => {
                let text = format!("{what} must be one variable");
                Err(SessionError::runtime(103, text))
            }
        }
    };
    let of_option = |name: &str| given.get(name).map(|arg| one_variable(arg, name));
    let (strata1, fpc1) = (of_option("strata"), of_option("fpc"));
    let (strata1, fpc1) = (strata1.transpose()?, fpc1.transpose()?);
    let is_text = |name: &String| {
        let var = session.dataset().variable(name);
        var.is_some_and(|var| !var.storage_type().is_numeric())
    };
    if fpc1.as_ref().is_some_and(is_text) {
        return Err(SessionError::type_mismatch("fpc() must be numeric"));
    }
    if let Some(vce) = given.get("vce")
        && !opt_is(vce, "linearized", 6)
    {
        let others = ["brr", "jackknife", "jknife", "bootstrap", "bs", "sdr"];
        return Err(match others.contains(&&**vce) {
            true => SessionError::not_implemented(format!("svyset vce({vce})")),
            false => SessionError::syntax(format!("vce({vce}) not allowed")),
        });
    }
    let singleunit = match given.get("singleunit") {
        None => "missing",
        Some(arg) => {
            let mut kinds = ["missing", "certainty", "scaled", "centered"].into_iter();
            let kind = kinds.find(|kind| opt_is(arg, kind, 3));
            kind.ok_or_else(|| SessionError::syntax(format!("singleunit({arg}) not allowed")))?
        }
    };
    let dof = match given.get("dof").map(|arg| arg.parse::<f64>()) {
        None => None,
        Some(Ok(dof)) if dof.is_finite() && dof > 0.0 => Some(dof),
        Some(number) => {
            let rc = if number.is_ok() { 125 } else { 121 };
            return Err(SessionError::runtime(rc, "dof() must be a number above 0"));
        }
    };

    let psu_option = of_option("psu").transpose()?;
    let psu = match psu {
        "" => None,
        "_n" => Some("_n".to_string()),
        // It reads the name before the `*` and does not expect the rest.
        _ if psu.contains(['*', '?', '~']) => {
            resolve_varlist(session.dataset(), psu, false)?;
            let name = psu.split(['*', '?']).next().unwrap_or_default();
            if !name.is_empty() {
                resolve_varlist(session.dataset(), &name.replace('~', "."), false)?;
            }
            let text = "the PSU must be the name of a variable";
            return Err(SessionError::syntax(text));
        }
        _ => Some(one_variable(psu, "the PSU")?),
    };
    if psu.is_some() && psu_option.is_some() && psu != psu_option {
        return Err(SessionError::runtime(198, "psu() names another variable"));
    }
    let (mut wtype, mut wvar) = (None, None);
    if let Some(weight) = weight {
        let kind = weight.kind.stata_name();
        if !["pweight", "iweight"].contains(&kind) {
            return Err(SessionError::runtime(101, format!("{kind}s not allowed")));
        }
        let var = super::survival::weight_variable(session, &weight.expr)?;
        let var = var.ok_or_else(|| SessionError::syntax("the weight must be a variable"))?;
        (wtype, wvar) = (Some(kind.to_string()), Some(var));
    }

    let design = SvyDesign {
        stages: 1,
        su1: Some(psu.or(psu_option).unwrap_or_else(|| "_n".to_string())),
        strata1,
        fpc1,
        wtype,
        wexp: wvar.as_ref().map(|name| format!("= {name}")),
        wvar,
        vce: "linearized".to_string(),
        singleunit: singleunit.to_string(),
        dof,
    };
    design.save(session);
    design.post_r_returns(session);
    session.write_output_line(&format!("Sampling design: {}", design.settings_string()));
    Ok(())
}

/// Observation-level design information used by `svy:` variance estimation.
#[derive(Clone)]
pub(super) struct SvySampleRows {
    /// All rows included in the survey design sample (for strata/PSU/df_r).
    pub(super) rows: Vec<usize>,
    /// The rows of the strata that are omitted because none of their rows is in the subpopulation.
    omitted: Vec<usize>,
    /// True when the row belongs to the active subpopulation (all true if no `subpop()`).
    pub(super) in_subpop: Vec<bool>,
    /// Survey weight per row in `rows`.
    weights: Vec<f64>,
    /// The strata and PSUs of the rows.
    units: SvyUnits,
    /// Whether units without a weight are left out of the sum of squares, but not of the count.
    skips_unweighted: bool,
    /// Whether the sample is the whole population: the sampling rate is one in every stratum, also
    /// in the omitted ones.
    census: bool,
    /// Optional finite population correction value per row.
    fpcs: Option<Vec<f64>>,
    pub(super) n_strata: usize,
    n_strata_omit: usize,
    pub(super) n_psu: usize,
    n_pop: f64,
    n_sub: usize,
    n_subpop: f64,
    /// The rows, except those of weight zero in the subpopulation, and their weights before strata
    /// outside the subpopulation are omitted.
    drawn: (f64, f64),
    has_subpop: bool,
    singleunit: String,
    esample: Vec<bool>,
    /// For means, if rows of the subpopulation have weight zero.
    whole: Option<WholeSample>,
}

/// A sample with the strata that are omitted and with the rows of weight zero.
#[derive(Clone)]
struct WholeSample {
    rows: Vec<usize>,
    /// Whether the row belongs to the subpopulation, whatever its weight.
    in_subpop: Vec<bool>,
    units: SvyUnits,
}

impl SvySampleRows {
    /// The finite population correction of a stratum: zero if all of its units are drawn.
    fn correction(&self, units: &Range<usize>) -> f64 {
        let Some(fpcs) = &self.fpcs else {
            return 1.0;
        };
        let n = units.len() as f64;
        let fpc = fpcs[self.units.rows_of(units.start)[0]];
        if fpc >= n {
            (1.0 - n / fpc).max(0.0)
        } else if (0.0..=1.0).contains(&fpc) {
            (1.0 - fpc).max(0.0)
        } else {
            1.0
        }
    }

    /// The strata whose units are all drawn, and the other strata with a single unit.
    fn certain_and_single_strata(&self) -> [usize; 2] {
        let mut counts = [0; 2];
        for units in self.units.by_stratum() {
            if self.correction(&units) == 0.0 {
                counts[0] += 1;
            } else if units.len() == 1 {
                counts[1] += 1;
            }
        }
        counts
    }
}

/// The PSUs of a sample, numbered by stratum and within it, both in the order of their keys. Rows
/// are positions in the sample.
#[derive(Clone)]
struct SvyUnits {
    /// The unit of each row.
    of_row: Vec<usize>,
    /// The rows of one unit after the other, in their order within a unit.
    rows: Vec<usize>,
    /// Where the rows of each unit start, and their number.
    starts: Vec<usize>,
    /// The first unit of each stratum, and the number of units.
    strata: Vec<usize>,
}

impl SvyUnits {
    /// Takes the numbers of the strata and the PSUs of all rows, in the order of their keys, and the
    /// rows to be counted in ascending order. The unit of the others is 0.
    fn new(strata: &[usize], psus: &[usize], counted: &[usize]) -> Self {
        let rows = sorted_by_code(counted, psus);
        let rows = sorted_by_code(&rows, strata);
        let mut units = Self {
            of_row: vec![0; psus.len()],
            starts: Vec::new(),
            strata: Vec::new(),
            rows,
        };
        let mut last = None;
        for (at, &row) in units.rows.iter().enumerate() {
            if last.is_none_or(|(stratum, _)| stratum != strata[row]) {
                units.strata.push(units.starts.len());
            }
            if last != Some((strata[row], psus[row])) {
                units.starts.push(at);
            }
            last = Some((strata[row], psus[row]));
            units.of_row[row] = units.starts.len() - 1;
        }
        units.strata.push(units.starts.len());
        units.starts.push(units.rows.len());
        units
    }

    fn rows_of(&self, unit: usize) -> &[usize] {
        &self.rows[self.starts[unit]..self.starts[unit + 1]]
    }

    /// The units of each stratum.
    fn by_stratum(&self) -> impl Iterator<Item = Range<usize>> {
        self.strata.windows(2).map(|ends| ends[0]..ends[1])
    }
}

/// `rows` by their `codes`. Rows with the same code keep their order.
fn sorted_by_code(rows: &[usize], codes: &[usize]) -> Vec<usize> {
    let mut next = vec![0; codes.iter().max().map_or(0, |last| last + 1)];
    for &row in rows {
        next[codes[row]] += 1;
    }
    let mut start = 0;
    for count in &mut next {
        start += std::mem::replace(count, start);
    }
    let mut sorted = vec![0; rows.len()];
    for &row in rows {
        let place = &mut next[codes[row]];
        sorted[*place] = row;
        *place += 1;
    }
    sorted
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum KeyVal {
    Num(u64),
    Missing(crate::session::StataMissing),
    Str(Vec<u8>),
}

impl KeyVal {
    fn from_f64(v: f64) -> Self {
        let norm = if v == 0.0 { 0.0 } else { v };
        let bits = norm.to_bits();
        let ord = if (bits & (1u64 << 63)) != 0 {
            !bits
        } else {
            bits ^ (1u64 << 63)
        };
        Self::Num(ord)
    }

    fn read(var: &StataVariable, row: usize) -> Option<Self> {
        Self::read_with_missing(var, row, false)
    }

    fn read_with_missing(var: &StataVariable, row: usize, include_missing: bool) -> Option<Self> {
        match var.data().get(row) {
            Some(StataValue::Numeric(StataNum::Finite(v))) => Some(Self::from_f64(v)),
            Some(StataValue::Numeric(StataNum::Missing(m))) if include_missing => {
                Some(Self::Missing(m))
            }
            Some(StataValue::Str(s)) if include_missing || !s.is_empty() => {
                Some(Self::Str(s.into_bytes()))
            }
            Some(StataValue::StrBytes(b)) if include_missing || !b.is_empty() => Some(Self::Str(b)),
            Some(StataValue::StrL(l)) if include_missing || !l.as_bytes().is_empty() => {
                Some(Self::Str(l.as_bytes().to_vec()))
            }
            _ => None,
        }
    }
}

/// Numbers the distinct keys of a list.
struct KeyCodes<K> {
    /// The distinct keys: in their order once `finish` has run.
    keys: Vec<K>,
    /// The number of each key in the list.
    codes: Vec<usize>,
    /// Where each key is in `keys`, from the first key on that is smaller than one before it.
    places: Option<HashMap<K, usize>>,
}

impl<K: Clone + Eq + Ord + std::hash::Hash> KeyCodes<K> {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            codes: Vec::new(),
            places: None,
        }
    }

    fn push(&mut self, key: &K) {
        let next = self.keys.len();
        let code = match self.codes.last() {
            Some(&last) if self.keys[last] == *key => last,
            _ if self.places.is_none() && self.keys.last().is_none_or(|last| last < key) => next,
            _ => {
                let known = || self.keys.iter().cloned().zip(0..).collect();
                let places = self.places.get_or_insert_with(known);
                let place = places.get(key).copied();
                place.unwrap_or_else(|| {
                    places.insert(key.clone(), next);
                    next
                })
            }
        };
        if code == next {
            self.keys.push(key.clone());
        }
        self.codes.push(code);
    }

    /// The distinct keys in their order, and the place there of each key in the list.
    fn finish(self) -> (Vec<K>, Vec<usize>) {
        let (mut keys, mut codes) = (self.keys, self.codes);
        if self.places.is_some() {
            let mut order: Vec<usize> = (0..keys.len()).collect();
            order.sort_unstable_by(|&a, &b| keys[a].cmp(&keys[b]));
            let mut place = vec![0; keys.len()];
            for (at, &code) in order.iter().enumerate() {
                place[code] = at;
            }
            for code in &mut codes {
                *code = place[*code];
            }
            keys.sort_unstable();
        }
        (keys, codes)
    }
}

/// Compute Taylor-linearized stratified clustered covariance matrix from the sums of the influence
/// scores in each PSU (`k` for each unit of `svy.units`).
fn taylor_linearized_vce(
    svy: &SvySampleRows,
    totals: &[f64],
    k: usize,
    center_strata: bool,
) -> Vec<f64> {
    let add_total = |unit: usize, z: &mut [f64]| z.copy_from_slice(&totals[unit * k..][..k]);
    linearized_vce(svy, k, center_strata, add_total).0
}

/// [`linearized_vce`] of observation-level influence scores (`scores[i]` has length `k`, with zero
/// vector for out-of-subpop rows).
pub(super) fn taylor_linearized_vce_with_centering(
    svy: &SvySampleRows,
    scores: &[Vec<f64>],
    k: usize,
    center_strata: bool,
) -> (Vec<f64>, bool) {
    linearized_vce(svy, k, center_strata, |unit, z| {
        for &row in svy.units.rows_of(unit) {
            for (sum, score) in z.iter_mut().zip(&scores[row]) {
                *sum += score;
            }
        }
    })
}

/// Compute Taylor-linearized stratified clustered covariance matrix, where `add_total` adds the
/// influence scores of a PSU to `k` zeros.
/// When `center_strata` is `false` (used by unstratified ML score equations like `svy: fracreg`
/// without `strata()`, matching Stata `_robust`), PSU totals are NOT centered by the stratum mean
/// (mathematically identical when `sum_c z_c = 0`, and preserves exact Stata parity for separated
/// indicator groups where the score sum is nonzero).
///
/// The flag says that some stratum contributed, even if it contributed zero, and that
/// `singleunit(missing)` did not zero the matrix.
fn linearized_vce(
    svy: &SvySampleRows,
    k: usize,
    center_strata: bool,
    mut add_total: impl FnMut(usize, &mut [f64]),
) -> (Vec<f64>, bool) {
    let mut v = vec![0.0; k * k];
    let mut z = vec![0.0; k];
    let mut total = |unit: usize, z: &mut [f64]| {
        z.fill(0.0);
        add_total(unit, z);
    };

    // Grand mean of PSU totals (needed if singleunit == "centered").
    let mut grand_mean = vec![0.0; k];
    if svy.singleunit == "centered" {
        let inv = 1.0 / svy.n_psu as f64;
        for unit in 0..svy.n_psu {
            total(unit, &mut z);
            for (mean, z) in grand_mean.iter_mut().zip(&z) {
                *mean += z * inv;
            }
        }
    }

    let mut multi_strata = 0usize;
    let mut single_strata = 0usize;
    let mut any_missing_single = false;

    for units in svy.units.by_stratum() {
        let nh = units.len();
        let fpc_factor = svy.correction(&units);

        // A stratum sampled completely has no variance. It counts neither as a stratum with one
        // unit nor in the factor of `singleunit(scaled)`.
        if fpc_factor == 0.0 {
            continue;
        }
        if nh < 2 {
            single_strata += 1;
            match svy.singleunit.as_str() {
                "certainty" => {}
                "centered" => {
                    total(units.start, &mut z);
                    for (z, mean) in z.iter_mut().zip(&grand_mean) {
                        *z -= mean;
                    }
                    let scaled: Vec<f64> = z.iter().map(|z| fpc_factor * z).collect();
                    add_products(&mut v, &scaled, &z, k, k);
                }
                "scaled" => {}
                _ => {
                    any_missing_single = true;
                }
            }
            continue;
        }
        multi_strata += 1;
        let nhf = nh as f64;
        let mut z_mean = vec![0.0; k];
        // The columns with a total other than zero. The others add nothing, unless the products
        // overflow.
        let mut used = vec![false; k];
        let mut is_small = true;
        for unit in units.clone() {
            total(unit, &mut z);
            for ((mean, used), z) in z_mean.iter_mut().zip(&mut used).zip(&z) {
                if center_strata {
                    *mean += z / nhf;
                }
                *used |= *z != 0.0;
                is_small &= z.abs() < 1e100;
            }
        }
        let used: Vec<usize> = (0..k).filter(|&c| used[c] || !is_small).collect();
        let m = used.len();
        let mut part: Vec<f64> = Vec::new();
        if m < k {
            part.extend(
                used.iter()
                    .flat_map(|a| used.iter().map(move |b| (a, b)))
                    .map(|(a, b)| v[a * k + b]),
            );
        }
        let sums = if m < k { &mut part } else { &mut v };
        let scale = fpc_factor * (nhf / (nhf - 1.0));
        let (mut scaled, mut centered) = (Vec::new(), Vec::new());
        for first in units.clone().step_by(rows_at_once(m)) {
            scaled.clear();
            centered.clear();
            for unit in first..units.end.min(first + rows_at_once(m)) {
                if svy.skips_unweighted && svy.weights[svy.units.rows_of(unit)[0]] == 0.0 {
                    continue;
                }
                total(unit, &mut z);
                centered.extend(used.iter().map(|&c| z[c] - z_mean[c]));
            }
            scaled.extend(centered.iter().map(|z| scale * z));
            add_products(sums, &scaled, &centered, m, m);
        }
        for (a, sums) in used.iter().zip(part.chunks(m.max(1))) {
            for (b, sum) in used.iter().zip(sums) {
                v[a * k + b] = *sum;
            }
        }
    }

    if svy.singleunit == "scaled" && single_strata > 0 && multi_strata > 0 {
        let factor = (multi_strata + single_strata) as f64 / multi_strata as f64;
        for entry in &mut v {
            *entry *= factor;
        }
    }
    if any_missing_single {
        // Stata stores 0 in `e(V)` for missing singleton-stratum variances rather than NaN.
        v.fill(0.0);
    }
    let centered = single_strata > 0 && svy.singleunit == "centered";
    let contributed = multi_strata > 0 || centered;
    (v, contributed && !any_missing_single)
}

/// The rank of a symmetric matrix: the number of pivots of `ml_common::sym_invsym_pivoted`, without
/// the inverse and with the products of many pivots at once.
fn rank_of(v: &[f64], p: usize) -> usize {
    const AT_ONCE: usize = 64;
    let first: Vec<f64> = v.iter().step_by(p + 1).copied().collect();
    let mut left = first.clone();
    let mut m = v.to_vec();
    // The rows of the pivots that `m` still lacks, and the same over the pivots.
    let (mut rows, mut shares) = (Vec::new(), Vec::new());
    for rank in 0..p {
        let is_pivot = |k: &usize| {
            first[*k].is_finite()
                && left[*k].is_finite()
                && left[*k] > (1e-9 * first[*k]).max(1e-19)
        };
        let largest = (0..p)
            .filter(is_pivot)
            .max_by(|a, b| left[*a].total_cmp(&left[*b]));
        let Some(k) = largest else {
            return rank;
        };
        let mut row = m[k * p..][..p].to_vec();
        for (pivot, shares) in rows.chunks(p).zip(shares.chunks(p)) {
            for (x, y) in row.iter_mut().zip(pivot) {
                *x += shares[k] * y;
            }
        }
        let pivot = left[k];
        for (left, x) in left.iter_mut().zip(&row) {
            let share = -x / pivot;
            *left += share * x;
            shares.push(share);
        }
        left[k] = 0.0;
        rows.extend(row);
        if rows.len() == AT_ONCE * p {
            add_products(&mut m, &shares, &rows, p, p);
            rows.clear();
            shares.clear();
        }
    }
    p
}

/// A matrix stored by row, with its rows and columns exchanged.
fn transposed(x: &[f64], columns: usize) -> Vec<f64> {
    let column = |j: usize| x[j..].iter().step_by(columns);
    (0..columns).flat_map(column).copied().collect()
}

/// The sums in each PSU of the influence scores `T(inverse * u)` of a fit with `k` coefficients.
/// `at` tells which rows of the sample the fit has. `add_scores` puts the `u` of some of them, one
/// row after the other, into an empty list, and `unscale` is `T`.
fn influence_totals(
    svy: &SvySampleRows,
    at: &[usize],
    inverse: &[f64],
    k: usize,
    mut add_scores: impl FnMut(Range<usize>, &mut Vec<f64>),
    unscale: impl Fn(&[f64], &mut [f64]),
) -> Vec<f64> {
    let inverse = transposed(inverse, k);
    let mut totals = vec![0.0; svy.n_psu * k];
    let mut u = Vec::new();
    let mut own = vec![0.0; k];
    for (start, at) in (0..)
        .step_by(rows_at_once(k))
        .zip(at.chunks(rows_at_once(k)))
    {
        u.clear();
        add_scores(start..start + at.len(), &mut u);
        let mut scores = vec![0.0; at.len() * k];
        add_products(&mut scores, &transposed(&u, k), &inverse, at.len(), k);
        for (&row, score) in at.iter().zip(scores.chunks(k)) {
            unscale(score, &mut own);
            let total = &mut totals[svy.units.of_row[row] * k..][..k];
            for (sum, x) in total.iter_mut().zip(&own) {
                *sum += x;
            }
        }
    }
    totals
}

#[derive(Default)]
pub(super) struct SvyPrefixOpts {
    pub(super) subpop_var: Option<String>,
    pub(super) subpop_if: Option<String>,
    level: Option<f64>,
    dof: Option<f64>,
    or: bool,
    rrr: bool,
    eform: bool,
    notable: bool,
    noheader: bool,
}

fn parse_svy_prefix(session: &StataSession, prefix: &str) -> Result<SvyPrefixOpts, SessionError> {
    let (main, opts_raw) = split_options(prefix);
    let main_trim = main.trim().to_ascii_lowercase();
    if !main_trim.is_empty() && !opt_is(&main_trim, "linearized", 3) {
        return Err(SessionError::not_implemented(format!("svy {main_trim}:")));
    }
    let mut subpop_var = None;
    let mut subpop_if = None;
    let mut level = None;
    let mut dof = None;
    let mut or = false;
    let mut rrr = false;
    let mut eform = false;
    let mut notable = false;
    let mut noheader = false;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if opt_is(&lower, "subpop", 3) {
            let raw = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("subpop() requires varname or if exp"))?;
            let (var_part, if_part, _) = extract_if_in(raw)?;
            let vt = var_part.trim();
            if !vt.is_empty() {
                let resolved = resolve_varlist(session.dataset(), vt, false)?;
                if resolved.len() != 1 {
                    return Err(SessionError::runtime(103, "too many variables in subpop()"));
                }
                subpop_var = Some(resolved[0].clone());
            }
            subpop_if = if_part;
        } else if opt_is(&lower, "level", 1) {
            level = Some(parse_level_option(opt.arg.as_deref())?);
        } else if lower == "dof" {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let val = arg
                .parse::<f64>()
                .ok()
                .filter(|d| d.is_finite() && *d > 0.0)
                .ok_or_else(|| SessionError::runtime(198, "option dof() incorrectly specified"))?;
            dof = Some(val);
        } else if lower == "or" && opt.arg.is_none() {
            or = true;
        } else if lower == "rrr" && opt.arg.is_none() {
            rrr = true;
        } else if opt_is(&lower, "eform", 5) {
            eform = true;
        } else if opt_is(&lower, "notable", 5) && opt.arg.is_none() {
            notable = true;
        } else if opt_is(&lower, "noheader", 4) && opt.arg.is_none() {
            noheader = true;
        } else if lower == "vce" {
            let arg = opt.arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            if !opt_is(&arg, "linearized", 3) {
                return Err(SessionError::not_implemented(format!("svy, vce({arg}):")));
            }
        } else if opt_is(&lower, "nodots", 5)
            || opt_is(&lower, "noisily", 3)
            || opt_is(&lower, "nolegend", 5)
        {
            // Accept display/logging options cleanly.
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on svy",
                opt.name
            )));
        }
    }
    if (or && eform) || (rrr && (or || eform)) {
        return Err(SessionError::runtime(
            198,
            "options or, rrr, and eform may not be combined",
        ));
    }
    Ok(SvyPrefixOpts {
        subpop_var,
        subpop_if,
        level,
        dof,
        or,
        rrr,
        eform,
        notable,
        noheader,
    })
}

/// The sample of a model. All its rows count as units if there is no PSU variable.
pub(super) fn build_svy_sample(
    session: &StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    cmd_if: Option<&str>,
    cmd_in: Option<&crate::commands::InRange>,
    required_vars: &[String],
    any_type_vars: &[String],
) -> Result<SvySampleRows, SessionError> {
    let names = [required_vars, any_type_vars];
    svy_sample(
        session,
        design,
        prefix,
        cmd_if,
        cmd_in,
        names,
        SvySampleOf::Model,
    )
}

/// What a survey sample is for.
#[derive(Clone, Copy, PartialEq)]
enum SvySampleOf {
    Model,
    Table,
    /// Means, totals and ratios, over groups of factor variables.
    Means,
    /// Shares of the levels of factor variables.
    Proportions,
}

/// Whether a factor variable cannot have the value. Black-box Stata 19.5: the largest level is that
/// of a `long`, and `1 + 1e-13` is not a level.
fn is_bad_level(x: f64) -> bool {
    x.fract() != 0.0 || !(0.0..=f64::from(i32::MAX)).contains(&x)
}

fn check_levels(
    names: &[String],
    columns: &[Option<&StataVariable>],
    rows: impl Iterator<Item = usize>,
) -> Result<(), SessionError> {
    for row in rows {
        for (name, column) in names.iter().zip(columns) {
            let x = column.and_then(|column| column.data().get_num(row)?.finite());
            if x.is_some_and(is_bad_level) {
                let message = format!("{name} must contain only nonnegative integer values");
                return Err(SessionError::runtime(452, message));
            }
        }
    }
    Ok(())
}

/// The rows, weights and units of a survey estimate. Without a PSU variable a mean counts in each
/// stratum only the rows with a weight. Without strata it counts all, but those without a weight
/// add nothing to the sum of squares (black-box Stata 19.5).
fn svy_sample(
    session: &StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    cmd_if: Option<&str>,
    cmd_in: Option<&crate::commands::InRange>,
    [required_vars, any_type_vars]: [&[String]; 2],
    purpose: SvySampleOf,
) -> Result<SvySampleRows, SessionError> {
    let of_means = purpose != SvySampleOf::Model;
    let n_obs = session.dataset().n_obs();
    for vname in [
        design.su1.as_deref().filter(|&s| s != "_n"),
        design.strata1.as_deref(),
        design.fpc1.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        if session.dataset().variable(vname).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {vname} not found"),
            ));
        }
    }
    let base_mask = eval_row_mask(session, cmd_if, cmd_in)?;
    let has_subpop = prefix.subpop_var.is_some() || prefix.subpop_if.is_some();
    let subpop_if_mask = if let Some(ref expr) = prefix.subpop_if {
        let expr = crate::estimation::postest::rewrite_row_expression(session, expr)?;
        Some(eval_row_mask(session, Some(&expr), None)?)
    } else {
        None
    };

    let w_ast = match &design.wexp {
        Some(wexp) => {
            let rhs = wexp.trim().strip_prefix('=').unwrap_or(wexp.trim()).trim();
            Some(parse_expr(rhs)?)
        }
        None => None,
    };

    let column = |name: &str| session.dataset().variable(name);
    // Looked up once and not for each row.
    let weight_column = match &w_ast {
        Some(Expr::Ident(name)) => column(name),
        _ => None,
    };
    let strata_column = design.strata1.as_deref().and_then(column);
    let psu_name = design.su1.as_deref().filter(|&name| name != "_n");
    let psu_column = psu_name.and_then(column);
    let fpc_column = design.fpc1.as_deref().and_then(column);
    let subpop_column = prefix.subpop_var.as_deref().and_then(column);
    let columns = |names: &[String]| names.iter().map(|name| column(name)).collect::<Vec<_>>();
    let required_columns = columns(required_vars);
    let any_type_columns = columns(any_type_vars);
    let number = |var: Option<&StataVariable>, row: usize| match var?.data().get_num(row) {
        Some(StataNum::Finite(x)) if x.is_finite() => Some(x),
        _ => None,
    };

    // Black-box Stata 19.5: the levels of `proportion` are checked first in the complete rows of the
    // `if`, then in the sample. Those of `over()` are checked first in the rows of the subpopulation
    // that have all `over()` variables, also without an outcome or a weight, then in all rows of the
    // strata that are not omitted. Without an outcome anywhere or a weight there is no first check.
    if purpose == SvySampleOf::Proportions {
        let is_complete = |row: &usize| {
            let mut columns = required_columns.iter();
            base_mask[*row] && columns.all(|column| number(*column, *row).is_some())
        };
        let complete = (0..n_obs).filter(is_complete);
        check_levels(required_vars, &required_columns, complete)?;
    }
    let (mut members, mut has_weight, mut has_values) = (Vec::new(), false, false);
    let mut rows = Vec::new();
    let mut in_subpop = Vec::new();
    let mut has_members = false;
    let mut unweighted = Vec::new();
    let mut weights = Vec::new();
    let mut strata = KeyCodes::new();
    let mut psus = KeyCodes::new();
    let mut fpcs_vec: Option<Vec<f64>> = design.fpc1.as_ref().map(|_| Vec::new());
    let mut esample = vec![false; n_obs];
    let mut drawn = (0.0, 0.0);

    for row in 0..n_obs {
        if !base_mask[row] {
            continue;
        }
        // Design variables must be valid on every row in the survey sample.
        // Black-box Stata 19.5: negative survey weights fail with r(402), while zero-weight
        // rows remain in the survey design sample (preserving N and df_r) with weight 0.
        let value = match (&w_ast, weight_column) {
            (_, Some(_)) => number(weight_column, row),
            (Some(ast), None) => match eval_expr(ast, session, Some(row))? {
                StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() => Some(v),
                _ => None,
            },
            (None, None) => Some(1.0),
        };
        let Some(w) = value else {
            continue;
        };
        if w < 0.0 {
            return Err(SessionError::runtime(402, "negative weights encountered"));
        }
        let key = |var: Option<&StataVariable>, default: usize| match var {
            Some(var) => KeyVal::read(var, row),
            None => Some(KeyVal::from_f64(default as f64)),
        };
        let (Some(st), Some(psu)) = (key(strata_column, 1), key(psu_column, row)) else {
            continue;
        };
        let fpc_val = if design.fpc1.is_some() {
            let Some(x) = number(fpc_column, row) else {
                continue;
            };
            if x < 0.0 {
                return Err(SessionError::runtime(462, "fpc must be nonnegative"));
            }
            Some(x)
        } else {
            None
        };

        // Determine subpopulation membership.
        let mut sub_ok = true;
        if prefix.subpop_var.is_some() {
            let Some(x) = number(subpop_column, row) else {
                continue;
            };
            sub_ok = x != 0.0;
        }
        if let Some(ref sm) = subpop_if_mask
            && !sm[row]
        {
            sub_ok = false;
        }

        // Model variables (`required_vars`) are required only for positive-weight active rows
        // (black-box Stata 19.5: zero-weight rows stay in the survey design sample for N/df_r
        // even when model variables are missing), whereas grouping/tabulation variables
        // (`any_type_vars`, e.g. `over()` or `svy: tabulate`) are required on every `sub_ok` row.
        let is_known = |var: &Option<&StataVariable>| number(*var, row).is_some();
        has_values = has_values || required_columns.iter().all(is_known);
        if sub_ok {
            has_members |= w > 0.0;
            let is_filled = |var: &Option<&StataVariable>| {
                is_known(var)
                    || var.is_some_and(|var| {
                        !var.storage_type().is_numeric() && KeyVal::read(var, row).is_some()
                    })
            };
            if any_type_columns.iter().all(is_filled) {
                has_weight |= w > 0.0;
                members.push(row);
            }
            if (w > 0.0 && !required_columns.iter().all(is_known))
                || !any_type_columns.iter().all(is_filled)
            {
                continue;
            }
        }

        if w > 0.0 || !sub_ok {
            drawn = (drawn.0 + 1.0, drawn.1 + w);
        } else {
            unweighted.push(rows.len());
        }
        rows.push(row);
        in_subpop.push(sub_ok && w > 0.0);
        weights.push(w);
        strata.push(&st);
        psus.push(&psu);
        if let (Some(vec), Some(fv)) = (&mut fpcs_vec, fpc_val) {
            vec.push(fv);
        }
        esample[row] = true;
    }

    if purpose == SvySampleOf::Means && has_weight && has_values {
        check_levels(any_type_vars, &any_type_columns, members.into_iter())?;
    }
    if !in_subpop.contains(&true) {
        // Black-box Stata 19.5: means count all rows of the design that have the variables, also
        // outside the subpopulation, and other commands complain only of one without weight.
        let without_values = if of_means {
            !has_values
        } else {
            has_members || rows.is_empty()
        };
        let (rc, message) = if !has_subpop || without_values {
            (2000, "no observations")
        } else if unweighted.is_empty() {
            (461, "no observations in subpop() subpopulation")
        } else {
            let zero = "all observations in subpop() subpopulation have zero weights";
            (461, zero)
        };
        return Err(SessionError::runtime(rc, message));
    }
    if purpose == SvySampleOf::Proportions {
        check_levels(required_vars, &required_columns, rows.iter().copied())?;
    }

    // Black-box Stata 19.5: strata with zero active (`subpop` & positive-weight) observations are
    // omitted from the estimation sample, reducing `e(N)`, `e(N_strata)`, `e(N_psu)`, `e(df_r)`,
    // and `e(N_pop)` while posting `e(N_strata_omit)`.
    let (stratum_keys, mut strata) = strata.finish();
    let (_, mut psus) = psus.finish();
    let whole = (of_means && !unweighted.is_empty()).then(|| {
        let mut in_subpop = in_subpop.clone();
        for i in unweighted {
            in_subpop[i] = true;
        }
        WholeSample {
            units: SvyUnits::new(&strata, &psus, &(0..rows.len()).collect::<Vec<_>>()),
            rows: rows.clone(),
            in_subpop,
        }
    });
    let mut n_strata_omit = 0usize;
    let mut omitted = Vec::new();
    let is_census = |fpcs: &Vec<f64>| fpcs.iter().all(|x| *x == 1.0);
    let census = fpcs_vec.as_ref().is_some_and(is_census);
    if has_subpop || weights.contains(&0.0) {
        let mut is_active = vec![false; stratum_keys.len()];
        for (&stratum, &sub) in strata.iter().zip(&in_subpop) {
            is_active[stratum] |= sub;
        }
        n_strata_omit = is_active.iter().filter(|active| !**active).count();
        if n_strata_omit > 0 {
            let kept: Vec<usize> = (0..rows.len()).filter(|&i| is_active[strata[i]]).collect();
            for (&row, &stratum) in rows.iter().zip(&strata) {
                esample[row] = is_active[stratum];
            }
            let outside = (0..rows.len()).filter(|&i| !is_active[strata[i]]);
            omitted = outside.map(|i| rows[i]).collect();
            rows = kept.iter().map(|&i| rows[i]).collect();
            in_subpop = kept.iter().map(|&i| in_subpop[i]).collect();
            weights = kept.iter().map(|&i| weights[i]).collect();
            strata = kept.iter().map(|&i| strata[i]).collect();
            psus = kept.iter().map(|&i| psus[i]).collect();
            fpcs_vec = fpcs_vec.map(|fpcs| kept.iter().map(|&i| fpcs[i]).collect());
        }
    }
    if purpose == SvySampleOf::Means {
        check_levels(any_type_vars, &any_type_columns, rows.iter().copied())?;
    }
    let rows_are_units = of_means && psu_name.is_none();
    let by_weight = rows_are_units && design.strata1.is_some();
    let counted = (0..rows.len()).filter(|&i| !by_weight || weights[i] > 0.0);
    let units = SvyUnits::new(&strata, &psus, &counted.collect::<Vec<_>>());

    // Validate FPC consistency and bounds within each stratum.
    // Note: `fv == 1.0` is valid in both rate mode (100% sampled certainty unit) and
    // population-size mode (`N_h = 1`), so only strictly fractional `(0, 1)` mixed with `> 1`
    // is an illegal mode conflict.
    if let Some(ref fpcs) = fpcs_vec {
        let mut of_stratum: Vec<Option<f64>> = vec![None; stratum_keys.len()];
        let mut saw_frac_rate = false;
        let mut saw_pop = false;
        for (&fv, &stratum) in fpcs.iter().zip(&strata) {
            if fv > 1.0 {
                saw_pop = true;
            } else if fv > 0.0 && fv < 1.0 {
                saw_frac_rate = true;
            }
            let first = *of_stratum[stratum].get_or_insert(fv);
            if (fv - first).abs() > 1e-12 * first.abs().max(1.0) {
                return Err(SessionError::runtime(
                    461,
                    "fpc for all observations within a stratum must be the same",
                ));
            }
        }
        if saw_frac_rate && saw_pop {
            return Err(SessionError::runtime(
                462,
                "fpc cannot mix sampling rates and population sizes across strata",
            ));
        }
        for (units, fv) in units.by_stratum().zip(of_stratum.into_iter().flatten()) {
            let nh = units.len() as f64;
            if fv > 1.0 && fv < nh {
                return Err(SessionError::runtime(
                    462,
                    "fpc must be <= 1 as a sampling rate, or >= number of PSUs as a population size",
                ));
            }
        }
    }

    let n_strata = units.strata.len() - 1;
    let n_psu = units.starts.len() - 1;
    let n_pop: f64 = weights.iter().sum();
    let n_sub = in_subpop.iter().filter(|&&b| b).count();
    let n_subpop: f64 = weights
        .iter()
        .zip(&in_subpop)
        .filter(|(_, b)| **b)
        .map(|(w, _)| *w)
        .sum();
    if n_subpop <= 0.0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    Ok(SvySampleRows {
        rows,
        omitted,
        in_subpop,
        weights,
        units,
        skips_unweighted: rows_are_units && !by_weight,
        census,
        fpcs: fpcs_vec,
        n_strata,
        n_strata_omit,
        n_psu,
        n_pop,
        n_sub,
        n_subpop,
        drawn,
        has_subpop,
        singleunit: design.singleunit.clone(),
        esample,
        whole,
    })
}

fn invert_symmetric(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut aug = vec![0.0; k * 2 * k];
    for r in 0..k {
        for c in 0..k {
            aug[r * 2 * k + c] = a[r * k + c];
        }
        aug[r * 2 * k + k + r] = 1.0;
    }
    for col in 0..k {
        let mut piv = col;
        let mut best = aug[col * 2 * k + col].abs();
        for r in (col + 1)..k {
            let v = aug[r * 2 * k + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best <= 1e-14 {
            return None;
        }
        if piv != col {
            for c in 0..(2 * k) {
                aug.swap(col * 2 * k + c, piv * 2 * k + c);
            }
        }
        let diag = aug[col * 2 * k + col];
        for c in 0..(2 * k) {
            aug[col * 2 * k + c] /= diag;
        }
        for r in 0..k {
            if r == col {
                continue;
            }
            let f = aug[r * 2 * k + col];
            if f != 0.0 {
                for c in 0..(2 * k) {
                    aug[r * 2 * k + c] -= f * aug[col * 2 * k + c];
                }
            }
        }
    }
    let mut inv = vec![0.0; k * k];
    for r in 0..k {
        for c in 0..k {
            inv[r * k + c] = aug[r * 2 * k + k + c];
        }
    }
    Some(inv)
}

fn solve_linear(a: &[f64], rhs: &[f64], k: usize) -> Option<Vec<f64>> {
    let inv = invert_symmetric(a, k)?;
    let mut out = vec![0.0; k];
    for r in 0..k {
        let mut acc = 0.0;
        for c in 0..k {
            acc += inv[r * k + c] * rhs[c];
        }
        out[r] = acc;
    }
    Some(out)
}

fn wald_f_stat(
    b: &[f64],
    v: &[f64],
    active_non_cons: &[usize],
    df_r: f64,
) -> Option<(f64, f64, f64)> {
    let m = active_non_cons.len();
    if m == 0 || df_r <= 0.0 {
        return None;
    }
    let k = b.len();
    let mut sub_v = vec![0.0; m * m];
    let mut sub_b = Vec::with_capacity(m);
    for (ri, &i) in active_non_cons.iter().enumerate() {
        sub_b.push(b[i]);
        for (ci, &j) in active_non_cons.iter().enumerate() {
            sub_v[ri * m + ci] = v[i * k + j];
        }
    }
    let rank = crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&sub_v, m);
    if rank < m {
        return None;
    }
    let inv = crate::estimation::ml_common::invert_sym(&sub_v, m)?;
    let mut quad = 0.0;
    for r in 0..m {
        for c in 0..m {
            quad += sub_b[r] * inv[r * m + c] * sub_b[c];
        }
    }
    if !quad.is_finite() || quad < 0.0 {
        return None;
    }
    let mf = m as f64;
    let d2 = df_r - mf + 1.0;
    if d2 <= 0.0 {
        return Some((mf, 0.0, f64::NAN));
    }
    let f_val = (d2 / (df_r * mf)) * quad;
    let p_val = crate::estimation::ml_common::f_tail(mf, d2, f_val.max(0.0));
    Some((mf, f_val, p_val))
}

fn effective_df_r(design: &SvyDesign, prefix: &SvyPrefixOpts, svy: &SvySampleRows) -> f64 {
    prefix
        .dof
        .or(design.dof)
        .unwrap_or((svy.n_psu as i64 - svy.n_strata as i64) as f64)
}

fn populate_common_svy_meta(
    scalars: &mut BTreeMap<String, StataScalar>,
    macros: &mut BTreeMap<String, String>,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    svy: &SvySampleRows,
    cmd_name: &str,
) {
    let df_r = effective_df_r(design, prefix, svy);
    scalars.insert("N".to_string(), StataScalar::Float(svy.rows.len() as f64));
    scalars.insert(
        "N_strata".to_string(),
        StataScalar::Float(svy.n_strata as f64),
    );
    let omitted = StataScalar::Float(svy.n_strata_omit as f64);
    scalars.insert("N_strata_omit".to_string(), omitted);
    let census = StataScalar::Float(f64::from(u8::from(svy.census)));
    scalars.insert("census".to_string(), census);
    scalars.insert("N_psu".to_string(), StataScalar::Float(svy.n_psu as f64));
    scalars.insert("N_pop".to_string(), StataScalar::Float(svy.n_pop));
    scalars.insert("df_r".to_string(), StataScalar::Float(df_r));
    scalars.insert(
        "stages".to_string(),
        StataScalar::Float(design.stages as f64),
    );
    let [_, single] = svy.certain_and_single_strata();
    let singleton = StataScalar::Float(f64::from(u8::from(single > 0)));
    scalars.insert("singleton".to_string(), singleton);
    scalars.insert("stages_wt".to_string(), StataScalar::Float(0.0));
    if svy.has_subpop {
        scalars.insert("N_sub".to_string(), StataScalar::Float(svy.n_sub as f64));
        scalars.insert("N_subpop".to_string(), StataScalar::Float(svy.n_subpop));
        let is_used = |unit: &usize| svy.units.rows_of(*unit).iter().any(|&i| svy.in_subpop[i]);
        let used = (0..svy.n_psu).filter(is_used).count();
        scalars.insert("N_subpsu".to_string(), StataScalar::Float(used as f64));
    }

    macros.insert("prefix".to_string(), "svy".to_string());
    macros.insert("estat_cmd".to_string(), "svy_estat".to_string());
    macros.insert("cmd".to_string(), cmd_name.to_string());
    macros.insert("cmdname".to_string(), cmd_name.to_string());
    macros.insert("vce".to_string(), "linearized".to_string());
    macros.insert("vcetype".to_string(), "Linearized".to_string());
    macros.insert("singleunit".to_string(), design.singleunit.clone());
    macros.insert("properties".to_string(), "b V".to_string());
    if matches!(cmd_name, "mean" | "proportion" | "tabulate" | "total") {
        macros.insert("predict".to_string(), "_no_predict".to_string());
    }
    if svy.has_subpop {
        let sub_desc = match (&prefix.subpop_var, &prefix.subpop_if) {
            (Some(v), Some(cond)) => format!("{v} if {}", cond.trim()),
            (Some(v), None) => v.clone(),
            (None, Some(cond)) => format!("if {}", cond.trim()),
            (None, None) => String::new(),
        };
        if !sub_desc.is_empty() {
            macros.insert("subpop".to_string(), sub_desc);
        }
    }
    if let Some(v) = design.su1.as_ref().filter(|v| *v != "_n") {
        macros.insert("su1".to_string(), v.clone());
    }
    if let Some(v) = &design.strata1 {
        macros.insert("strata1".to_string(), v.clone());
    }
    if let Some(v) = &design.fpc1 {
        macros.insert("fpc1".to_string(), v.clone());
    }
    if let Some(v) = &design.wtype {
        macros.insert("wtype".to_string(), v.clone());
    }
    if let Some(v) = &design.wvar {
        macros.insert("wvar".to_string(), v.clone());
    }
    if let Some(v) = &design.wexp {
        macros.insert("wexp".to_string(), v.clone());
    }
}

/// Execute `svy [vcetype] [, options] : command`.
pub fn exec_svy(
    session: &mut StataSession,
    prefix_tail: &str,
    cmd_rest: &str,
) -> Result<(), SessionError> {
    let design = SvyDesign::load(session)
        .ok_or_else(|| SessionError::runtime(119, "data not set up for svy, use svyset"))?;
    if design.stages > 1 {
        return Err(SessionError::not_implemented("multi-stage svy:"));
    }
    if design.vce != "linearized" {
        return Err(SessionError::not_implemented(format!(
            "svy vce({})",
            design.vce
        )));
    }
    let prefix = parse_svy_prefix(session, prefix_tail)?;
    let cmd_trimmed = cmd_rest.trim();
    let (cmd_word, cmd_args) = match cmd_trimmed.find(|c: char| c.is_whitespace() || c == ',') {
        Some(idx) => (&cmd_trimmed[..idx], cmd_trimmed[idx..].trim()),
        None => (cmd_trimmed, ""),
    };
    let lower = cmd_word.to_ascii_lowercase();
    let allows_prefix_or = opt_is(&lower, "logit", 4)
        || lower == "logistic"
        || opt_is(&lower, "ologit", 4)
        || (lower == "fracreg" && cmd_args.trim().starts_with("logit"));
    if prefix.or && !allows_prefix_or {
        return Err(SessionError::runtime(198, "option or not allowed"));
    }
    if prefix.rrr && !opt_is(&lower, "mlogit", 4) {
        return Err(SessionError::runtime(198, "option rrr not allowed"));
    }
    if prefix.eform && opt_is(&lower, "mlogit", 4) {
        return Err(SessionError::runtime(198, "option eform not allowed"));
    }
    if matches!(&*lower, "mean" | "total") {
        // A `svy:` that ends its word comes without the blank after it.
        let blank = if prefix_tail.is_empty() { " " } else { "" };
        let line = format!("svy {prefix_tail}:{blank}{cmd_rest}");
        let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        exec_svy_mean_total(session, &design, &prefix, cmd_args, &line, lower == "total")
    } else if opt_is(&lower, "proportion", 4) {
        exec_svy_proportion(session, &design, &prefix, cmd_args)
    } else if opt_is(&lower, "tabulate", 2) {
        exec_svy_tabulate(session, &design, &prefix, cmd_args)
    } else if opt_is(&lower, "regress", 3) {
        exec_svy_regress(session, &design, &prefix, cmd_args)
    } else if opt_is(&lower, "logit", 4) {
        exec_svy_glm_like(session, &design, &prefix, cmd_args, SvyGlmKind::Logit)
    } else if lower == "logistic" {
        exec_svy_glm_like(session, &design, &prefix, cmd_args, SvyGlmKind::Logistic)
    } else if opt_is(&lower, "probit", 4) {
        exec_svy_glm_like(session, &design, &prefix, cmd_args, SvyGlmKind::Probit)
    } else if opt_is(&lower, "poisson", 4) {
        exec_svy_glm_like(session, &design, &prefix, cmd_args, SvyGlmKind::Poisson)
    } else if opt_is(&lower, "ologit", 4) {
        exec_svy_ordered(
            session,
            &design,
            &prefix,
            cmd_args,
            crate::estimation::discrete::OrderedLink::Logit,
        )
    } else if opt_is(&lower, "oprobit", 4) {
        exec_svy_ordered(
            session,
            &design,
            &prefix,
            cmd_args,
            crate::estimation::discrete::OrderedLink::Probit,
        )
    } else if opt_is(&lower, "mlogit", 4) {
        exec_svy_mlogit(session, &design, &prefix, cmd_args)
    } else if lower == "fracreg" {
        let trimmed = cmd_args.trim();
        let (sub_tok, sub_rest) = match trimmed.find(char::is_whitespace) {
            Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
            None => (trimmed, ""),
        };
        let kind = match sub_tok {
            "logit" => SvyGlmKind::FracregLogit,
            "probit" => SvyGlmKind::FracregProbit,
            other => {
                return Err(SessionError::runtime(
                    198,
                    format!("{other} not a valid estimator"),
                ));
            }
        };
        exec_svy_glm_like(session, &design, &prefix, sub_rest, kind)
    } else {
        Err(SessionError::not_implemented(format!("svy: {cmd_word}")))
    }
}

/// The rows and weights behind survey means, `e(_N)` and `e(_N_subp)`, and their variances in a
/// simple random sample: `e(V_srs)` if all rows are drawn and, `by_group`, `e(V_srssub)` if those of
/// each group are. With an `fpc()` their `wr` versions are those of drawing with replacement.
///
/// `moments` are the sums of `w (x - mean) (y - mean)` over the squared weight of the group. The
/// variances of `totals` need those sums themselves and, if all rows are drawn, those around the
/// means over all rows, where a variable is zero outside its group. Black-box Stata 19.5: the rows of
/// the omitted strata count for the means but not for the sums around them.
fn srs_matrices(
    svy: &SvySampleRows,
    counts: &[f64],
    mut moments: Vec<f64>,
    group_w: &[f64],
    stripes: &[(String, String)],
    by_group: bool,
    totals: Option<&[f64]>,
) -> BTreeMap<String, StataMatrix> {
    let p = stripes.len();
    let mut around_all = Vec::new();
    if let Some(totals) = totals {
        let all = svy.drawn.1;
        let mean_share = (2.0 - svy.n_pop / all) / all;
        for (i, row) in moments.chunks_mut(p).enumerate() {
            let group = i % group_w.len();
            let w = group_w[group];
            let around = |m: f64, j: usize, share: f64| m + totals[i] * totals[j] * share;
            for (j, m) in row.iter_mut().enumerate() {
                *m *= w * w;
                around_all.push(around(*m, j, -mean_share));
            }
            if w > 0.0 {
                for j in (group..p).step_by(group_w.len()) {
                    around_all[i * p + j] = around(row[j], j, 1.0 / w - mean_share);
                }
            }
        }
    }
    let is_drawn = |row: &usize| svy.fpcs.as_ref().is_none_or(|fpcs| fpcs[*row] != 1.0);
    let mut drawn_units = svy.units.by_stratum().map(|units| {
        let is_drawn = |unit: &usize| svy.units.rows_of(*unit).iter().any(is_drawn);
        units.filter(is_drawn).count()
    });
    // A stratum with a single unit leaves no variance at all.
    if svy.singleunit == "missing" && drawn_units.any(|units| units == 1) {
        moments.fill(0.0);
        around_all.fill(0.0);
    }
    let around_all = if totals.is_some() {
        &around_all
    } else {
        &moments
    };
    let mut out = BTreeMap::new();
    let mut post = |name: &str, rows: &[(String, String)], values: Vec<f64>| {
        let matrix = StataMatrix {
            rows: rows.len(),
            cols: p,
            row_stripes: rows.to_vec(),
            col_stripes: stripes.to_vec(),
            values: values.into_iter().map(MatrixCell::Finite).collect(),
            notes: Default::default(),
        };
        out.insert(name.to_string(), matrix);
    };
    let scaled = |moments: &[f64], factor: &dyn Fn(usize) -> f64| -> Vec<f64> {
        let cell = |(at, m): (usize, &f64)| m * factor(at / p % group_w.len());
        moments.iter().enumerate().map(cell).collect()
    };
    let share = |w: f64, n: f64| if n > 1.0 { w / (n - 1.0) } else { 0.0 };
    let whole = share(svy.drawn.1, svy.drawn.0);
    let own = |g: usize| share(group_w[g], counts[g]);
    if svy.fpcs.is_some() {
        let left = 1.0 - svy.rows.len() as f64 / svy.n_pop;
        post("V_srs", stripes, scaled(around_all, &|_| whole * left));
        post("V_srswr", stripes, scaled(around_all, &|_| whole));
        if by_group {
            let left = |g: usize| 1.0 - counts[g] / group_w[g].max(f64::MIN_POSITIVE);
            post("V_srssub", stripes, scaled(&moments, &|g| own(g) * left(g)));
            post("V_srssubwr", stripes, scaled(&moments, &own));
        }
    } else {
        post("V_srs", stripes, scaled(around_all, &|_| whole));
        if by_group {
            post("V_srssub", stripes, scaled(&moments, &own));
        }
    }
    let row = match stripes {
        [(_, name)] if !name.contains('@') => name.clone(),
        _ => "r1".to_string(),
    };
    let row = [(String::new(), row)];
    let by_slot = |x: &[f64]| (0..p).map(|j| x[j % x.len()]).collect::<Vec<f64>>();
    post("_N", &row, by_slot(counts));
    post("_N_subp", &row, by_slot(group_w));
    out
}

/// The groups that occur in each PSU: one cell for each.
struct SvyCells {
    /// The cell of each row that has a group.
    of_row: Vec<usize>,
    /// The group of each cell. The cells of one unit follow those of the other.
    groups: Vec<usize>,
    /// Where the cells of each unit start, and their number.
    starts: Vec<usize>,
}

impl SvyCells {
    fn new(units: &SvyUnits, row_groups: &[Option<usize>], n_groups: usize) -> Self {
        let mut cells = Self {
            of_row: vec![0; row_groups.len()],
            groups: Vec::new(),
            starts: vec![0],
        };
        // The last cell of each group.
        let mut last = vec![None; n_groups];
        for unit in 0..units.starts.len() - 1 {
            let start = cells.groups.len();
            for &row in units.rows_of(unit) {
                let Some(group) = row_groups[row] else {
                    continue;
                };
                if last[group].is_none_or(|cell| cell < start) {
                    last[group] = Some(cells.groups.len());
                    cells.groups.push(group);
                }
                cells.of_row[row] = last[group].unwrap_or(start);
            }
            cells.starts.push(cells.groups.len());
        }
        cells
    }

    /// How many units, and how many strata, each group occurs in.
    fn units_and_strata_of_groups(&self, units: &SvyUnits, n_groups: usize) -> [Vec<f64>; 2] {
        let mut counts = [vec![0.0; n_groups], vec![0.0; n_groups]];
        let mut last = vec![usize::MAX; n_groups];
        for (stratum, units) in units.by_stratum().enumerate() {
            for &group in &self.groups[self.starts[units.start]..self.starts[units.end]] {
                counts[0][group] += 1.0;
                if last[group] != stratum {
                    last[group] = stratum;
                    counts[1][group] += 1.0;
                }
            }
        }
        counts
    }
}

fn exec_svy_mean_total(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
    line: &str,
    is_total: bool,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut level = prefix.level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    let mut over_vars: Vec<String> = Vec::new();
    let mut over_option = String::new();
    let mut display = DisplayOptions {
        noheader: prefix.noheader,
        notable: prefix.notable,
        ..DisplayOptions::default()
    };
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if let Some(d) = abbreviated_display_option(&lower)
            && opt.arg.is_none()
        {
            display.set(d);
            continue;
        }
        if lower == "over" {
            let raw = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("over() requires a varlist"))?;
            let (ov_main, _) = split_options(raw);
            over_vars.extend(resolve_varlist(session.dataset(), ov_main.trim(), false)?);
            let words: Vec<&str> = raw.split_whitespace().collect();
            over_option = format!(" over({})", words.join(" "));
        } else if opt_is(&lower, "level", 1) {
            level = parse_level_option(opt.arg.as_deref())?;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let vars = resolve_varlist_as_listed(session.dataset(), varlist_raw.trim(), false)?;
    if vars.is_empty() {
        return Err(SessionError::syntax("varlist required"));
    }
    for ov in &over_vars {
        if session
            .dataset()
            .variable(ov)
            .is_none_or(|v| !v.storage_type().is_numeric())
        {
            return Err(SessionError::type_mismatch(format!(
                "over() variable {ov} must be numeric"
            )));
        }
    }
    let names = [&*vars, &*over_vars];
    let (cmd_if, cmd_in) = (if_expr.as_deref(), in_range.as_ref());
    let svy = svy_sample(
        session,
        design,
        prefix,
        cmd_if,
        cmd_in,
        names,
        SvySampleOf::Means,
    )?;

    // The group of each row in the subpopulation. One without weight counts for the groups, and if
    // there are several of them for their strata and units: black-box Stata 19.5.
    let over_columns: Vec<&StataVariable> = over_vars
        .iter()
        .filter_map(|name| session.dataset().variable(name))
        .collect();
    let (rows, in_subpop) = match &svy.whole {
        Some(whole) => (&whole.rows, &whole.in_subpop),
        None => (&svy.rows, &svy.in_subpop),
    };
    let mut keys = KeyCodes::new();
    let mut key = Vec::with_capacity(over_vars.len());
    for (&row, _) in rows.iter().zip(in_subpop).filter(|(_, sub)| **sub) {
        key.clear();
        for column in &over_columns {
            let x = column.data().get_num(row).and_then(StataNum::finite);
            let x = x.ok_or_else(|| SessionError::runtime(2000, "missing over() key"))?;
            key.push(x as i64);
        }
        keys.push(&key);
    }
    let (found, codes) = keys.finish();
    let (over_groups, places) = OverCells::new(session, &over_vars, found, vars.len())?;
    let mut codes = codes.into_iter().map(|code| places[code]);
    let group = |sub: &bool| sub.then(|| codes.next()).flatten();
    let all_groups: Vec<Option<usize>> = in_subpop.iter().map(group).collect();
    let n_over = over_groups.len();
    let mut whole_counts = None;
    let row_groups = if let Some(whole) = &svy.whole {
        if over_groups.n_found() > 1 {
            let cells = SvyCells::new(&whole.units, &all_groups, n_over);
            whole_counts = Some(cells.units_and_strata_of_groups(&whole.units, n_over));
        }
        // `svy.rows` are some of `whole.rows`, in the same order.
        let mut all = whole.rows.iter().zip(&all_groups);
        let group = |(row, sub): (&usize, &bool)| {
            let group = all.find(|(other, _)| *other == row);
            group.and_then(|(_, group)| *group).filter(|_| *sub)
        };
        svy.rows.iter().zip(&svy.in_subpop).map(group).collect()
    } else {
        all_groups
    };
    let grouped_rows = || {
        let rows = row_groups.iter().enumerate();
        rows.filter_map(|(i, group)| Some((i, (*group)?)))
    };

    let p = vars.len() * n_over;
    let mut sums = vec![0.0; p];
    let mut group_w = vec![0.0; p];
    let stripes = over_groups.stripes(&vars);

    let columns: Vec<&StataVariable> = vars
        .iter()
        .filter_map(|name| session.dataset().variable(name))
        .collect();
    let value = |column: &StataVariable, i: usize| match column.data().get_num(svy.rows[i]) {
        Some(StataNum::Finite(y)) => Some(y),
        _ => None,
    };
    for (i, group) in grouped_rows() {
        let w = svy.weights[i];
        for (vi, column) in columns.iter().enumerate() {
            if let Some(y) = value(column, i) {
                sums[vi * n_over + group] += w * y;
                group_w[vi * n_over + group] += w;
            }
        }
    }
    let mean_of = |(sum, den): (&f64, &f64)| if *den > 0.0 { sum / den } else { 0.0 };
    let means: Vec<f64> = sums.iter().zip(&group_w).map(mean_of).collect();

    // The sums of the scores in each cell, that is in each group that a unit has: a score is zero
    // for all other groups.
    let n_vars = vars.len();
    let cells = SvyCells::new(&svy.units, &row_groups, n_over);
    let mut totals = vec![0.0; cells.groups.len() * n_vars];
    let mut counts = vec![0.0; n_over];
    let mut group_moments = vec![0.0; n_over * n_vars * n_vars];
    let mut score = vec![0.0; n_vars];
    for (i, group) in grouped_rows() {
        let cell = cells.of_row[i];
        let w = svy.weights[i];
        let cell_sums = totals[cell * n_vars..].iter_mut();
        for (vi, ((score, sum), column)) in
            score.iter_mut().zip(cell_sums).zip(&columns).enumerate()
        {
            let slot = vi * n_over + group;
            let y = value(column, i);
            *score = match y {
                Some(y) if group_w[slot] > 0.0 => w * (y - means[slot]) / group_w[slot],
                _ => 0.0,
            };
            *sum += match y {
                Some(y) if is_total => w * y,
                _ if is_total => 0.0,
                _ => *score,
            };
        }
        counts[group] += 1.0;
        let moments = &mut group_moments[group * n_vars * n_vars..][..n_vars * n_vars];
        // Half of it is enough: `x * y / w` has the bits of `y * x / w`.
        for (a, &x) in score.iter().enumerate() {
            add_shares(&mut moments[a * n_vars..][a..n_vars], x, &score[a..], w);
        }
    }

    let v = linearized_vce(&svy, p, true, |unit, z| {
        for cell in cells.starts[unit]..cells.starts[unit + 1] {
            let slots = z[cells.groups[cell]..].iter_mut().step_by(n_over);
            for (z, total) in slots.zip(&totals[cell * n_vars..]) {
                *z += total;
            }
        }
    })
    .0;
    let (cmd_name, depvar) = if is_total {
        ("total", "Total")
    } else {
        ("mean", "Mean")
    };
    let mut scalars = BTreeMap::new();
    let mut macros = BTreeMap::new();
    populate_common_svy_meta(&mut scalars, &mut macros, design, prefix, &svy, cmd_name);
    for (name, x) in [
        ("N_over", over_groups.n_found()),
        ("k_eq", 1),
        ("rank", rank_of(&v, p)),
        ("version", 2),
    ] {
        scalars.insert(name.to_string(), StataScalar::Float(x as f64));
    }
    let varlist = vars.join(" ");
    let [found, all] = over_groups.namelists();
    let mut dimensions = over_vars.clone();
    if vars.len() > 1 {
        dimensions.push("_term".to_string());
    }
    for (name, text) in [
        ("title", format!("Survey: {depvar} estimation")),
        ("command", format!("{cmd_name} {varlist},{over_option}")),
        ("cmdline", line.to_string()),
        ("varlist", varlist),
        ("depvar", depvar.to_string()),
        ("marg_dims", dimensions.join(" ")),
        ("marginsnotok", "_ALL".to_string()),
        ("_r_z__CL", "t".to_string()),
        ("_r_z_abs__CL", "|t|".to_string()),
        ("over", over_vars.join(" ")),
        ("over_namelist", found),
        ("OVER_NAMELIST", all),
    ] {
        if !text.is_empty() {
            macros.insert(name.to_string(), text);
        }
    }
    let by_group = svy.has_subpop || !over_vars.is_empty();
    let mut moments = vec![0.0; p * p];
    for (at, x) in group_moments.iter().enumerate() {
        let (group, a, b) = (at / (n_vars * n_vars), at / n_vars % n_vars, at % n_vars);
        if a <= b {
            moments[(a * n_over + group) * p + b * n_over + group] = *x;
            moments[(b * n_over + group) * p + a * n_over + group] = *x;
        }
    }
    let mut extra_matrices = srs_matrices(
        &svy,
        &counts,
        moments,
        &group_w[..n_over],
        &stripes,
        by_group,
        is_total.then_some(&sums[..]),
    );
    let mut post_row = |name: &str, columns: Option<&[(String, String)]>, values: Vec<f64>| {
        let numbered = |j| (String::new(), format!("c{j}"));
        let numbered = || (1..=values.len()).map(numbered).collect();
        let matrix = StataMatrix {
            rows: 1,
            cols: values.len(),
            row_stripes: vec![(String::new(), "r1".to_string())],
            col_stripes: columns.map_or_else(numbered, <[_]>::to_vec),
            values: values.into_iter().map(MatrixCell::Finite).collect(),
            notes: Default::default(),
        };
        extra_matrices.insert(name.to_string(), matrix);
    };
    let [certain, single] = svy.certain_and_single_strata();
    post_row("_N_strata", None, vec![svy.n_strata as f64]);
    post_row("_N_strata_certain", None, vec![certain as f64]);
    post_row("_N_strata_single", None, vec![single as f64]);
    if !over_vars.is_empty() {
        let [mut units, strata] = match whole_counts {
            Some(counts) => counts,
            None if n_over == 1 && !svy.has_subpop => {
                [vec![svy.n_psu as f64], vec![svy.n_strata as f64]]
            }
            None => cells.units_and_strata_of_groups(&svy.units, n_over),
        };
        // Rows are units only with a weight.
        if design.su1.as_deref().is_none_or(|unit| unit == "_n") {
            units.clone_from(&counts);
        }
        let repeated = |x: &[f64]| x.repeat(n_vars);
        post_row("_N_overpsu", Some(&stripes), repeated(&units));
        post_row("_N_overstrata", Some(&stripes), repeated(&strata));
    }
    let b_out = if is_total { sums } else { means };
    post_row("error", None, over_groups.errors(&group_w, &b_out, &v));

    let result = EstimationResult {
        cmd: cmd_name.to_string(),
        depvar: String::new(),
        title: macros["title"].clone(),
        stripes,
        b: b_out,
        v,
        scalars,
        macros,
        extra_matrices,
        esample: svy.esample,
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
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)?;
    Ok(())
}

fn exec_svy_proportion(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut level = prefix.level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    let mut display = DisplayOptions {
        noheader: prefix.noheader,
        notable: prefix.notable,
        ..DisplayOptions::default()
    };
    let mut percent = false;
    let mut citype = crate::estimation::mean::default_citype(session).to_string();
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if let Some(d) = abbreviated_display_option(&lower)
            && opt.arg.is_none()
        {
            display.set(d);
            continue;
        }
        if opt_is(&lower, "level", 1) {
            level = parse_level_option(opt.arg.as_deref())?;
        } else if lower == "percent" || lower == "per" {
            percent = true;
        } else if lower == "citype" {
            let raw = opt.arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            if raw == "logit" || raw == "wald" {
                citype = raw;
            } else {
                return Err(SessionError::not_implemented(format!(
                    "svy: proportion, citype({raw})"
                )));
            }
        } else if lower == "nolabel" || lower == "nolab" {
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    if vars.is_empty() {
        return Err(SessionError::syntax("varlist required"));
    }
    for vname in &vars {
        if session
            .dataset()
            .variable(vname)
            .is_none_or(|v| !v.storage_type().is_numeric())
        {
            return Err(SessionError::type_mismatch(format!(
                "variable {vname} must be numeric"
            )));
        }
    }
    let (cmd_if, cmd_in) = (if_expr.as_deref(), in_range.as_ref());
    let shares = SvySampleOf::Proportions;
    let svy = svy_sample(
        session,
        design,
        prefix,
        cmd_if,
        cmd_in,
        [&vars, &[]],
        shares,
    )?;

    let sub_at: Vec<usize> = (0..svy.rows.len()).filter(|&i| svy.in_subpop[i]).collect();
    let mut stripes: Vec<(String, String)> = Vec::new();
    // For each variable, the slot of each row in the subpopulation.
    let mut row_slots: Vec<Vec<usize>> = Vec::new();
    let columns = vars.iter().map(|name| session.dataset().variable(name));
    let columns: Vec<Option<&StataVariable>> = columns.collect();
    let value = |column: Option<&StataVariable>, row: usize| match column?.data().get_num(row) {
        Some(StataNum::Finite(x)) => Some(x),
        _ => None,
    };
    // The categories come from all rows of the sample that have a value in each variable, also from
    // those that do not count. The ones that do come first here.
    let others = (0..svy.rows.len()).filter(|&i| !svy.in_subpop[i]);
    let others = others.map(|i| svy.rows[i]).chain(svy.omitted.clone());
    let others = others.filter(|&row| columns.iter().all(|var| value(*var, row).is_some()));
    let of_levels = sub_at.iter().map(|&i| svy.rows[i]).chain(others);
    let of_levels: Vec<usize> = of_levels.collect();
    for (vname, column) in vars.iter().zip(&columns) {
        let mut levels = KeyCodes::new();
        for x in of_levels.iter().filter_map(|&row| value(*column, row)) {
            levels.push(&KeyVal::from_f64(x));
        }
        let (uniq, codes) = levels.finish();
        let codes = codes.iter().take(sub_at.len());
        row_slots.push(codes.map(|code| stripes.len() + code).collect());
        for (ci, kv) in uniq.into_iter().enumerate() {
            let label = match &kv {
                KeyVal::Num(ord) => {
                    let bits = if (ord & (1u64 << 63)) != 0 {
                        ord ^ (1u64 << 63)
                    } else {
                        !ord
                    };
                    let iv = f64::from_bits(bits).round() as i64;
                    if ci == 0 {
                        format!("{iv}bn.{vname}")
                    } else {
                        format!("{iv}.{vname}")
                    }
                }
                KeyVal::Missing(_) => format!(".{vname}"),
                KeyVal::Str(s) => format!("{}.{vname}", String::from_utf8_lossy(s)),
            };
            stripes.push((String::new(), label));
        }
    }

    let p = stripes.len();
    let mut b_out = vec![0.0; p];
    let w_sub = svy.n_subpop;
    for slots in &row_slots {
        for (&slot, &i) in slots.iter().zip(&sub_at) {
            b_out[slot] += svy.weights[i];
        }
    }
    for b in &mut b_out {
        *b /= w_sub;
    }

    // The score of a row is `w * (indicator - b) / w_sub`.
    let mut place = vec![None; svy.rows.len()];
    for (at, &i) in sub_at.iter().enumerate() {
        place[i] = Some(at);
    }
    let mut deviations: Vec<f64> = b_out.iter().map(|b| 0.0 - b).collect();
    let v = linearized_vce(&svy, p, true, |unit, z| {
        for &i in svy.units.rows_of(unit) {
            let Some(at) = place[i] else {
                continue;
            };
            for slots in &row_slots {
                deviations[slots[at]] = 1.0 - b_out[slots[at]];
            }
            add_shares(z, svy.weights[i], &deviations, w_sub);
            for slots in &row_slots {
                deviations[slots[at]] = 0.0 - b_out[slots[at]];
            }
        }
    })
    .0;
    let df_r = effective_df_r(design, prefix, &svy);
    let mut scalars = BTreeMap::new();
    let mut macros = BTreeMap::new();
    populate_common_svy_meta(
        &mut scalars,
        &mut macros,
        design,
        prefix,
        &svy,
        "proportion",
    );
    macros.insert("varlist".to_string(), vars.join(" "));
    macros.insert(
        "title".to_string(),
        "Survey: Proportion estimation".to_string(),
    );

    let table_stripes = stripes.clone();
    let table_b = b_out.clone();
    // Only a share of the whole population is known to have a standard error of zero.
    let mut table_v = v.clone();
    for (j, share) in b_out.iter().enumerate() {
        let at = j * (b_out.len() + 1);
        if v[at] == 0.0 && !(svy.census && *share != 0.0) {
            table_v[at] = f64::NAN;
        }
    }
    let result = EstimationResult {
        cmd: "proportion".to_string(),
        depvar: String::new(),
        title: "Survey: Proportion estimation".to_string(),
        stripes,
        b: b_out,
        v,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: svy.esample,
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
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)?;
    let publish = match display.notable {
        true => crate::estimation::mean::store_proportion_r_table,
        false => crate::estimation::mean::publish_proportion_r_table,
    };
    publish(
        session,
        &table_stripes,
        &table_b,
        &table_v,
        df_r,
        level,
        &citype,
        percent,
    );
    Ok(())
}

fn split_svy_depvar_rhs(
    session: &StataSession,
    varlist_raw: &str,
) -> Result<(String, crate::estimation::factor::ParsedTermList), SessionError> {
    let trimmed = varlist_raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("dependent variable required"));
    }
    let (dep_raw, rhs_raw) = crate::estimation::factor::split_first_var_token(trimmed)?;
    let depvar =
        crate::estimation::factor::strip_depvar_continuous_ops(session.dataset(), &dep_raw)?;
    let rhs_expanded = expand_plain_wildcards(session.dataset(), rhs_raw)?;
    let rhs_terms = parse_factor_varlist(&rhs_expanded)?;
    Ok((depvar, rhs_terms))
}

fn expand_svy_design(
    session: &StataSession,
    rhs_terms: &crate::estimation::factor::ParsedTermList,
    sub_rows: &[usize],
    depvar: &str,
    include_constant: bool,
) -> Result<ExpandedDesignMatrix, SessionError> {
    let sample = SampleIndexMap::from_kept_rows(session.dataset().n_obs(), sub_rows.to_vec());
    expand_design_matrix(
        session.dataset(),
        &sample,
        rhs_terms,
        depvar,
        include_constant,
    )
}

/// Weighted column standardization for numerically stable `svy: regress` and `svy:` GLM
/// estimation (invariant to large regressor shifts like `x + 1e8` and rescalings like `x / 1e4`).
struct SvyColScaling {
    means: Vec<f64>,
    scales: Vec<f64>,
    cons_pos: Option<usize>,
}

impl SvyColScaling {
    fn fit(
        columns: &[&[f64]],
        sub_w: &[f64],
        active: &[usize],
        stripes: &[(String, String)],
    ) -> Self {
        let k = active.len();
        let cons_pos = active.iter().position(|&fc| stripes[fc].1 == "_cons");
        let wsum: f64 = sub_w.iter().copied().sum();
        let mut means = vec![0.0; k];
        let mut scales = vec![1.0; k];
        if wsum <= 0.0 {
            return Self {
                means,
                scales,
                cons_pos,
            };
        }
        let spreads = if cons_pos.is_some() {
            means = column_sums(columns, sub_w, |_, w, x| w * x);
            for (j, mean) in means.iter_mut().enumerate() {
                *mean = if Some(j) == cons_pos {
                    0.0
                } else {
                    *mean / wsum
                };
            }
            column_sums(columns, sub_w, |j, w, x| w * (x - means[j]).powi(2))
        } else {
            column_sums(columns, sub_w, |_, w, x| w * x * x)
        };
        for (j, (scale, spread)) in scales.iter_mut().zip(spreads).enumerate() {
            let sd = (spread / wsum).sqrt();
            if Some(j) != cons_pos && sd.is_finite() && sd > 1e-30 {
                *scale = sd;
            }
        }
        Self {
            means,
            scales,
            cons_pos,
        }
    }

    /// Appends the standardized `rows` to `z`, one after the other.
    fn add_standardized(&self, columns: &[&[f64]], rows: Range<usize>, z: &mut Vec<f64>) {
        add_rows(z, columns, rows, |_, j, x| {
            if Some(j) == self.cons_pos {
                x
            } else {
                (x - self.means[j]) / self.scales[j]
            }
        });
    }

    /// The standardized rows, one after the other.
    fn standardized(&self, columns: &[&[f64]], n: usize) -> Vec<f64> {
        let k = self.scales.len();
        let mut z = Vec::with_capacity(n * k);
        for start in (0..n).step_by(rows_at_once(k)) {
            self.add_standardized(columns, start..n.min(start + rows_at_once(k)), &mut z);
        }
        z
    }

    /// Exact linear inverse map `T`: maps either standardized coefficients `b_z -> b_x`
    /// or standardized observation-level influence scores `score_z -> score_x`.
    fn unscale(&self, v_z: &[f64], out: &mut [f64]) {
        let mut cons_shift = 0.0;
        for j in 0..v_z.len() {
            if Some(j) == self.cons_pos {
                continue;
            }
            out[j] = v_z[j] / self.scales[j];
            cons_shift += out[j] * self.means[j];
        }
        if let Some(cp) = self.cons_pos {
            out[cp] = v_z[cp] - cons_shift;
        }
    }

    fn unscale_vec(&self, v_z: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v_z.len()];
        self.unscale(v_z, &mut out);
        out
    }
}

/// Appends `cell(i, j, columns[j][i])` for the `rows` `i`, one row after the other.
fn add_rows(
    out: &mut Vec<f64>,
    columns: &[&[f64]],
    rows: Range<usize>,
    cell: impl Fn(usize, usize, f64) -> f64,
) {
    let (k, start) = (columns.len(), out.len());
    out.resize(start + rows.len() * k, 0.0);
    for (j, column) in columns.iter().enumerate() {
        let cells = out[start + j..].iter_mut().step_by(k);
        for ((out, i), &x) in cells.zip(rows.clone()).zip(&column[rows.clone()]) {
            *out = cell(i, j, x);
        }
    }
}

/// The sums over the rows of `cell(j, weights[i], columns[j][i])`.
fn column_sums(
    columns: &[&[f64]],
    weights: &[f64],
    cell: impl Fn(usize, f64, f64) -> f64,
) -> Vec<f64> {
    let (k, at_once) = (columns.len(), rows_at_once(columns.len()));
    // `-0.0` is the sum of no terms.
    let mut sums = vec![-0.0; k];
    let ones = vec![1.0; at_once];
    let mut cells = Vec::new();
    for start in (0..weights.len()).step_by(at_once) {
        let rows = start..weights.len().min(start + at_once);
        cells.clear();
        add_rows(&mut cells, columns, rows.clone(), |i, j, x| {
            cell(j, weights[i], x)
        });
        add_products(&mut sums, &ones[..rows.len()], &cells, 1, k);
    }
    sums
}

/// Puts the rows of `z`, each times its weight, into `out`.
fn weigh_rows(z: &[f64], weights: &[f64], out: &mut Vec<f64>) {
    out.clear();
    for (z, w) in z.chunks(z.len() / weights.len()).zip(weights) {
        out.extend(z.iter().map(|z| w * z));
    }
}

/// Adds the sum of `weight * z * z'` over the rows of `z` to `sums`.
fn add_weighted_squares(sums: &mut [f64], weights: &[f64], z: &[f64], k: usize) {
    let mut weighted = Vec::new();
    let rows = rows_at_once(k);
    for (weights, z) in weights.chunks(rows).zip(z.chunks(rows * k)) {
        weigh_rows(z, weights, &mut weighted);
        add_products(sums, &weighted, z, k, k);
    }
}

/// Screen collinearity for `svy: regress`: when factor-variable terms (`ibn.g`, `i.g`, `#`)
/// are present, Stata runs sequential left-to-right `_rmcoll` screening (`3o.g` omitted
/// regardless of cell counts); for plain numeric varlists, Stata uses pivoted Gram screening.
fn screen_svy_regress_collinear(
    expanded: &mut ExpandedDesignMatrix,
    sub_w: &[f64],
    noconstant: bool,
) -> Result<Vec<usize>, SessionError> {
    let has_fv = expanded
        .spec
        .columns
        .iter()
        .any(|c| !c.is_omitted && (c.stripe.1.contains('.') || c.stripe.1.contains('#')));
    if has_fv {
        let rows: Vec<usize> = (0..expanded.n_rows).collect();
        return Ok(crate::estimation::ml_common::screen_collinear(
            expanded,
            &rows,
            sub_w,
            !noconstant,
        ));
    }
    let cons_idx = (!noconstant)
        .then(|| expanded.spec.n_cols().checked_sub(1))
        .flatten()
        .filter(|&c| expanded.spec.columns[c].stripe.1 == "_cons");
    let candidates: Vec<usize> = expanded
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|&c| Some(c) != cons_idx)
        .collect();
    let cand_slices: Vec<&[f64]> = candidates
        .iter()
        .map(|&c| expanded.full_columns[c].as_slice())
        .collect();
    let cancel = crate::session::CancelToken::new();
    let (mut kept, dropped) =
        crate::estimation::ols_direct::pivoted_collinearity_sweep_with_threads(
            &candidates,
            &cand_slices,
            Some(sub_w),
            !noconstant,
            1,
            &cancel,
        )?;
    for c in dropped {
        expanded.spec.mark_collinear_omitted(c);
    }
    if let Some(c) = cons_idx {
        kept.push(c);
    }
    kept.sort_unstable();
    Ok(kept)
}

fn exec_svy_regress(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut noconstant = false;
    let mut level = prefix.level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    let mut display = DisplayOptions {
        noheader: prefix.noheader,
        notable: prefix.notable,
        eform: prefix.eform,
    };
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if let Some(d) = abbreviated_display_option(&lower)
            && opt.arg.is_none()
        {
            display.set(d);
            continue;
        }
        if opt_is(&lower, "noconstant", 3) && opt.arg.is_none() {
            noconstant = true;
        } else if opt_is(&lower, "level", 1) {
            level = parse_level_option(opt.arg.as_deref())?;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let (depvar, rhs_terms) = split_svy_depvar_rhs(session, &varlist_raw)?;
    let mut req = vec![depvar.clone()];
    req.extend(rhs_terms.referenced_variables());

    let svy = build_svy_sample(
        session,
        design,
        prefix,
        if_expr.as_deref(),
        in_range.as_ref(),
        &req,
        &[],
    )?;
    let sub_rows: Vec<usize> = svy
        .rows
        .iter()
        .zip(&svy.in_subpop)
        .filter(|(_, b)| **b)
        .map(|(r, _)| *r)
        .collect();
    let sub_w_screen: Vec<f64> = svy
        .weights
        .iter()
        .zip(&svy.in_subpop)
        .filter(|(_, b)| **b)
        .map(|(w, _)| *w)
        .collect();
    let own_rows = SampleIndexMap::from_kept_rows(session.dataset().n_obs(), sub_rows.clone());
    let mut expanded =
        expand_design_matrix_of_regress(session.dataset(), &own_rows, &rhs_terms, !noconstant)?
            .into_owned();
    let active = screen_svy_regress_collinear(&mut expanded, &sub_w_screen, noconstant)?;
    let stripes = expanded.spec.stripes();
    let p_full = expanded.spec.columns.len();
    let k = active.len();
    if k == 0 {
        return Err(SessionError::runtime(2000, "no estimable parameters"));
    }

    // Gather subpopulation y, w, X, then solve in centered/scaled coordinates `z` for exact
    // invariance to large regressor shifts (`x + 1e8`) and rescalings.
    let y_column = session.dataset().variable(&depvar);
    let mut sub_at = Vec::with_capacity(sub_rows.len());
    let mut sub_y = Vec::with_capacity(sub_rows.len());
    for (i, (&r, &sub)) in svy.rows.iter().zip(&svy.in_subpop).enumerate() {
        if sub && let Some(StataNum::Finite(y)) = y_column.and_then(|v| v.data().get_num(r)) {
            sub_at.push(i);
            sub_y.push(y);
        }
    }
    let sub_w = sub_w_screen;
    let columns: Vec<&[f64]> = active
        .iter()
        .map(|&col| expanded.full_columns[col].as_slice())
        .collect();

    let scaling = SvyColScaling::fit(&columns, &sub_w, &active, &stripes);
    let mut ztwz = vec![0.0; k * k];
    let mut ztwy = vec![0.0; k];
    let (mut z, mut weighted) = (Vec::new(), Vec::new());
    for start in (0..sub_y.len()).step_by(rows_at_once(k)) {
        let rows = start..sub_y.len().min(start + rows_at_once(k));
        z.clear();
        scaling.add_standardized(&columns, rows.clone(), &mut z);
        weigh_rows(&z, &sub_w[rows.clone()], &mut weighted);
        add_products(&mut ztwz, &weighted, &z, k, k);
        add_products(&mut ztwy, &sub_y[rows], &weighted, 1, k);
    }

    let bread_z = invert_symmetric(&ztwz, k)
        .ok_or_else(|| SessionError::runtime(498, "singular weighted design matrix"))?;
    let mut b_z = vec![0.0; k];
    for a in 0..k {
        for c in 0..k {
            b_z[a] += bread_z[a * k + c] * ztwy[c];
        }
    }
    let b_act = scaling.unscale_vec(&b_z);

    // Observation-level influence scores (computed in standardized coordinates and mapped back
    // linearly via `T` so both point estimates and SEs are shift/scale invariant).
    let mut ss_res = 0.0;
    let mut y_wsum = 0.0;
    let mut w_tot = 0.0;
    let add_scores = |rows: Range<usize>, u: &mut Vec<f64>| {
        z.clear();
        scaling.add_standardized(&columns, rows.clone(), &mut z);
        let yhat = row_products(&z, &b_z, &vec![0.0; rows.len()]);
        for ((i, z), yhat) in rows.zip(z.chunks(k)).zip(yhat) {
            let (y, w) = (sub_y[i], sub_w[i]);
            let e = y - yhat;
            ss_res += w * e * e;
            y_wsum += w * y;
            w_tot += w;
            u.extend(z.iter().map(|z| w * e * z));
        }
    };
    let unscale = |z: &[f64], out: &mut [f64]| scaling.unscale(z, out);
    let totals = influence_totals(&svy, &sub_at, &bread_z, k, add_scores, unscale);
    let ybar = y_wsum / w_tot;
    let ss_tot: f64 = sub_y
        .iter()
        .zip(&sub_w)
        .map(|(&y, &w)| w * (y - ybar).powi(2))
        .sum();
    let r2 = if !noconstant && ss_tot > 0.0 {
        1.0 - ss_res / ss_tot
    } else {
        f64::NAN
    };

    let v_act = taylor_linearized_vce(&svy, &totals, k, true);
    let mut b_full = vec![0.0; p_full];
    let mut v_full = vec![0.0; p_full * p_full];
    for (ai, &fc) in active.iter().enumerate() {
        b_full[fc] = b_act[ai];
        for (aj, &fc2) in active.iter().enumerate() {
            v_full[fc * p_full + fc2] = v_act[ai * k + aj];
        }
    }

    let df_r = effective_df_r(design, prefix, &svy);
    let non_cons_act: Vec<usize> = active
        .iter()
        .enumerate()
        .filter(|(_, fc)| stripes[**fc].1 != "_cons")
        .map(|(ai, _)| ai)
        .collect();
    let mut scalars = BTreeMap::new();
    let mut macros = BTreeMap::new();
    populate_common_svy_meta(&mut scalars, &mut macros, design, prefix, &svy, "regress");
    if r2.is_finite() {
        scalars.insert("r2".to_string(), StataScalar::Float(r2));
    }
    scalars.insert("rank".to_string(), StataScalar::Float(k as f64));
    if let Some((df_m, f_val, p_val)) = wald_f_stat(&b_act, &v_act, &non_cons_act, df_r) {
        scalars.insert("df_m".to_string(), StataScalar::Float(df_m));
        scalars.insert("F".to_string(), StataScalar::from_f64(f_val));
        scalars.insert("p".to_string(), StataScalar::from_f64(p_val));
    } else if !non_cons_act.is_empty() {
        scalars.insert(
            "F".to_string(),
            StataScalar::Missing(crate::session::StataMissing::Dot),
        );
        scalars.insert(
            "p".to_string(),
            StataScalar::Missing(crate::session::StataMissing::Dot),
        );
    }
    macros.insert("depvar".to_string(), depvar.clone());
    macros.insert("title".to_string(), "Survey: Linear regression".to_string());
    macros.insert("predict".to_string(), "regres_p".to_string());

    let result = EstimationResult {
        cmd: "regress".to_string(),
        depvar,
        title: "Survey: Linear regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: svy.esample,
        design: expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)
}

#[derive(Clone, Copy)]
enum SvyGlmKind {
    Logit,
    Logistic,
    Probit,
    Poisson,
    FracregLogit,
    FracregProbit,
}

fn std_norm_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn std_norm_cdf(z: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, Normal};
    Normal::new(0.0, 1.0).expect("valid normal").cdf(z)
}

fn inv_std_norm(p: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, Normal};
    Normal::new(0.0, 1.0)
        .expect("valid normal")
        .inverse_cdf(p.clamp(1e-15, 1.0 - 1e-15))
}

#[allow(clippy::too_many_lines)]
fn exec_svy_glm_like(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
    kind: SvyGlmKind,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut noconstant = false;
    let mut offset_var: Option<(String, bool)> = None;
    let mut level = prefix.level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    let mut display = DisplayOptions {
        noheader: prefix.noheader,
        notable: prefix.notable,
        eform: matches!(kind, SvyGlmKind::Logistic) || prefix.or || prefix.eform,
    };
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if let Some(d) = abbreviated_display_option(&lower)
            && opt.arg.is_none()
        {
            display.set(d);
            continue;
        }
        if opt_is(&lower, "noconstant", 5) && opt.arg.is_none() {
            noconstant = true;
        } else if opt_is(&lower, "level", 1) {
            level = parse_level_option(opt.arg.as_deref())?;
        } else if opt_is(&lower, "offset", 3) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let v = resolve_varlist(session.dataset(), arg, false)?;
            if v.len() != 1 {
                return Err(SessionError::syntax("offset() requires one variable"));
            }
            offset_var = Some((v[0].clone(), false));
        } else if opt_is(&lower, "exposure", 3) && matches!(kind, SvyGlmKind::Poisson) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let v = resolve_varlist(session.dataset(), arg, false)?;
            if v.len() != 1 {
                return Err(SessionError::syntax("exposure() requires one variable"));
            }
            offset_var = Some((v[0].clone(), true));
        } else if lower == "het"
            && matches!(kind, SvyGlmKind::FracregLogit | SvyGlmKind::FracregProbit)
        {
            if matches!(kind, SvyGlmKind::FracregLogit) {
                return Err(SessionError::runtime(
                    198,
                    "option het() only valid with probit",
                ));
            }
            return Err(SessionError::not_implemented(
                "svy: fracreg probit with het()",
            ));
        } else if lower == "or" || lower == "irr" || lower == "eform" {
            if matches!(kind, SvyGlmKind::FracregLogit | SvyGlmKind::FracregProbit)
                && lower == "irr"
            {
                return Err(SessionError::runtime(198, "option irr not allowed"));
            }
            if matches!(kind, SvyGlmKind::FracregProbit) && lower == "or" {
                return Err(SessionError::runtime(198, "option or not allowed"));
            }
            display.eform = true;
        } else if lower == "coef" {
            display.eform = false;
        } else if lower == "nolog" {
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let (depvar, rhs_terms) = split_svy_depvar_rhs(session, &varlist_raw)?;
    let mut req = vec![depvar.clone()];
    req.extend(rhs_terms.referenced_variables());
    if let Some((ov, _)) = &offset_var {
        req.push(ov.clone());
    }
    if req.iter().any(|v| v.contains('.')) {
        return Err(SessionError::not_implemented(
            "svy: estimation with time-series operators",
        ));
    }

    let svy = build_svy_sample(
        session,
        design,
        prefix,
        if_expr.as_deref(),
        in_range.as_ref(),
        &req,
        &[],
    )?;
    let sub_rows: Vec<usize> = svy
        .rows
        .iter()
        .zip(&svy.in_subpop)
        .filter(|(_, b)| **b)
        .map(|(r, _)| *r)
        .collect();
    let sub_w_screen: Vec<f64> = svy
        .weights
        .iter()
        .zip(&svy.in_subpop)
        .filter(|(_, b)| **b)
        .map(|(w, _)| *w)
        .collect();
    let mut expanded = expand_svy_design(session, &rhs_terms, &sub_rows, &depvar, !noconstant)?;
    let idx_rows: Vec<usize> = (0..sub_rows.len()).collect();
    let active = crate::estimation::ml_common::screen_collinear(
        &mut expanded,
        &idx_rows,
        &sub_w_screen,
        false,
    );
    let stripes = expanded.spec.stripes();
    let p_full = expanded.spec.columns.len();
    let k = active.len();
    if k == 0 {
        return Err(SessionError::runtime(2000, "no estimable parameters"));
    }

    let y_column = session.dataset().variable(&depvar);
    let offset_column = offset_var
        .as_ref()
        .and_then(|(name, _)| session.dataset().variable(name));
    let mut sub_at = Vec::with_capacity(sub_rows.len());
    let mut sub_y = Vec::with_capacity(sub_rows.len());
    let mut sub_off = Vec::with_capacity(sub_rows.len());
    let mut any_zero = false;
    let mut any_pos = false;
    let mut frac_min = f64::INFINITY;
    let mut frac_max = f64::NEG_INFINITY;
    for (i, (&r, &sub)) in svy.rows.iter().zip(&svy.in_subpop).enumerate() {
        if !sub {
            continue;
        }
        let y_raw = match y_column.and_then(|v| v.data().get_num(r)) {
            Some(StataNum::Finite(v)) => v,
            _ => continue,
        };
        let y = match kind {
            SvyGlmKind::Logit | SvyGlmKind::Logistic | SvyGlmKind::Probit => {
                if y_raw != 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            SvyGlmKind::Poisson => {
                if y_raw < 0.0 {
                    return Err(SessionError::runtime(
                        459,
                        "dependent variable must be nonnegative",
                    ));
                }
                y_raw
            }
            SvyGlmKind::FracregLogit | SvyGlmKind::FracregProbit => {
                if !(0.0..=1.0).contains(&y_raw) {
                    return Err(SessionError::runtime(
                        2000,
                        "invalid outcome variable; values must lie in [0, 1]",
                    ));
                }
                if svy.weights[i] > 0.0 {
                    frac_min = frac_min.min(y_raw);
                    frac_max = frac_max.max(y_raw);
                }
                y_raw
            }
        };
        if svy.weights[i] > 0.0 {
            if y == 0.0 {
                any_zero = true;
            } else {
                any_pos = true;
            }
        }
        let off = match &offset_var {
            Some((_, is_exp)) => {
                let v = match offset_column.and_then(|var| var.data().get_num(r)) {
                    Some(StataNum::Finite(v)) => v,
                    _ => 0.0,
                };
                if *is_exp {
                    if v <= 0.0 {
                        return Err(SessionError::runtime(
                            459,
                            "exposure variable must be strictly positive",
                        ));
                    }
                    v.ln()
                } else {
                    v
                }
            }
            None => 0.0,
        };
        sub_at.push(i);
        sub_y.push(y);
        sub_off.push(off);
    }
    let sub_w = sub_w_screen;
    let columns: Vec<&[f64]> = active
        .iter()
        .map(|&col| expanded.full_columns[col].as_slice())
        .collect();

    if matches!(
        kind,
        SvyGlmKind::Logit | SvyGlmKind::Logistic | SvyGlmKind::Probit
    ) && !(any_zero && any_pos)
    {
        return Err(SessionError::runtime(
            2000,
            "outcome does not vary; remember: 0 = negative outcome, all other nonmissing values = positive outcome",
        ));
    }
    if matches!(kind, SvyGlmKind::FracregLogit | SvyGlmKind::FracregProbit)
        && frac_max.partial_cmp(&frac_min) != Some(std::cmp::Ordering::Greater)
    {
        return Err(SessionError::runtime(
            2000,
            format!("outcome variable {depvar} does not vary"),
        ));
    }

    // Standardize predictors before weighted Newton-Raphson / IRLS so rescaled (`x / 1e4`)
    // and shifted (`x + 1e8`) covariates converge uniformly in a handful of iterations.
    let scaling = SvyColScaling::fit(&columns, &sub_w, &active, &stripes);
    let sub_z = scaling.standardized(&columns, sub_y.len());
    let mut b_z = vec![0.0; k];
    let wsum: f64 = sub_w.iter().sum();
    if !noconstant && let Some(c_pos) = scaling.cons_pos {
        let ybar: f64 = sub_y.iter().zip(&sub_w).map(|(y, w)| y * w).sum::<f64>() / wsum;
        b_z[c_pos] = match kind {
            SvyGlmKind::Logit | SvyGlmKind::Logistic | SvyGlmKind::FracregLogit => {
                let p = ybar.clamp(1e-4, 1.0 - 1e-4);
                (p / (1.0 - p)).ln()
            }
            SvyGlmKind::Probit | SvyGlmKind::FracregProbit => {
                let p = ybar.clamp(1e-4, 1.0 - 1e-4);
                inv_std_norm(p)
            }
            SvyGlmKind::Poisson => ybar.max(1e-4).ln(),
        };
    }

    let is_fracreg = matches!(kind, SvyGlmKind::FracregLogit | SvyGlmKind::FracregProbit);
    // For `svy: fracreg`, normalize optimization weights to mean 1 so tiny weights (~1e-9)
    // do not trip Newton-Raphson stopping tolerances prematurely (MLE is strictly invariant to
    // positive constant weight scaling; original `sub_w` is kept for Taylor VCE and `N_pop`).
    let w_opt: Vec<f64> = if is_fracreg && wsum > 0.0 && !sub_w.is_empty() {
        let inv_wmean = sub_w.len() as f64 / wsum;
        sub_w.iter().map(|&w| w * inv_wmean).collect()
    } else {
        sub_w.clone()
    };
    let wsum_opt: f64 = w_opt.iter().sum();

    let eval_ll = |b: &[f64]| -> f64 {
        let mut ll = 0.0;
        for (i, eta) in row_products(&sub_z, b, &sub_off).into_iter().enumerate() {
            let w = w_opt[i];
            if w <= 0.0 {
                continue;
            }
            if !eta.is_finite() {
                return f64::NEG_INFINITY;
            }
            let contrib = match kind {
                SvyGlmKind::Logit | SvyGlmKind::Logistic => {
                    // y * eta - log(1 + exp(eta)) computed stably.
                    let log1p_exp = if eta > 0.0 {
                        eta + (-eta).exp().ln_1p()
                    } else {
                        eta.exp().ln_1p()
                    };
                    sub_y[i] * eta - log1p_exp
                }
                SvyGlmKind::Probit => {
                    let p = if sub_y[i] > 0.5 {
                        std_norm_cdf(eta)
                    } else {
                        std_norm_cdf(-eta)
                    };
                    if p <= 0.0 {
                        -0.5 * eta * eta
                            - 0.5 * (2.0 * std::f64::consts::PI).ln()
                            - eta.abs().max(1.0).ln()
                    } else {
                        p.ln()
                    }
                }
                SvyGlmKind::Poisson => {
                    if eta > 500.0 {
                        return f64::NEG_INFINITY;
                    }
                    sub_y[i] * eta - eta.exp()
                }
                SvyGlmKind::FracregLogit => {
                    crate::estimation::fracreg::frac_logit_obs(sub_y[i], eta).0
                }
                SvyGlmKind::FracregProbit => {
                    crate::estimation::fracreg::frac_probit_obs(sub_y[i], eta).0
                }
            };
            ll += w * contrib;
        }
        ll
    };

    let mut hess = vec![0.0; k * k];
    let mut converged = false;
    let is_binary = matches!(
        kind,
        SvyGlmKind::Logit | SvyGlmKind::Logistic | SvyGlmKind::Probit
    );
    let mut cur_ll = eval_ll(&b_z);
    let mut prev_ll = f64::NEG_INFINITY;
    let mut prev_b_z = b_z.clone();
    let mut flat_ll_iters = 0usize;
    // The coefficient of a level without any count has no end: its steps keep their length but soon
    // gain less than any row could. More of them only delay the refusal. (`logit` and `probit` are
    // left alone: their return code depends on where the steps stop.)
    let mut endless_steps = 0usize;
    let gains = sub_w.iter().zip(&sub_y).filter(|(w, _)| **w > 0.0);
    let least_gain = gains
        .map(|(w, &y)| if y > 0.0 { w * y.min(1.0) } else { *w })
        .fold(f64::INFINITY, f64::min)
        * 1e-6;
    // The factors of the regressors in the gradient and in the Hessian, by row.
    let mut score_w = vec![0.0; sub_y.len()];
    let mut hess_w = vec![0.0; sub_y.len()];
    for iter in 0..100 {
        hess.fill(0.0);
        let mut grad = vec![0.0; k];
        let mut all_separated = is_binary;
        let mut max_abs_eta = 0.0_f64;
        for (i, eta) in row_products(&sub_z, &b_z, &sub_off).into_iter().enumerate() {
            let w = w_opt[i];
            if w <= 0.0 {
                continue;
            }
            max_abs_eta = max_abs_eta.max(eta.abs());
            if is_binary && ((sub_y[i] > 0.5 && eta <= 0.0) || (sub_y[i] <= 0.5 && eta >= 0.0)) {
                all_separated = false;
            }
            let (s_i, h_i) = match kind {
                SvyGlmKind::Logit | SvyGlmKind::Logistic => {
                    let p: f64 = (1.0_f64 / (1.0 + (-eta.clamp(-40.0, 40.0)).exp()))
                        .clamp(1e-15, 1.0 - 1e-15);
                    (sub_y[i] - p, p * (1.0 - p))
                }
                SvyGlmKind::Probit => {
                    // Observed negative Hessian `-d^2 ell / d eta^2` (matches Stata `svy: probit`
                    // Taylor-linearized sandwich bread `H_obs^{-1}`).
                    let z = eta.clamp(-30.0, 30.0);
                    let phi = std_norm_pdf(z);
                    let cap = std_norm_cdf(z).clamp(1e-15, 1.0 - 1e-15);
                    if sub_y[i] > 0.5 {
                        let lam = phi / cap;
                        (lam, lam * (lam + z))
                    } else {
                        let lam = phi / (1.0 - cap);
                        (-lam, lam * (lam - z))
                    }
                }
                SvyGlmKind::Poisson => {
                    let mu = eta.clamp(-40.0, 40.0).exp();
                    (sub_y[i] - mu, mu)
                }
                SvyGlmKind::FracregLogit => {
                    let (_, s, h) = crate::estimation::fracreg::frac_logit_obs(sub_y[i], eta);
                    (s, h)
                }
                SvyGlmKind::FracregProbit => {
                    let (_, s, h) = crate::estimation::fracreg::frac_probit_obs(sub_y[i], eta);
                    (s, h)
                }
            };
            score_w[i] = w * s_i;
            hess_w[i] = w * h_i;
        }
        add_products(&mut grad, &score_w, &sub_z, 1, k);
        add_weighted_squares(&mut hess, &hess_w, &sub_z, k);
        if all_separated && max_abs_eta > 18.0 {
            return Err(SessionError::runtime(
                2000,
                "complete separation detected; outcome predicted perfectly",
            ));
        }
        let grad_inf = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        let Some(delta) = solve_linear(&hess, &grad, k) else {
            if all_separated {
                return Err(SessionError::runtime(
                    2000,
                    "complete separation detected; outcome predicted perfectly",
                ));
            }
            if is_fracreg && grad_inf < 1e-4 * (1.0 + wsum_opt) {
                converged = true;
                break;
            }
            return Err(SessionError::runtime(430, "convergence not achieved"));
        };
        // Stata `moptimize` convergence check evaluated at the current iterate BEFORE taking
        // another Newton step (prevents separated fractional probit/logit parameters from
        // marching past the tolerance plateau into Hessian underflow).
        if is_fracreg && iter > 0 {
            let nr_stat: f64 = grad
                .iter()
                .zip(&delta)
                .map(|(g, d)| g * d)
                .sum::<f64>()
                .abs();
            let rel_ll = (cur_ll - prev_ll).abs() / (prev_ll.abs() + 1e-6);
            let rel_b = b_z
                .iter()
                .zip(&prev_b_z)
                .map(|(n, o)| (n - o).abs() / (o.abs() + 1e-3))
                .fold(0.0_f64, f64::max);
            if ((rel_ll < 1e-7 || rel_b < 1e-6) && nr_stat < 1e-5)
                || (flat_ll_iters >= 3 && grad_inf < 1e-4 * (1.0 + wsum_opt))
            {
                converged = true;
                break;
            }
        }
        let max_step = delta.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
        if max_step < 1e-10 && grad_inf < 1e-6 * (1.0 + wsum_opt) {
            for a in 0..k {
                b_z[a] += delta[a];
            }
            converged = true;
            break;
        }
        // Backtracking line search to guarantee monotone weighted log-likelihood ascent.
        let mut step_scale = if max_step > 5.0 { 5.0 / max_step } else { 1.0 };
        let mut accepted = false;
        let mut cand = vec![0.0; k];
        prev_ll = cur_ll;
        prev_b_z.clone_from(&b_z);
        for _ in 0..25 {
            for a in 0..k {
                cand[a] = b_z[a] + step_scale * delta[a];
            }
            let cand_ll = eval_ll(&cand);
            if cand_ll.is_finite() && cand_ll >= cur_ll - 1e-12 * cur_ll.abs().max(1.0) {
                b_z = cand;
                cur_ll = cand_ll;
                accepted = true;
                break;
            }
            step_scale *= 0.5;
        }
        if is_fracreg && accepted {
            if cur_ll <= prev_ll + 1e-11 * prev_ll.abs().max(1.0) {
                flat_ll_iters += 1;
            } else {
                flat_ll_iters = 0;
            }
        }
        if !accepted {
            if is_binary && all_separated {
                return Err(SessionError::runtime(
                    2000,
                    "complete separation detected; outcome predicted perfectly",
                ));
            }
            if is_fracreg && grad_inf < 1e-4 * (1.0 + wsum_opt) {
                converged = true;
                break;
            }
            return Err(SessionError::runtime(430, "convergence not achieved"));
        }
        if step_scale * max_step < 1e-11 && grad_inf < 1e-6 * (1.0 + wsum_opt) {
            converged = true;
            break;
        }
        let is_endless = matches!(kind, SvyGlmKind::Poisson)
            && step_scale * max_step > 1e-3
            && cur_ll - prev_ll <= least_gain;
        endless_steps = if is_endless { endless_steps + 1 } else { 0 };
        if endless_steps == 5 {
            break;
        }
    }
    if !converged {
        if is_binary {
            let max_eta = row_products(&sub_z, &b_z, &sub_off)
                .into_iter()
                .map(f64::abs)
                .fold(0.0_f64, f64::max);
            if max_eta > 15.0 {
                return Err(SessionError::runtime(
                    2000,
                    "complete or quasi-complete separation detected",
                ));
            }
        }
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }

    let b_act = scaling.unscale_vec(&b_z);

    // Recompute final Hessian and observation-level influence scores, then map scores back linearly
    // via `T`. For `svy: fracreg`, keep zero-preserving scaling (no mean-centering unless a column
    // is genuinely shifted `|mean| > 10 * sd`) so separated indicator groups (`y == 0` / `y == 1`)
    // suffer zero catastrophic cancellation in the Hessian diagonal.
    let vce_scaling = if is_fracreg {
        let mut means = scaling.means.clone();
        for (j, m) in means.iter_mut().enumerate().take(k) {
            if Some(j) != scaling.cons_pos && m.abs() <= 10.0 * scaling.scales[j] {
                *m = 0.0;
            }
        }
        SvyColScaling {
            means,
            scales: scaling.scales.clone(),
            cons_pos: scaling.cons_pos,
        }
    } else {
        SvyColScaling {
            means: scaling.means.clone(),
            scales: scaling.scales.clone(),
            cons_pos: scaling.cons_pos,
        }
    };
    let sub_z_vce = if is_fracreg {
        vce_scaling.standardized(&columns, sub_y.len())
    } else {
        sub_z
    };
    hess.fill(0.0);
    for (i, eta) in column_products(&columns, &b_act, &sub_off)
        .into_iter()
        .enumerate()
    {
        let (s_i, h_i) = match kind {
            SvyGlmKind::Logit | SvyGlmKind::Logistic => {
                let p: f64 =
                    (1.0_f64 / (1.0 + (-eta.clamp(-40.0, 40.0)).exp())).clamp(1e-15, 1.0 - 1e-15);
                (sub_y[i] - p, p * (1.0 - p))
            }
            SvyGlmKind::Probit => {
                // Observed negative Hessian `-d^2 ell / d eta^2` (matches Stata `svy: probit`
                // Taylor-linearized sandwich bread `H_obs^{-1}`).
                let z = eta.clamp(-30.0, 30.0);
                let phi = std_norm_pdf(z);
                let cap = std_norm_cdf(z).clamp(1e-15, 1.0 - 1e-15);
                if sub_y[i] > 0.5 {
                    let lam = phi / cap;
                    (lam, lam * (lam + z))
                } else {
                    let lam = phi / (1.0 - cap);
                    (-lam, lam * (lam - z))
                }
            }
            SvyGlmKind::Poisson => {
                let mu = eta.clamp(-40.0, 40.0).exp();
                (sub_y[i] - mu, mu)
            }
            SvyGlmKind::FracregLogit => {
                let (_, s, h) = crate::estimation::fracreg::frac_logit_obs(sub_y[i], eta);
                (s, h)
            }
            SvyGlmKind::FracregProbit => {
                let (_, s, h) = crate::estimation::fracreg::frac_probit_obs(sub_y[i], eta);
                (s, h)
            }
        };
        score_w[i] = w_opt[i] * s_i;
        hess_w[i] = w_opt[i] * h_i;
    }
    add_weighted_squares(&mut hess, &hess_w, &sub_z_vce, k);
    let h_inv = if is_fracreg {
        crate::estimation::ml_common::sym_invsym_pivoted(&hess, k).0
    } else {
        invert_symmetric(&hess, k).ok_or_else(|| SessionError::runtime(430, "singular Hessian"))?
    };

    let add_scores = |rows: Range<usize>, u: &mut Vec<f64>| {
        weigh_rows(&sub_z_vce[rows.start * k..rows.end * k], &score_w[rows], u);
    };
    let unscale = |z: &[f64], out: &mut [f64]| vce_scaling.unscale(z, out);
    let totals = influence_totals(&svy, &sub_at, &h_inv, k, add_scores, unscale);

    let center = !is_fracreg || design.strata1.is_some();
    let v_act = taylor_linearized_vce(&svy, &totals, k, center);
    let mut b_full = vec![0.0; p_full];
    let mut v_full = vec![0.0; p_full * p_full];
    for (ai, &fc) in active.iter().enumerate() {
        b_full[fc] = b_act[ai];
        for (aj, &fc2) in active.iter().enumerate() {
            v_full[fc * p_full + fc2] = v_act[ai * k + aj];
        }
    }

    let (cmd_name, title, pred_link) = match kind {
        SvyGlmKind::Logit => (
            "logit",
            "Survey: Logistic regression",
            PredictionLink::Logistic,
        ),
        SvyGlmKind::Logistic => (
            "logistic",
            "Survey: Logistic regression",
            PredictionLink::Logistic,
        ),
        SvyGlmKind::Probit => (
            "probit",
            "Survey: Probit regression",
            PredictionLink::Probit,
        ),
        SvyGlmKind::Poisson => (
            "poisson",
            "Survey: Poisson regression",
            PredictionLink::PoissonExp,
        ),
        SvyGlmKind::FracregLogit => (
            "fracreg",
            "Survey: Fractional logistic regression",
            PredictionLink::Logistic,
        ),
        SvyGlmKind::FracregProbit => (
            "fracreg",
            "Survey: Fractional probit regression",
            PredictionLink::Probit,
        ),
    };
    let df_r = effective_df_r(design, prefix, &svy);
    let non_cons_act: Vec<usize> = active
        .iter()
        .enumerate()
        .filter(|(_, fc)| stripes[**fc].1 != "_cons")
        .map(|(ai, _)| ai)
        .collect();
    let mut scalars = BTreeMap::new();
    let mut macros = BTreeMap::new();
    populate_common_svy_meta(&mut scalars, &mut macros, design, prefix, &svy, cmd_name);
    scalars.insert("rank".to_string(), StataScalar::Float(k as f64));
    scalars.insert("converged".to_string(), StataScalar::Float(1.0));
    if let Some((df_m, f_val, p_val)) = wald_f_stat(&b_act, &v_act, &non_cons_act, df_r) {
        scalars.insert("df_m".to_string(), StataScalar::Float(df_m));
        scalars.insert("F".to_string(), StataScalar::from_f64(f_val));
        scalars.insert("p".to_string(), StataScalar::from_f64(p_val));
    } else if !non_cons_act.is_empty() {
        scalars.insert(
            "F".to_string(),
            StataScalar::Missing(crate::session::StataMissing::Dot),
        );
        scalars.insert(
            "p".to_string(),
            StataScalar::Missing(crate::session::StataMissing::Dot),
        );
    }
    macros.insert("depvar".to_string(), depvar.clone());
    macros.insert("title".to_string(), title.to_string());
    match kind {
        SvyGlmKind::FracregLogit => {
            macros.insert("estimator".to_string(), "logit".to_string());
            macros.insert("predict".to_string(), "fracreg_p".to_string());
            macros.insert("marginsnotok".to_string(), "stdp scores".to_string());
        }
        SvyGlmKind::FracregProbit => {
            macros.insert("estimator".to_string(), "probit".to_string());
            macros.insert("predict".to_string(), "fracreg_p".to_string());
            macros.insert("marginsnotok".to_string(), "stdp scores".to_string());
        }
        _ => {}
    }
    if let Some((ov, is_exp)) = &offset_var {
        macros.insert(
            "offset".to_string(),
            if *is_exp {
                format!("ln({ov})")
            } else {
                ov.clone()
            },
        );
    }

    let result = EstimationResult {
        cmd: cmd_name.to_string(),
        depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: svy.esample,
        design: expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: pred_link,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)
}

/// Give proportions, or percentages with a `scale` of 100, the limits of `svy: tabulate, ci`: they
/// are symmetric on the logit scale, and equal to the estimate where that has no error.
fn set_logit_limits(table: &mut StataMatrix, scale: f64) {
    let k = table.cols;
    let number = |table: &StataMatrix, at: usize| match table.values[at] {
        MatrixCell::Finite(x) => x,
        MatrixCell::Missing(_) => f64::NAN,
    };
    for j in 0..k {
        let [p, se, crit] = [0, 1, 7].map(|row| number(table, row * k + j));
        let p = p / scale;
        for (row, sign) in [(4, 1.0), (5, -1.0)] {
            // Black-box Stata 19.5: a limit whose odds against it overflow is missing.
            let against = (1.0 - p) / p * (sign * crit * se / scale / (p * (1.0 - p))).exp();
            let limit = if se == 0.0 { p } else { 1.0 / (1.0 + against) };
            table.values[row * k + j] = match limit * scale {
                limit if se == 0.0 || against.is_finite() => MatrixCell::Finite(limit),
                _ => MatrixCell::Missing(crate::session::StataMissing::Dot),
            };
        }
    }
}

/// What a cell of `svy: tabulate` shows.
#[derive(Clone, Copy, PartialEq)]
enum TabItem {
    Cell,
    Count,
    Row,
    Column,
}

impl TabItem {
    fn name(self) -> &'static str {
        match self {
            Self::Cell => "cell",
            Self::Count => "count",
            Self::Row => "row",
            Self::Column => "column",
        }
    }
}

/// Execute `svy: tabulate var1 [var2] [if] [in] [, count cell row col se ci pearson lr wald ...]`.
///
/// Implements 1-way and 2-way survey tabulations with exact Taylor-linearized cell-proportion
/// covariances and Sribney (1998) / Rao-Scott (1984) second-order corrected Pearson F-test.
#[allow(clippy::too_many_lines)]
fn exec_svy_tabulate(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut level = prefix.level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    let mut subpop_var = prefix.subpop_var.clone();
    let mut subpop_if = prefix.subpop_if.clone();
    let mut include_missing = false;
    let mut tab_var: Option<String> = None;
    let mut items: Vec<TabItem> = Vec::new();
    let mut with_se = false;
    let mut percent = false;

    let is_width = |name: &str| {
        let widths = ["stubwidth", "cellwidth", "csepwidth"];
        widths.iter().any(|width| opt_is(name, width, 5))
    };
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let takes_argument = opt_is(&lower, "level", 1)
            || opt_is(&lower, "subpop", 3)
            || is_width(&lower)
            || matches!(lower.as_str(), "tab" | "format" | "f");
        if opt.arg.is_some() && !takes_argument {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
        if opt_is(&lower, "level", 1) {
            level = parse_level_option(opt.arg.as_deref())?;
        } else if opt_is(&lower, "cell", 3) {
            items.push(TabItem::Cell);
        } else if opt_is(&lower, "count", 3) {
            items.push(TabItem::Count);
        } else if lower == "row" {
            items.push(TabItem::Row);
        } else if opt_is(&lower, "column", 3) {
            items.push(TabItem::Column);
        } else if matches!(lower.as_str(), "se" | "ci" | "deff" | "deft" | "cv") {
            with_se = true;
        } else if opt_is(&lower, "percent", 3) {
            percent = true;
        } else if lower == "tab" {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let resolved = resolve_varlist(session.dataset(), raw, false)?;
            let [name] = resolved.as_slice() else {
                return Err(SessionError::runtime(103, "tab() requires one variable"));
            };
            let var = session.dataset().variable(name);
            if var.is_some_and(|v| !v.storage_type().is_numeric()) {
                return Err(SessionError::type_mismatch(format!(
                    "variable {name} must be numeric"
                )));
            }
            tab_var = Some(name.clone());
        } else if opt_is(&lower, "subpop", 3) {
            let raw = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("subpop() requires varname or if exp"))?;
            let (var_part, if_part, _) = extract_if_in(raw)?;
            if !var_part.trim().is_empty() {
                let resolved = resolve_varlist(session.dataset(), var_part.trim(), false)?;
                if resolved.len() != 1 {
                    return Err(SessionError::runtime(103, "too many variables in subpop()"));
                }
                subpop_var = Some(resolved[0].clone());
            }
            subpop_if = if_part;
        } else if lower == "missing" || lower == "miss" {
            include_missing = true;
        } else if matches!(lower.as_str(), "lr" | "wald" | "llwald") {
            return Err(SessionError::not_implemented(format!(
                "svy: tabulate, {lower}"
            )));
        } else if matches!(
            lower.as_str(),
            "obs"
                | "srssubpop"
                | "format"
                | "f"
                | "pearson"
                | "null"
                | "noadjust"
                | "nolabel"
                | "nomarginals"
                | "nototals"
                | "vertical"
        ) || is_width(&lower)
        {
            // Display / formatting options accepted cleanly.
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on svy: tabulate",
                opt.name
            )));
        }
    }

    let eff_prefix = SvyPrefixOpts {
        subpop_var,
        subpop_if,
        level: Some(level),
        dof: prefix.dof,
        or: false,
        rrr: false,
        eform: false,
        notable: prefix.notable,
        noheader: prefix.noheader,
    };
    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    if vars.is_empty() || vars.len() > 2 {
        return Err(SessionError::syntax(
            "svy: tabulate requires one or two variables",
        ));
    }
    if items
        .iter()
        .enumerate()
        .any(|(i, x)| items[..i].contains(x))
    {
        return Err(SessionError::syntax("option specified twice"));
    }
    if with_se && items.len() > 1 {
        return Err(SessionError::syntax(
            "only one of cell, count, row and column is allowed with se, ci, deff, deft or cv",
        ));
    }
    if items.is_empty() {
        items.push(TabItem::Cell);
    }
    let any_type_req: &[String] = if include_missing { &[] } else { &vars };
    let sample = |required: &[String]| {
        let names = [required, any_type_req];
        let (cmd_if, cmd_in) = (if_expr.as_deref(), in_range.as_ref());
        svy_sample(
            session,
            design,
            &eff_prefix,
            cmd_if,
            cmd_in,
            names,
            SvySampleOf::Table,
        )
    };
    let svy = sample(tab_var.as_slice())?;
    // `e(Obs)` and the categories come from all rows with a cell, whatever `subpop()` and `tab()`
    // say (black-box Stata 19.5).
    let mut counted_rows = match &tab_var {
        Some(_) => sample(&[])?.rows,
        None => svy.rows.clone(),
    };
    let columns: Vec<&StataVariable> = vars
        .iter()
        .filter_map(|name| session.dataset().variable(name))
        .collect();
    let key = |v: usize, r: usize| KeyVal::read_with_missing(columns[v], r, include_missing);
    counted_rows.retain(|&r| (0..vars.len()).all(|v| key(v, r).is_some()));
    // What each row adds to its cell: its weight, times the `tab()` variable if there is one.
    let mut amounts = svy.weights.clone();
    if let Some(col) = tab_var.as_ref().and_then(|v| session.dataset().variable(v)) {
        for (amount, &r) in amounts.iter_mut().zip(&svy.rows) {
            if let Some(StataNum::Finite(v)) = col.data().get_num(r) {
                *amount *= v;
            }
        }
    }

    // The categories of a variable, and that of each counted row.
    let categories = |v: usize| {
        let mut cats = KeyCodes::new();
        for key in counted_rows.iter().filter_map(|&r| key(v, r)) {
            cats.push(&key);
        }
        cats.finish()
    };

    let (row_cats, row_codes) = categories(0);
    let (col_cats, col_codes) = if vars.len() == 2 {
        categories(1)
    } else {
        (vec![KeyVal::from_f64(0.0)], vec![0; counted_rows.len()])
    };
    let n_r = row_cats.len();
    let n_c = col_cats.len();
    let k = n_r * n_c;
    if k == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if n_c == 1 && items.contains(&TabItem::Row) || n_r == 1 && items.contains(&TabItem::Column) {
        return Err(SessionError::syntax(
            "row needs two columns, and column needs two rows",
        ));
    }

    let mut cell_w = vec![0.0; k];
    let mut cell_obs = vec![0.0; k];
    let mut row_cell_idx: Vec<Option<usize>> = vec![None; svy.rows.len()];
    let mut cell_of: Vec<Option<usize>> = vec![None; session.dataset().n_obs()];
    for ((&r, row), col) in counted_rows.iter().zip(&row_codes).zip(&col_codes) {
        cell_of[r] = Some(row * n_c + col);
        cell_obs[row * n_c + col] += 1.0;
    }
    for (i, (&r, &sub)) in svy.rows.iter().zip(&svy.in_subpop).enumerate() {
        if sub && let Some(slot) = cell_of[r] {
            cell_w[slot] += amounts[i];
            row_cell_idx[i] = Some(slot);
        }
    }

    let w_tot: f64 = cell_w.iter().sum();
    let share = |w: f64, total: f64| if total == 0.0 { 0.0 } else { w / total };
    let p_vec: Vec<f64> = cell_w.iter().map(|&w| share(w, w_tot)).collect();

    let estimates = |item: TabItem| -> (Vec<f64>, Vec<f64>) {
        // Cells of one group have the same denominator.
        let group = |slot: usize| match item {
            TabItem::Row => slot / n_c,
            TabItem::Column => slot % n_c,
            TabItem::Cell | TabItem::Count => 0,
        };
        let in_group = |j: usize| (0..k).filter(move |&s| group(s) == group(j));
        let totals: Vec<f64> = (0..k)
            .map(|j| in_group(j).map(|s| cell_w[s]).sum())
            .collect();
        let b: Vec<f64> = match item {
            TabItem::Count => cell_w.clone(),
            _ => cell_w
                .iter()
                .zip(&totals)
                .map(|(&w, &t)| share(w, t))
                .collect(),
        };
        // The score of a row is `amount * (indicator - b) / total` in the cells of its group, or
        // `amount * indicator` for a count, and zero in all others.
        let center = |j: usize| if item == TabItem::Count { 0.0 } else { b[j] };
        let mut deviations: Vec<f64> = (0..k).map(|j| 0.0 - center(j)).collect();
        let (mut v, estimated) = linearized_vce(&svy, k, true, |unit, z| {
            for &i in svy.units.rows_of(unit) {
                let Some(slot) = row_cell_idx[i] else {
                    continue;
                };
                let total = match item {
                    TabItem::Count => 1.0,
                    _ => totals[slot],
                };
                if total == 0.0 {
                    continue;
                }
                let own = 1.0 - center(slot);
                if item == TabItem::Column {
                    for j in in_group(slot) {
                        let deviation = if j == slot { own } else { deviations[j] };
                        z[j] += amounts[i] * deviation / total;
                    }
                    continue;
                }
                let cells = match item {
                    TabItem::Row => slot / n_c * n_c..(slot / n_c + 1) * n_c,
                    _ => 0..k,
                };
                deviations[slot] = own;
                add_shares(&mut z[cells.clone()], amounts[i], &deviations[cells], total);
                deviations[slot] = 0.0 - center(slot);
            }
        });
        // A proportion of nothing has no variance, and no covariance with the other cells. A cell
        // without observations keeps 0 in its row and column (black-box Stata 19.5).
        let undefined = |j: usize| item != TabItem::Count && totals[j] == 0.0;
        let observed: Vec<usize> = (0..k).filter(|&j| estimated && cell_obs[j] > 0.0).collect();
        for &i in &observed {
            for &j in observed.iter().filter(|&&j| undefined(i) || undefined(j)) {
                v[i * k + j] = f64::NAN;
            }
        }
        (b, v)
    };
    let (cell_b, v_mat) = estimates(TabItem::Cell);

    let mut stripes = Vec::with_capacity(k);
    for ri in 0..n_r {
        for ci in 0..n_c {
            stripes.push((String::new(), format!("p{}{}", ri + 1, ci + 1)));
        }
    }
    let row_names: Vec<(String, String)> = (1..=n_r)
        .map(|i| (String::new(), format!("r{i}")))
        .collect();
    let col_names: Vec<(String, String)> = (1..=n_c)
        .map(|i| (String::new(), format!("c{i}")))
        .collect();
    let prop_mat = crate::session::StataMatrix::new(
        n_r,
        n_c,
        row_names.clone(),
        col_names.clone(),
        p_vec
            .iter()
            .map(|&x| crate::session::MatrixCell::Finite(x))
            .collect(),
    );
    let obs_mat = crate::session::StataMatrix::new(
        n_r,
        n_c,
        row_names,
        col_names,
        cell_obs
            .iter()
            .map(|&x| crate::session::MatrixCell::Finite(x))
            .collect(),
    );

    let mut scalars = BTreeMap::new();
    let mut macros = BTreeMap::new();
    populate_common_svy_meta(
        &mut scalars,
        &mut macros,
        design,
        &eff_prefix,
        &svy,
        "tabulate",
    );
    scalars.insert("r".to_string(), StataScalar::Float(n_r as f64));
    scalars.insert("c".to_string(), StataScalar::Float(n_c as f64));
    scalars.insert("total".to_string(), StataScalar::Float(w_tot));
    macros.insert("rowvar".to_string(), vars[0].clone());
    if vars.len() == 2 {
        macros.insert("colvar".to_string(), vars[1].clone());
    }
    macros.insert(
        "title".to_string(),
        if vars.len() == 2 {
            "Survey: Two-way tabulation".to_string()
        } else {
            "Survey: One-way tabulation".to_string()
        },
    );

    // For 2-way tables with R >= 2 and C >= 2, compute Sribney (1998) / Rao-Scott (1984)
    // second-order corrected Pearson F statistic (`e(F_Pear)`, `e(p_Pear)`, `e(df1_Pear)`, `e(df2_Pear)`).
    if n_r >= 2 && n_c >= 2 {
        let mut p_row = vec![0.0; n_r];
        let mut p_col = vec![0.0; n_c];
        for ri in 0..n_r {
            for ci in 0..n_c {
                let pv = p_vec[ri * n_c + ci];
                p_row[ri] += pv;
                p_col[ci] += pv;
            }
        }
        let n_eff = svy.rows.len() as f64;
        let mut x2 = 0.0;
        for ri in 0..n_r {
            for ci in 0..n_c {
                let p0 = p_row[ri] * p_col[ci];
                let pv = p_vec[ri * n_c + ci];
                if p0 > 0.0 {
                    x2 += n_eff * (pv - p0).powi(2) / p0;
                }
            }
        }
        if p_row.iter().chain(&p_col).any(|&p| p == 0.0) {
            // A category without weight leaves the statistic missing.
            for name in ["cun_Pear", "F_Pear", "p_Pear", "df1_Pear", "df2_Pear"] {
                scalars.insert(name.to_string(), StataScalar::from_f64(f64::NAN));
            }
        } else {
            let m = (n_r - 1) * (n_c - 1);
            // Build log-linear independence contrast matrix C (m x k):
            // C_{(ri, ci), (r', c')} = (delta_{ri,r'} - delta_{n_r-1,r'}) * (delta_{ci,c'} - delta_{n_c-1,c'}).
            let mut c_mat = vec![0.0; m * k];
            let mut row_m = 0usize;
            for ri in 0..(n_r - 1) {
                for ci in 0..(n_c - 1) {
                    c_mat[row_m * k + ri * n_c + ci] = 1.0;
                    c_mat[row_m * k + ri * n_c + (n_c - 1)] = -1.0;
                    c_mat[row_m * k + (n_r - 1) * n_c + ci] = -1.0;
                    c_mat[row_m * k + (n_r - 1) * n_c + (n_c - 1)] = 1.0;
                    row_m += 1;
                }
            }
            // C_Pinv (m x k) = C * diag(p)^+ (Moore-Penrose pseudoinverse handles empty cells `p_j == 0`
            // matching Stata's Sribney (1998) / Rao-Scott (1984) second-order Pearson F).
            let mut c_pinv = vec![0.0; m * k];
            for r in 0..m {
                for j in 0..k {
                    c_pinv[r * k + j] = if p_vec[j] > 0.0 {
                        c_mat[r * k + j] / p_vec[j]
                    } else {
                        0.0
                    };
                }
            }
            // B (m x m) = (1/N) * C * diag(1/p) * C'
            let c_pinv_t = transposed(&c_pinv, k);
            let mut b_srs = vec![0.0; m * m];
            add_products(&mut b_srs, &transposed(&c_mat, k), &c_pinv_t, m, m);
            for x in &mut b_srs {
                *x /= n_eff;
            }
            // A (m x m) = C_Pinv * V * C_Pinv'
            let mut tmp = vec![0.0; m * k];
            add_products(&mut tmp, &c_pinv_t, &v_mat, m, k);
            let mut a_svy = vec![0.0; m * m];
            add_products(&mut a_svy, &transposed(&tmp, k), &c_pinv_t, m, m);
            if let Some(b_inv) = invert_symmetric(&b_srs, m) {
                // D = B^{-1} * A
                let mut d_mat = vec![0.0; m * m];
                add_products(&mut d_mat, &transposed(&b_inv, m), &a_svy, m, m);
                let tr1: f64 = (0..m).map(|i| d_mat[i * m + i]).sum();
                let mut tr2 = 0.0;
                for r1 in 0..m {
                    for r2 in 0..m {
                        tr2 += d_mat[r1 * m + r2] * d_mat[r2 * m + r1];
                    }
                }
                if tr1 > 0.0 && tr2 > 0.0 {
                    let df1 = (tr1 * tr1) / tr2;
                    let df_r = effective_df_r(design, &eff_prefix, &svy).max(1.0);
                    let df2 = df1 * df_r;
                    let f_pear = x2 / tr1;
                    let p_pear = crate::estimation::ml_common::f_tail(df1, df2, f_pear.max(0.0));
                    scalars.insert("cun_Pear".to_string(), StataScalar::from_f64(x2));
                    scalars.insert("F_Pear".to_string(), StataScalar::from_f64(f_pear));
                    scalars.insert("p_Pear".to_string(), StataScalar::from_f64(p_pear));
                    scalars.insert("df1_Pear".to_string(), StataScalar::from_f64(df1));
                    scalars.insert("df2_Pear".to_string(), StataScalar::from_f64(df2));
                }
            }
        }
    }

    let mut extra = BTreeMap::new();
    extra.insert("Prop".to_string(), prop_mat);
    extra.insert("Obs".to_string(), obs_mat);

    // Only with standard errors do `e(b)` and `e(V)` hold what the table shows (black-box
    // Stata 19.5).
    let stored = if with_se { items[0] } else { TabItem::Cell };
    macros.insert("setype".to_string(), stored.name().to_string());
    let (b, v) = match stored {
        TabItem::Cell => (cell_b, v_mat),
        _ => estimates(stored),
    };

    let result = EstimationResult {
        cmd: "tabulate".to_string(),
        depvar: String::new(),
        title: macros["title"].clone(),
        stripes,
        b,
        v,
        scalars,
        macros,
        extra_matrices: extra,
        esample: svy.esample.clone(),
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
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    let mut lines = Vec::new();
    for &item in items.iter().filter(|_| session.output_enabled()) {
        let (scale, unit) = match item {
            TabItem::Count => (1.0, "of weighted observations"),
            _ if percent => (100.0, "percentage"),
            _ => (1.0, "proportion"),
        };
        let mut table = result.clone();
        if item != stored {
            (table.b, table.v) = estimates(item);
        }
        table.b.iter_mut().for_each(|x| *x *= scale);
        table.v.iter_mut().for_each(|x| *x *= scale * scale);
        if lines.is_empty() && !prefix.noheader {
            lines = table.header_lines();
        }
        if !prefix.notable {
            lines.push(String::new());
            let is_count = matches!(item, TabItem::Count);
            // Like the tables of means, it has no tests.
            table.cmd = "proportion".to_string();
            let mut cells = table.displayed_table("tabulate", level, false);
            let (limits, title) = match is_count {
                true => ("", "Count"),
                false if scale == 1.0 => ("Logit", "Proportion"),
                false => ("Logit", "Percent"),
            };
            if !is_count {
                set_logit_limits(&mut cells, scale);
            }
            let style = Style {
                limits,
                title,
                percent: false,
            };
            lines.extend(fit_lines(session, &table, &cells, level, style));
            lines.push(format!("Key: {} {unit}", item.name()));
        }
    }
    let quiet = DisplayOptions {
        noheader: true,
        notable: true,
        eform: false,
    };
    result.publish_owned_with_display(session, level, quiet)?;
    session.r_returns_mut().clear();
    for line in &lines {
        session.write_output_line(line);
    }
    Ok(())
}

/// Execute `svy: ologit` / `svy: oprobit` with exact Taylor-linearized survey variance,
/// `subpop()`, `fpc()`, `singleunit()`, `offset()`, factor variables, and time-series operators.
fn exec_svy_ordered(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
    link: crate::estimation::discrete::OrderedLink,
) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
            exec_svy_ordered_inner(session, design, prefix, rest, link)
        })
    })
}

#[allow(clippy::too_many_lines)]
fn exec_svy_ordered_inner(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
    link: crate::estimation::discrete::OrderedLink,
) -> Result<(), SessionError> {
    use crate::estimation::discrete::{OrderedLink, OrderedProblem, categorize};
    use crate::estimation::factor::{FittedColumnSpec, FittedComponent};
    use crate::estimation::ml_common::{
        MlProblem, abbrev, embed, fmt_value, invert_sym, is_ignorable_ml_option, maximize,
        parse_iterate, put, row_matrix, screen_collinear, sym_invsym_pivoted,
    };

    let cmd = link.cmd();
    let (main_raw, opts_raw) = split_options(rest);
    let mut level = prefix.level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    let mut offset_var: Option<String> = None;
    let mut max_iter = 16_000usize;
    let mut display = DisplayOptions {
        noheader: prefix.noheader,
        notable: prefix.notable,
        eform: prefix.or || prefix.eform,
    };
    let mut saw_or = prefix.or;
    let mut saw_eform = prefix.eform;

    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
            continue;
        }
        if opt_is(&lower, "level", 1) {
            level = parse_level_option(arg)?;
        } else if abbrev(&lower, "offset", 3) {
            let vraw = arg.unwrap_or("").trim();
            if vraw.is_empty() {
                return Err(SessionError::syntax("offset() requires one variable"));
            }
            let vars = resolve_varlist(session.dataset(), vraw, false)?;
            if vars.len() != 1 {
                return Err(SessionError::syntax("offset() requires one variable"));
            }
            offset_var = Some(vars[0].clone());
        } else if lower == "or" && arg.is_none() {
            if link == OrderedLink::Logit {
                saw_or = true;
                display.eform = true;
            } else {
                return Err(SessionError::runtime(198, "option or not allowed"));
            }
        } else if lower == "eform" {
            saw_eform = true;
            display.eform = true;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg)?;
        } else if (abbrev(&lower, "baselevels", 4)
            || abbrev(&lower, "allbaselevels", 7)
            || abbrev(&lower, "nobaselevels", 6)
            || abbrev(&lower, "noomitted", 6)
            || lower == "omitted"
            || lower == "vsquish")
            && arg.is_none()
        {
            // Display-only table formatting flags.
        } else if is_ignorable_ml_option(&lower)
            || lower == "nolog"
            || lower == "nocoef"
            || abbrev(&lower, "notable", 5)
            || abbrev(&lower, "noheader", 4)
        {
            // Accept ML logging/display flags cleanly.
        } else if abbrev(&lower, "constraints", 1)
            || abbrev(&lower, "collinear", 3)
            || lower == "from"
            || abbrev(&lower, "score", 3)
        {
            return Err(SessionError::not_implemented(format!(
                "svy: {cmd} option {} is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if saw_or && saw_eform {
        return Err(SessionError::runtime(
            198,
            "options or and eform may not be combined",
        ));
    }

    // Bare replay: `svy: ologit [, or level(#) ...]`
    if main_raw.trim().is_empty() {
        let Some(est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != cmd || est.macros.get("prefix").map(String::as_str) != Some("svy") {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        return est.publish_owned_with_display(session, level, display);
    }

    let (body_no_wt, cmd_weight) = extract_weight_clause(main_raw)?;
    if cmd_weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed with svy"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_wt)?;
    let (depvar, rhs_terms) = split_svy_depvar_rhs(session, &varlist_raw)?;
    let mut req = vec![depvar.clone()];
    req.extend(rhs_terms.referenced_variables());
    if let Some(ref ov) = offset_var {
        req.push(ov.clone());
    }
    let ts_terms: Vec<String> = req.iter().filter(|v| v.contains('.')).cloned().collect();
    if !ts_terms.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
    }

    let svy = build_svy_sample(
        session,
        design,
        prefix,
        if_expr.as_deref(),
        in_range.as_ref(),
        &req,
        &[],
    )?;

    // Collect positive-weight subpopulation rows (black-box Stata 19.5: zero-weight rows stay in
    // the survey design sample for `N` and `df_r`, but do not contribute outcome categories,
    // estimation weights, or influence scores).
    let mut sub_pos_svy_idx: Vec<usize> = Vec::new();
    let mut sub_pos_ds_rows: Vec<usize> = Vec::new();
    let mut sub_pos_w: Vec<f64> = Vec::new();
    let mut sub_pos_y: Vec<f64> = Vec::new();
    let mut sub_pos_off: Vec<f64> = Vec::new();
    for (i, (&r, &sub)) in svy.rows.iter().zip(&svy.in_subpop).enumerate() {
        if !sub || svy.weights[i] <= 0.0 {
            continue;
        }
        let Some(StataNum::Finite(yv)) = session
            .dataset()
            .variable(&depvar)
            .and_then(|v| v.data().get_num(r))
        else {
            continue;
        };
        let offv = match &offset_var {
            Some(ov) => match session
                .dataset()
                .variable(ov)
                .and_then(|v| v.data().get_num(r))
            {
                Some(StataNum::Finite(v)) => v,
                _ => continue,
            },
            None => 0.0,
        };
        sub_pos_svy_idx.push(i);
        sub_pos_ds_rows.push(r);
        sub_pos_w.push(svy.weights[i]);
        sub_pos_y.push(yv);
        sub_pos_off.push(offv);
    }
    if sub_pos_ds_rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let (cats, yidx_pos) = categorize(&sub_pos_y);
    if cats.len() < 2 {
        return Err(SessionError::runtime(148, "too few categories"));
    }
    let n_pos = sub_pos_ds_rows.len();
    let ncut = cats.len() - 1;

    let mut expanded = expand_svy_design(session, &rhs_terms, &sub_pos_ds_rows, &depvar, false)?;
    let idx_pos: Vec<usize> = (0..n_pos).collect();
    let active_cols = screen_collinear(&mut expanded, &idx_pos, &sub_pos_w, true);
    let k = active_cols.len();
    let p = k + ncut;

    // Normalize weights to mean 1 so tiny weights (~1e-9) never trip optimizer stopping tolerances
    // (weighted MLE is invariant to positive constant scaling, and `w_opt * H_opt^{-1}` cancels
    // the scale factor identically in the Taylor influence scores).
    let wsum_pos: f64 = sub_pos_w.iter().sum();
    let w_scale = n_pos as f64 / wsum_pos;
    let w_opt: Vec<f64> = sub_pos_w.iter().map(|&w| w * w_scale).collect();
    let wsum_opt: f64 = w_opt.iter().sum();

    // Weighted zero-mean / unit-SD standardization of active regressors so shifted (`x + 1e8`)
    // and rescaled (`x / 1e5`) covariates converge cleanly; cutpoints shift by `sum(mu_j * b_j)`.
    let mut mu = vec![0.0_f64; k];
    let mut sd = vec![1.0_f64; k];
    for (j, &col) in active_cols.iter().enumerate() {
        let vals = &expanded.full_columns[col];
        let m: f64 = vals
            .iter()
            .zip(&sub_pos_w)
            .map(|(&v, &w)| w * v)
            .sum::<f64>()
            / wsum_pos;
        let var: f64 = vals
            .iter()
            .zip(&sub_pos_w)
            .map(|(&v, &w)| w * (v - m).powi(2))
            .sum::<f64>()
            / wsum_pos;
        let s = var.sqrt();
        mu[j] = m;
        sd[j] = if s.is_finite() && s > 1e-30 { s } else { 1.0 };
    }
    let mut z_flat = vec![0.0_f64; n_pos * k];
    for (j, &col) in active_cols.iter().enumerate() {
        let vals = &expanded.full_columns[col];
        let mj = mu[j];
        let inv_sj = 1.0 / sd[j];
        for i in 0..n_pos {
            z_flat[i * k + j] = (vals[i] - mj) * inv_sj;
        }
    }

    let problem_z = OrderedProblem {
        link,
        x: z_flat,
        yidx: yidx_pos.clone(),
        w: w_opt.clone(),
        off: sub_pos_off.clone(),
        k,
        ncut,
    };

    let mut wj = vec![0.0_f64; cats.len()];
    for (i, &j) in yidx_pos.iter().enumerate() {
        wj[j] += w_opt[i];
    }
    let mut b0_z = vec![0.0_f64; p];
    let mut cum = 0.0_f64;
    for j in 0..ncut {
        cum += wj[j];
        b0_z[k + j] = link.quantile((cum / wsum_opt).clamp(1e-12, 1.0 - 1e-12));
    }
    let cancel = session.cancel_token().clone();
    if offset_var.is_some() {
        let null = OrderedProblem {
            link,
            x: Vec::new(),
            yidx: yidx_pos,
            w: w_opt.clone(),
            off: sub_pos_off,
            k: 0,
            ncut,
        };
        let fit0 = maximize(&null, b0_z[k..].to_vec(), 16_000, &cancel)?;
        b0_z[k..].copy_from_slice(&fit0.b);
    }

    let fit_z = maximize(&problem_z, b0_z, max_iter, &cancel)?;
    let derivs_z = problem_z.derivs(&fit_z.b);
    let v_oim_z =
        invert_sym(&derivs_z.neg_h, p).unwrap_or_else(|| sym_invsym_pivoted(&derivs_z.neg_h, p).0);

    // Map `b_z -> b_act` in original coordinates:
    //   beta_orig[j] = beta_z[j] / sd[j]
    //   cut_orig[m]  = cut_z[m] + sum_j (mu[j] / sd[j]) * beta_z[j]
    let mut b_act = vec![0.0_f64; p];
    let mut cut_shift = 0.0_f64;
    for j in 0..k {
        let bj = fit_z.b[j] / sd[j];
        b_act[j] = bj;
        cut_shift += mu[j] * bj;
    }
    for m in 0..ncut {
        b_act[k + m] = fit_z.b[k + m] + cut_shift;
    }

    // Observation-level Taylor influence scores `u_i = T * (H_z^{-1} * w_opt_i * s_{z,i})`.
    let raw_scores_z = problem_z.scores(&fit_z.b);
    let add_scores = |rows: Range<usize>, u: &mut Vec<f64>| {
        weigh_rows(&raw_scores_z[rows.start * p..rows.end * p], &w_opt[rows], u);
    };
    let unscale = |u_z: &[f64], u_orig: &mut [f64]| {
        let mut u_shift = 0.0_f64;
        for j in 0..k {
            let uj = u_z[j] / sd[j];
            u_orig[j] = uj;
            u_shift += mu[j] * uj;
        }
        for m in 0..ncut {
            u_orig[k + m] = u_z[k + m] + u_shift;
        }
    };
    let totals = influence_totals(&svy, &sub_pos_svy_idx, &v_oim_z, p, add_scores, unscale);
    let v_act = taylor_linearized_vce(&svy, &totals, p, true);

    // Embed into full parameter space: regressor stripes (eq = depvar), then `/:cut1..cut{ncut}`.
    let kx_total = expanded.spec.n_cols();
    let mut solver_cols = active_cols.clone();
    for j in 0..ncut {
        solver_cols.push(kx_total + j);
    }
    let k_total = kx_total + ncut;
    let (b_full, v_full) = embed(&b_act, &v_act, &solver_cols, k_total);

    let mut fitted_design = expanded.spec;
    if fitted_design.columns.iter().any(|c| c.is_omitted) {
        // Capture estimation-time alias snapshot on the exact positive-weight subpopulation rows
        // (never polluted by non-subpop cells or zero-weight rows with missing covariates).
        let mut fit_mask = vec![false; svy.esample.len()];
        for &r in &sub_pos_ds_rows {
            if r < fit_mask.len() {
                fit_mask[r] = true;
            }
        }
        fitted_design.alias_snapshot =
            crate::estimation::estimability::DesignAliasSnapshot::capture(
                &fitted_design,
                session.dataset(),
                &fit_mask,
            )
            .map(std::sync::Arc::new);
    }
    for j in 0..ncut {
        fitted_design.columns.push(FittedColumnSpec {
            stripe: ("/".to_string(), format!("cut{}", j + 1)),
            components: vec![FittedComponent::Constant],
            is_base: false,
            is_empty: false,
            is_duplicate: false,
            is_omitted: false,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        });
    }
    let stripes = fitted_design.stripes();

    let has_rhs = kx_total > 0;
    let df_r = effective_df_r(design, prefix, &svy);
    let v_rank = crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&v_act, p);
    let mut scalars = BTreeMap::new();
    let mut macros = BTreeMap::new();
    populate_common_svy_meta(&mut scalars, &mut macros, design, prefix, &svy, cmd);
    put(&mut scalars, "rank", v_rank as f64);
    put(&mut scalars, "ic", fit_z.iterations as f64);
    put(&mut scalars, "k", k_total as f64);
    put(
        &mut scalars,
        "k_eq",
        if has_rhs {
            (1 + ncut) as f64
        } else {
            ncut as f64
        },
    );
    put(&mut scalars, "k_eq_model", if has_rhs { 1.0 } else { 0.0 });
    put(&mut scalars, "k_dv", 1.0);
    put(&mut scalars, "k_cat", cats.len() as f64);
    put(&mut scalars, "k_aux", ncut as f64);
    put(&mut scalars, "k_autoCns", (kx_total - k) as f64);
    put(&mut scalars, "noconstant", if has_rhs { 1.0 } else { 0.0 });
    put(&mut scalars, "consonly", if has_rhs { 0.0 } else { 1.0 });
    put(
        &mut scalars,
        "converged",
        if fit_z.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", 0.0);
    put(&mut scalars, "N_cd", 0.0);

    if k > 0 {
        let mut sub_v = vec![0.0_f64; k * k];
        for r in 0..k {
            for c in 0..k {
                sub_v[r * k + c] = v_act[r * p + c];
            }
        }
        let slope_rank =
            crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&sub_v, k);
        let slope_idx: Vec<usize> = (0..k).collect();
        if slope_rank == k
            && df_r - (k as f64) + 1.0 > 0.0
            && let Some((df_m, f_val, p_val)) = wald_f_stat(&b_act, &v_act, &slope_idx, df_r)
        {
            put(&mut scalars, "df_m", df_m);
            put(&mut scalars, "F", f_val);
            put(&mut scalars, "p", p_val);
        } else {
            put(&mut scalars, "df_m", slope_rank as f64);
            scalars.insert(
                "F".to_string(),
                StataScalar::Missing(crate::session::StataMissing::Dot),
            );
            scalars.insert(
                "p".to_string(),
                StataScalar::Missing(crate::session::StataMissing::Dot),
            );
        }
    } else if has_rhs {
        put(&mut scalars, "df_m", 0.0);
        scalars.insert(
            "F".to_string(),
            StataScalar::Missing(crate::session::StataMissing::Dot),
        );
        scalars.insert(
            "p".to_string(),
            StataScalar::Missing(crate::session::StataMissing::Dot),
        );
    }

    let title = match link {
        OrderedLink::Logit => "Survey: Ordered logistic regression",
        OrderedLink::Probit => "Survey: Ordered probit regression",
    };
    macros.insert("depvar".to_string(), depvar.clone());
    macros.insert("title".to_string(), title.to_string());
    macros.insert(
        "predict".to_string(),
        if link == OrderedLink::Logit {
            "ologit_p".to_string()
        } else {
            "oprobi_p".to_string()
        },
    );
    macros.insert("marginsprop".to_string(), "addcons".to_string());
    macros.insert(
        "depvar_outcomes".to_string(),
        cats.iter()
            .map(|c| fmt_value(*c))
            .collect::<Vec<_>>()
            .join(" "),
    );
    macros.insert(
        "cmdline".to_string(),
        format!("svy : {cmd} {}", rest.trim()),
    );
    if let Some(ref ov) = offset_var {
        macros.insert("offset".to_string(), ov.clone());
    }

    let mut extra = BTreeMap::new();
    extra.insert("cat".to_string(), row_matrix(&cats));

    let result = EstimationResult {
        cmd: cmd.to_string(),
        depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: extra,
        esample: svy.esample,
        design: fitted_design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: if link == OrderedLink::Logit {
            PredictionLink::Logistic
        } else {
            PredictionLink::Probit
        },
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)
}

fn is_stata_missing_literal(s: &str) -> bool {
    let b = s.as_bytes();
    b == b"." || (b.len() == 2 && b[0] == b'.' && b[1].is_ascii_lowercase())
}

fn exec_svy_mlogit(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
            exec_svy_mlogit_inner(session, design, prefix, rest)
        })
    })
}

#[allow(clippy::too_many_lines)]
fn exec_svy_mlogit_inner(
    session: &mut StataSession,
    design: &SvyDesign,
    prefix: &SvyPrefixOpts,
    rest: &str,
) -> Result<(), SessionError> {
    use crate::estimation::discrete::{MlogitProblem, categorize, mlogit_equation_names};
    use crate::estimation::ml_common::{
        MlProblem, abbrev, embed, fmt_value, invert_sym, is_ignorable_ml_option, maximize,
        parse_iterate, put, row_matrix, screen_collinear, sym_invsym_pivoted,
    };

    let (main_raw, opts_raw) = split_options(rest);
    let mut level = prefix.level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    let mut noconstant = false;
    let mut base_outcome: Option<f64> = None;
    let mut saw_base_outcome = false;
    let mut max_iter = 16_000usize;
    let mut display = DisplayOptions {
        noheader: prefix.noheader,
        notable: prefix.notable,
        eform: prefix.rrr,
    };

    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
            continue;
        }
        if opt_is(&lower, "level", 1) {
            level = parse_level_option(arg)?;
        } else if abbrev(&lower, "noconstant", 6) && arg.is_none() {
            noconstant = true;
        } else if (abbrev(&lower, "baseoutcome", 1) || abbrev(&lower, "basecategory", 4))
            && let Some(raw_b) = arg
        {
            if saw_base_outcome {
                return Err(SessionError::runtime(
                    198,
                    "option baseoutcome() already specified",
                ));
            }
            saw_base_outcome = true;
            let trimmed_b = raw_b.trim();
            if trimmed_b.is_empty() || is_stata_missing_literal(trimmed_b) {
                base_outcome = None;
            } else {
                let v: f64 = trimmed_b
                    .parse()
                    .map_err(|_| SessionError::runtime(198, "invalid baseoutcome()"))?;
                if !v.is_finite() {
                    return Err(SessionError::runtime(198, "invalid baseoutcome()"));
                }
                base_outcome = Some(v);
            }
        } else if lower == "rrr" && arg.is_none() {
            display.eform = true;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg)?;
        } else if (abbrev(&lower, "baselevels", 4)
            || abbrev(&lower, "allbaselevels", 7)
            || abbrev(&lower, "nobaselevels", 6)
            || abbrev(&lower, "noomitted", 6)
            || lower == "omitted"
            || lower == "vsquish")
            && arg.is_none()
        {
            // Display-only table formatting flags.
        } else if is_ignorable_ml_option(&lower)
            || lower == "nolog"
            || lower == "nocoef"
            || abbrev(&lower, "notable", 5)
            || abbrev(&lower, "noheader", 4)
        {
            // Accept ML logging/display flags cleanly.
        } else if abbrev(&lower, "constraints", 1)
            || abbrev(&lower, "collinear", 3)
            || lower == "from"
            || abbrev(&lower, "score", 3)
        {
            return Err(SessionError::not_implemented(format!(
                "svy: mlogit option {} is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    // Bare replay: `svy: mlogit [, rrr level(#) ...]`
    if main_raw.trim().is_empty() {
        let Some(est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != "mlogit" || est.macros.get("prefix").map(String::as_str) != Some("svy") {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        return est.publish_owned_with_display(session, level, display);
    }

    let (body_no_wt, cmd_weight) = extract_weight_clause(main_raw)?;
    if cmd_weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed with svy"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_wt)?;
    let (depvar, rhs_terms) = split_svy_depvar_rhs(session, &varlist_raw)?;
    let mut req = vec![depvar.clone()];
    req.extend(rhs_terms.referenced_variables());
    let ts_terms: Vec<String> = req.iter().filter(|v| v.contains('.')).cloned().collect();
    if !ts_terms.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
    }

    let svy = build_svy_sample(
        session,
        design,
        prefix,
        if_expr.as_deref(),
        in_range.as_ref(),
        &req,
        &[],
    )?;

    let mut sub_pos_svy_idx: Vec<usize> = Vec::new();
    let mut sub_pos_ds_rows: Vec<usize> = Vec::new();
    let mut sub_pos_w: Vec<f64> = Vec::new();
    let mut sub_pos_y: Vec<f64> = Vec::new();
    for (i, (&r, &sub)) in svy.rows.iter().zip(&svy.in_subpop).enumerate() {
        if !sub || svy.weights[i] <= 0.0 {
            continue;
        }
        let Some(StataNum::Finite(yv)) = session
            .dataset()
            .variable(&depvar)
            .and_then(|v| v.data().get_num(r))
        else {
            continue;
        };
        sub_pos_svy_idx.push(i);
        sub_pos_ds_rows.push(r);
        sub_pos_w.push(svy.weights[i]);
        sub_pos_y.push(yv);
    }
    if sub_pos_ds_rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let (outs, yidx_pos) = categorize(&sub_pos_y);
    if outs.len() < 2 {
        return Err(SessionError::runtime(148, "too few categories"));
    }
    let n_pos = sub_pos_ds_rows.len();

    // Weighted frequency per outcome (default baseoutcome is the highest weighted frequency,
    // tie-broken by smallest outcome value — matching black-box Stata 19.5 `svy: mlogit`).
    let mut w_out = vec![0.0_f64; outs.len()];
    for (&yi, &w) in yidx_pos.iter().zip(&sub_pos_w) {
        w_out[yi] += w;
    }
    let base = match base_outcome {
        Some(val) => outs
            .iter()
            .position(|&o| (o - val).abs() <= 1e-12)
            .ok_or_else(|| {
                SessionError::runtime(111, format!("baseoutcome({val}) not found in {depvar}"))
            })?,
        None => {
            let mut best_idx = 0usize;
            let mut best_w = w_out[0];
            for (j, &wj) in w_out.iter().enumerate().skip(1) {
                if wj > best_w {
                    best_w = wj;
                    best_idx = j;
                }
            }
            best_idx
        }
    };
    let eqs: Vec<usize> = (0..outs.len()).filter(|&o| o != base).collect();
    let n_eq = eqs.len();

    let mut expanded =
        expand_svy_design(session, &rhs_terms, &sub_pos_ds_rows, &depvar, !noconstant)?;
    let idx_pos: Vec<usize> = (0..n_pos).collect();
    let active_cols = screen_collinear(&mut expanded, &idx_pos, &sub_pos_w, !noconstant);
    let p_x = active_cols.len();
    if p_x == 0 {
        return Err(SessionError::runtime(102, "no active regressors"));
    }
    let q = n_eq * p_x;
    let cons_pos: Option<usize> = active_cols
        .iter()
        .position(|&c| expanded.spec.columns[c].stripe.1 == "_cons");

    let wsum_pos: f64 = sub_pos_w.iter().sum();
    let w_scale = (n_pos as f64) / wsum_pos;
    let w_opt: Vec<f64> = sub_pos_w.iter().map(|&w| w * w_scale).collect();

    // Scale covariates cleanly for numerical conditioning:
    // - With constant: weighted zero-mean / unit-SD standardization on non-constant columns.
    // - Without constant: weighted RMS scaling only (no mean centering).
    let mut mu = vec![0.0_f64; p_x];
    let mut sd = vec![1.0_f64; p_x];
    for (j, &col) in active_cols.iter().enumerate() {
        if Some(j) == cons_pos {
            continue;
        }
        let vals = &expanded.full_columns[col];
        if cons_pos.is_some() {
            let m: f64 = vals
                .iter()
                .zip(&sub_pos_w)
                .map(|(&v, &w)| w * v)
                .sum::<f64>()
                / wsum_pos;
            let var: f64 = vals
                .iter()
                .zip(&sub_pos_w)
                .map(|(&v, &w)| w * (v - m).powi(2))
                .sum::<f64>()
                / wsum_pos;
            let s = var.sqrt();
            mu[j] = m;
            sd[j] = if s.is_finite() && s > 1e-30 { s } else { 1.0 };
        } else {
            let ms: f64 = vals
                .iter()
                .zip(&sub_pos_w)
                .map(|(&v, &w)| w * v * v)
                .sum::<f64>()
                / wsum_pos;
            let s = ms.sqrt();
            sd[j] = if s.is_finite() && s > 1e-30 { s } else { 1.0 };
        }
    }
    let mut z_flat = vec![0.0_f64; n_pos * p_x];
    for (j, &col) in active_cols.iter().enumerate() {
        let vals = &expanded.full_columns[col];
        let mj = mu[j];
        let inv_sj = 1.0 / sd[j];
        for i in 0..n_pos {
            z_flat[i * p_x + j] = (vals[i] - mj) * inv_sj;
        }
    }

    let problem_z = MlogitProblem {
        x: DesignRows::all(&z_flat, n_pos, p_x),
        p: p_x,
        yidx: yidx_pos,
        w: w_opt.clone(),
        eqs: eqs.clone(),
    };
    let mut b0_z = vec![0.0_f64; q];
    if let Some(cp) = cons_pos {
        let wb = w_out[base].max(1e-300);
        for (e, &o) in eqs.iter().enumerate() {
            b0_z[e * p_x + cp] = (w_out[o] / wb).clamp(1e-12, 1e12).ln();
        }
    }
    let cancel = session.cancel_token().clone();
    let fit_z = maximize(&problem_z, b0_z, max_iter, &cancel)?;
    let derivs_z = problem_z.derivs(&fit_z.b);
    let v_oim_z =
        invert_sym(&derivs_z.neg_h, q).unwrap_or_else(|| sym_invsym_pivoted(&derivs_z.neg_h, q).0);

    // Map `b_z -> b_act` in original coordinates:
    //   beta_orig[e, j]  = beta_z[e, j] / sd[j]                 (j != cons_pos)
    //   beta_orig[e, cp] = beta_z[e, cp] - sum_{j != cp} mu[j] * beta_orig[e, j]
    let unscale = |vec_z: &[f64], out: &mut [f64]| {
        for e in 0..n_eq {
            let base_off = e * p_x;
            let mut shift = 0.0_f64;
            for j in 0..p_x {
                if Some(j) == cons_pos {
                    continue;
                }
                let val = vec_z[base_off + j] / sd[j];
                out[base_off + j] = val;
                shift += mu[j] * val;
            }
            if let Some(cp) = cons_pos {
                out[base_off + cp] = vec_z[base_off + cp] - shift;
            }
        }
    };
    let mut b_act = vec![0.0_f64; q];
    unscale(&fit_z.b, &mut b_act);

    // Observation-level Taylor influence scores `u_i = T * (H_z^{-1} * w_opt_i * s_{z,i})`.
    let raw_scores_z = problem_z.scores(&fit_z.b);
    let add_scores = |rows: Range<usize>, u: &mut Vec<f64>| {
        for i in rows {
            u.extend(raw_scores_z.row(i).iter().map(|s| w_opt[i] * s));
        }
    };
    let totals = influence_totals(&svy, &sub_pos_svy_idx, &v_oim_z, q, add_scores, unscale);
    let v_act = taylor_linearized_vce(&svy, &totals, q, true);

    // Full equation-block layout (all `outs.len()` equations, base outcome all `o.`-omitted).
    let kx_total = expanded.spec.n_cols();
    let legacy_v10 = session.version_num() < 11.0;
    let eq_order: Vec<usize> = if legacy_v10 {
        eqs.clone()
    } else {
        (0..outs.len()).collect()
    };
    let k_total = eq_order.len() * kx_total;
    let mut solver_cols = Vec::with_capacity(q);
    for (pos, &o) in eq_order.iter().enumerate() {
        if o == base {
            continue;
        }
        for &c in &active_cols {
            solver_cols.push(pos * kx_total + c);
        }
    }
    let (b_full, v_full) = embed(&b_act, &v_act, &solver_cols, k_total);

    let eq_names = mlogit_equation_names(session, &depvar, &outs);
    let mut fitted_design = expanded.spec.clone();
    if fitted_design.columns.iter().any(|c| c.is_omitted) {
        let mut fit_mask = vec![false; svy.esample.len()];
        for &r in &sub_pos_ds_rows {
            if r < fit_mask.len() {
                fit_mask[r] = true;
            }
        }
        fitted_design.alias_snapshot =
            crate::estimation::estimability::DesignAliasSnapshot::capture(
                &fitted_design,
                session.dataset(),
                &fit_mask,
            )
            .map(std::sync::Arc::new);
    }
    fitted_design.columns.clear();
    for &j in &eq_order {
        for col in &expanded.spec.columns {
            let mut c = col.clone();
            if j == base && !c.is_omitted {
                c.mark_omitted();
            }
            c.stripe.0 = eq_names[j].clone();
            fitted_design.columns.push(c);
        }
    }
    let stripes = fitted_design.stripes();

    let slope_idx: Vec<usize> = (0..n_eq)
        .flat_map(|e| {
            (0..p_x)
                .filter(move |&a| Some(a) != cons_pos)
                .map(move |a| e * p_x + a)
        })
        .collect();
    let df_r = effective_df_r(design, prefix, &svy);
    let v_rank = crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&v_act, q);
    let mut scalars = BTreeMap::new();
    let mut macros = BTreeMap::new();
    populate_common_svy_meta(&mut scalars, &mut macros, design, prefix, &svy, "mlogit");
    put(&mut scalars, "rank", v_rank as f64);
    put(&mut scalars, "ic", fit_z.iterations as f64);
    put(&mut scalars, "k", (kx_total * n_eq) as f64);
    put(&mut scalars, "k_dv", 1.0);
    put(&mut scalars, "k_out", outs.len() as f64);
    put(&mut scalars, "baseout", outs[base]);
    put(&mut scalars, "ibaseout", (base + 1) as f64);
    if legacy_v10 {
        put(&mut scalars, "k_eq", n_eq as f64);
        put(&mut scalars, "k_eq_model", n_eq as f64);
        put(&mut scalars, "k_eform", n_eq as f64);
    } else {
        put(&mut scalars, "k_eq", outs.len() as f64);
        put(&mut scalars, "k_eq_model", outs.len() as f64);
        put(&mut scalars, "k_eq_base", (base + 1) as f64);
        put(&mut scalars, "k_eform", outs.len() as f64);
    }
    put(&mut scalars, "k_autoCns", ((kx_total - p_x) * n_eq) as f64);
    put(
        &mut scalars,
        "noconstant",
        if noconstant { 1.0 } else { 0.0 },
    );
    put(
        &mut scalars,
        "consonly",
        if slope_idx.is_empty() { 1.0 } else { 0.0 },
    );
    put(
        &mut scalars,
        "converged",
        if fit_z.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", 0.0);
    put(&mut scalars, "N_cd", 0.0);

    let m = slope_idx.len();
    if m > 0 {
        let mut sub_v = vec![0.0_f64; m * m];
        for (r, &ir) in slope_idx.iter().enumerate() {
            for (c, &ic) in slope_idx.iter().enumerate() {
                sub_v[r * m + c] = v_act[ir * q + ic];
            }
        }
        let slope_rank =
            crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&sub_v, m);
        if slope_rank == m
            && df_r - (m as f64) + 1.0 > 0.0
            && let Some((df_m, f_val, p_val)) = wald_f_stat(&b_act, &v_act, &slope_idx, df_r)
        {
            put(&mut scalars, "df_m", df_m);
            put(&mut scalars, "F", f_val);
            put(&mut scalars, "p", p_val);
        } else {
            put(&mut scalars, "df_m", slope_rank as f64);
            scalars.insert(
                "F".to_string(),
                StataScalar::Missing(crate::session::StataMissing::Dot),
            );
            scalars.insert(
                "p".to_string(),
                StataScalar::Missing(crate::session::StataMissing::Dot),
            );
        }
    } else {
        put(&mut scalars, "df_m", 0.0);
        scalars.insert(
            "F".to_string(),
            StataScalar::Missing(crate::session::StataMissing::Dot),
        );
        scalars.insert(
            "p".to_string(),
            StataScalar::Missing(crate::session::StataMissing::Dot),
        );
    }

    let title = "Survey: Multinomial logistic regression";
    macros.insert("depvar".to_string(), depvar.clone());
    macros.insert("title".to_string(), title.to_string());
    macros.insert("predict".to_string(), "mlogit_p".to_string());
    macros.insert("marginsnotok".to_string(), "stdp stddp SCores".to_string());
    let names_out: Vec<String> = eq_order.iter().map(|&j| eq_names[j].clone()).collect();
    macros.insert("eqnames".to_string(), names_out.join(" "));
    macros.insert(
        "depvar_outcomes".to_string(),
        outs.iter()
            .map(|c| fmt_value(*c))
            .collect::<Vec<_>>()
            .join(" "),
    );
    macros.insert(
        "cmdline".to_string(),
        format!("svy : mlogit {}", rest.trim()),
    );

    let mut extra = BTreeMap::new();
    extra.insert("out".to_string(), row_matrix(&outs));

    let result = EstimationResult {
        cmd: "mlogit".to_string(),
        depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: extra,
        esample: svy.esample,
        design: fitted_design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Logistic,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole numbers below `n`, always the same for one `seed`.
    fn draws(seed: u64) -> impl FnMut(usize) -> usize {
        let mut state = seed;
        move |n| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % n
        }
    }

    fn sample(strata: &[usize], psus: &[usize], singleunit: &str) -> SvySampleRows {
        let n = strata.len();
        let units = SvyUnits::new(strata, psus, &(0..n).collect::<Vec<_>>());
        SvySampleRows {
            rows: (0..n).collect(),
            omitted: Vec::new(),
            in_subpop: vec![true; n],
            weights: vec![1.0; n],
            n_strata: units.strata.len() - 1,
            n_strata_omit: 0,
            n_psu: units.starts.len() - 1,
            units,
            skips_unweighted: false,
            census: false,
            fpcs: None,
            n_pop: n as f64,
            n_sub: n,
            n_subpop: n as f64,
            drawn: (n as f64, n as f64),
            has_subpop: false,
            singleunit: singleunit.to_string(),
            esample: vec![true; n],
            whole: None,
        }
    }

    /// The variance written out: units by stratum and PSU, the totals added row by row, and every
    /// product in its turn.
    fn plain_vce(
        strata: &[usize],
        psus: &[usize],
        scores: &[Vec<f64>],
        k: usize,
        singleunit: &str,
    ) -> Vec<f64> {
        let mut units: BTreeMap<usize, BTreeMap<usize, Vec<f64>>> = BTreeMap::new();
        for ((&stratum, &psu), score) in strata.iter().zip(psus).zip(scores) {
            let units = units.entry(stratum).or_default();
            let total = units.entry(psu).or_insert_with(|| vec![0.0; k]);
            for (sum, x) in total.iter_mut().zip(score) {
                *sum += x;
            }
        }
        let inv = 1.0 / units.values().map(BTreeMap::len).sum::<usize>() as f64;
        let mut grand = vec![0.0; k];
        for total in units.values().flat_map(BTreeMap::values) {
            for (mean, z) in grand.iter_mut().zip(total) {
                *mean += z * inv;
            }
        }
        let mut v = vec![0.0; k * k];
        for units in units.values() {
            let nh = units.len() as f64;
            let (mean, scale) = match units.len() {
                1 if singleunit == "certainty" => continue,
                1 => (grand.clone(), 1.0),
                _ => {
                    let mut mean = vec![0.0; k];
                    for total in units.values() {
                        for (mean, z) in mean.iter_mut().zip(total) {
                            *mean += z / nh;
                        }
                    }
                    (mean, nh / (nh - 1.0))
                }
            };
            for z in units.values() {
                for a in 0..k {
                    for b in 0..k {
                        v[a * k + b] += scale * (z[a] - mean[a]) * (z[b] - mean[b]);
                    }
                }
            }
        }
        v
    }

    #[test]
    fn units_have_the_order_of_their_keys_and_keep_the_order_of_their_rows() {
        let (strata, psus) = ([5, 0, 5, 0, 5, 0], [1, 9, 0, 2, 1, 9]);
        let units = SvyUnits::new(&strata, &psus, &[0, 1, 2, 3, 4, 5]);
        assert_eq!(units.rows, [3, 1, 5, 2, 0, 4]);
        assert_eq!(units.starts, [0, 1, 3, 4, 6]);
        assert_eq!(units.strata, [0, 2, 4]);
        assert_eq!(units.of_row, [3, 1, 2, 0, 3, 1]);
        // Without the rows 2 and 3.
        let units = SvyUnits::new(&strata, &psus, &[0, 1, 4, 5]);
        assert_eq!(units.rows, [1, 5, 0, 4]);
        assert_eq!(units.starts, [0, 2, 4]);
        assert_eq!(units.strata, [0, 1, 2]);
        assert_eq!(units.of_row, [1, 0, 0, 0, 1, 0]);
    }

    #[test]
    fn keys_are_numbered_in_their_order_whether_or_not_they_come_in_it() {
        for list in [vec![2, 2, 3, 7, 7], vec![7, 2, 2, 9, 7, 3, 2], vec![]] {
            let mut codes = KeyCodes::new();
            list.iter().for_each(|key| codes.push(key));
            let (keys, codes) = codes.finish();
            assert!(keys.is_sorted_by(|a, b| a < b), "{keys:?}");
            let back: Vec<i32> = codes.iter().map(|&code| keys[code]).collect();
            assert_eq!(back, list);
        }
    }

    #[test]
    fn variance_has_the_bits_of_the_sums_written_out() {
        for seed in 0..60 {
            let mut draw = draws(seed);
            let (n, k) = (5 + draw(200), 1 + draw(14));
            let (n_strata, n_psus) = (1 + draw(6), 1 + draw(40));
            let strata: Vec<usize> = (0..n).map(|_| draw(n_strata)).collect();
            let psus: Vec<usize> = (0..n).map(|_| draw(n_psus)).collect();
            // Now and then most scores are zero, as for groups that occur in some strata only.
            let nested = draw(2) == 0;
            let mut scores = Vec::new();
            for stratum in &strata {
                let mut score = vec![0.0; k];
                for (j, x) in score.iter_mut().enumerate() {
                    if !nested || j % n_strata == *stratum {
                        *x = (draw(2_000_001) as f64 - 1e6) / 7.0;
                    }
                }
                scores.push(score);
            }
            for singleunit in ["certainty", "centered"] {
                let survey = sample(&strata, &psus, singleunit);
                let (v, _) = taylor_linearized_vce_with_centering(&survey, &scores, k, true);
                let expected = plain_vce(&strata, &psus, &scores, k, singleunit);
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
                assert_eq!(bits(&v), bits(&expected), "seed {seed}, {singleunit}");
            }
        }
    }

    #[test]
    fn rank_is_that_of_the_sweep() {
        for seed in 0..80 {
            let mut draw = draws(seed);
            let p = 1 + draw([12, 200][seed as usize % 2]);
            let n = 1 + draw(2 * p);
            let scales: Vec<f64> = (0..p).map(|_| 10f64.powi(draw(9) as i32 - 4)).collect();
            let mut v = vec![0.0; p * p];
            for _ in 0..n {
                let keeps = 1 + draw(4);
                let mut z = || {
                    if draw(keeps) == 0 {
                        draw(2001) as f64 - 1e3
                    } else {
                        0.0
                    }
                };
                let z: Vec<f64> = scales.iter().map(|scale| scale * z()).collect();
                add_products(&mut v, &z, &z, p, p);
            }
            let expected = crate::estimation::ml_common::sym_invsym_pivoted(&v, p).1;
            assert_eq!(rank_of(&v, p), expected, "seed {seed}");
        }
        assert_eq!(rank_of(&[f64::NAN, 0.0, 0.0, 1.0], 2), 1);
        assert_eq!(rank_of(&[1e-20], 1), 0);
        assert_eq!(rank_of(&[], 0), 0);
    }

    #[test]
    fn groups_take_space_only_in_the_units_that_have_them() {
        // One unit for each row, and as many groups as rows: a table of units by groups would have
        // 10,000,000,000 cells.
        let n = 100_000;
        let order: Vec<usize> = (0..n).collect();
        let groups: Vec<Option<usize>> = (0..n).map(|i| (i % 3 > 0).then_some(n - 1 - i)).collect();
        let units = SvyUnits::new(&vec![0; n], &order, &order);
        let cells = SvyCells::new(&units, &groups, n);
        assert_eq!(cells.groups.len(), groups.iter().flatten().count());
        assert_eq!(cells.starts.len(), n + 1);
        for (i, group) in groups.iter().enumerate() {
            let own = cells.starts[i]..cells.starts[i + 1];
            assert_eq!(cells.groups[own].first(), group.as_ref());
        }
    }
}
