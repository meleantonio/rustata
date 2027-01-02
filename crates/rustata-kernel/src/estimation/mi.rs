//! `mi`: data with multiple imputations, and `mi estimate`, which combines the fits of the
//! imputations by Rubin's rules.
//!
//! The layouts, the names, the results and the errors are black-box Stata 19.5. A command reads the
//! data into one complete dataset per imputation ([`Mi::set`]), works on those, and writes them back
//! ([`Mi::write`]), which also makes the imputations agree with m = 0 the way `mi update` does.
//! Everything else, like `mi impute` and the style `flongsep`, is r(199).

use super::bootstrap::{find_top_level, leaves_out_the_same, left_out};
use super::estimates::matrix_cell_f64;
use super::ml_common::{f_tail, sym_invsym_pivoted};
use super::postest::invttail;
use super::result::{is_level_option, parse_level_option, two_sided_tail};
use super::sample::extract_raw_weight_clause;
use super::simulate::Repeat;
use super::survival::weight_variable;
use crate::commands::{
    extract_if_in, extract_if_in_after_exp, parse_options, resolve_varlist,
    resolve_varlist_repeats, split_options,
};
use crate::dataset::types::{PackedCol, PackedNum};
use crate::dataset::{
    ColumnData, PackedByte, StataDataset, StataNum, StataStorageType, StataVariable,
    concat_cast_columns, gather_column, promote_storage_types,
};
use crate::runtime::ado_spine::confidence_level;
use crate::runtime::control_flow::expand_numlist_capped;
use crate::runtime::repetitions::{SharedData, repeat_all};
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

mod impute;
pub(super) mod table;

/// The characteristics with the imputed, the passive and the regular variables.
const LISTS: [&str; 3] = ["_mi_ivars", "_mi_pvars", "_mi_rvars"];
const SYSTEM: [&str; 3] = ["_mi_miss", "_mi_m", "_mi_id"];
const STSET: [&str; 5] = ["_st", "_d", "_t", "_t0", "_origin"];
const LABELS: &str = "Incomplete observation|Imputation number|Observation ID";

const VARYING: &str = "imputed and passive variables not allowed";

type Outcome<T = ()> = Result<T, SessionError>;

/// From here on the t and F distributions are the normal and the chi-squared one to nine digits.
const MANY: f64 = 1e8;

fn fail(rc: i32, text: impl Into<String>) -> SessionError {
    SessionError::runtime(rc, text)
}

fn absent(what: impl Into<String>) -> SessionError {
    SessionError::not_implemented(what)
}

/// `_#_name`, the variable of the wide style with an imputation of `name`.
fn copy_name(m: usize, name: &str) -> String {
    format!("_{m}_{name}")
}

fn numbers(data: &StataDataset, name: &str) -> Outcome<Vec<Option<usize>>> {
    let var = data.variable(name);
    let var = var.filter(|var| !var.storage_type().is_string());
    let var = var.ok_or_else(|| fail(459, format!("mi variable {name} not found")))?;
    let whole = |value| match value {
        Some(StataNum::Finite(x)) if x >= 0.0 && x.fract() == 0.0 => Some(x as usize),
        _ => None,
    };
    let values = (0..data.n_obs()).map(|row| whole(var.data().get_num(row)));
    Ok(values.collect())
}

/// `values` as Stata stores counters: in the smallest type.
pub(crate) fn counter(values: &[usize]) -> ColumnData {
    let kind = match values.iter().max() {
        Some(101..=32_740) => StataStorageType::Int,
        Some(32_741..) => StataStorageType::Long,
        _ => StataStorageType::Byte,
    };
    column(kind, values)
}

fn column(kind: StataStorageType, values: &[usize]) -> ColumnData {
    let values: Vec<f64> = values.iter().map(|v| *v as f64).collect();
    super::rolling::f64_to_column(kind, &values)
}

/// What `mi set` and `mi register` say about the data.
#[derive(Default)]
struct Mi {
    style: String,
    /// The number of imputations.
    count: usize,
    lists: [Vec<String>; 3],
    /// For the long styles, the row of each observation in m = 0 and in each imputation.
    rows: Vec<Vec<usize>>,
    /// The variables that only `mi` needs.
    own: Vec<String>,
    /// `mi passive` runs, which reads variables that are not registered from m = 0.
    passive: bool,
}

impl Mi {
    fn new(style: &str) -> Self {
        Self {
            style: style.to_string(),
            ..Self::default()
        }
    }

    /// The variables are in no list any more.
    fn forget(&mut self, names: &[String]) {
        for list in &mut self.lists {
            list.retain(|name| !names.contains(name));
        }
    }

    fn of(data: &StataDataset) -> Outcome<Self> {
        let text = |name: &str| data.characteristic("_dta", name).unwrap_or_default();
        let style = text("_mi_style").to_string();
        match &*style {
            "wide" | "mlong" | "flong" => {}
            "" => return Err(fail(119, "data not mi set")),
            _ => return Err(absent(format!("mi with {style} data"))),
        }
        let count = text("_mi_M").parse().unwrap_or(0);
        let named = LISTS.map(|list| text(list).split_whitespace().map(String::from));
        let named = named.map(Iterator::collect::<Vec<_>>);
        let mut own = SYSTEM.map(String::from).to_vec();
        let mut rows = Vec::new();
        if style == "wide" {
            let varying = || named[..2].iter().flatten();
            let copies = |m| varying().map(move |name| copy_name(m, name));
            own.extend((1..=count).flat_map(copies));
        } else {
            let (m, id) = (numbers(data, "_mi_m")?, numbers(data, "_mi_id")?);
            let mut base: Vec<usize> = (0..m.len()).filter(|row| m[*row] == Some(0)).collect();
            base.sort_by_key(|row| id[*row]);
            let places = base.iter().enumerate().map(|(at, row)| (id[*row], at));
            let places: HashMap<_, _> = places.collect();
            if places.len() < base.len() || places.contains_key(&None) {
                return Err(fail(459, "_mi_id does not identify the observations"));
            }
            rows = vec![base; count + 1];
            for (row, m) in m.iter().enumerate() {
                if let (Some(m @ 1..), Some(at)) = (m, places.get(&id[row]))
                    && *m <= count
                {
                    rows[*m][*at] = row;
                }
            }
        }
        let lists = named.map(|mut list| {
            list.retain(|name| data.variable(name).is_some());
            list
        });
        Ok(Self {
            count,
            lists,
            rows,
            own,
            ..Self::new(&style)
        })
    }

    fn wide(&self) -> bool {
        self.style == "wide"
    }

    /// The variables that have values of their own in the imputations.
    fn varying(&self) -> impl Iterator<Item = &String> {
        self.lists[..2].iter().flatten()
    }

    /// The names of the copies, by imputation, in the order of the variables of `base`.
    fn copies(&self, base: &StataDataset) -> Vec<String> {
        let mut own = names(base);
        own.retain(|name| self.varying().any(|other| other == name));
        let copies = |m| own.iter().map(move |name| copy_name(m, name));
        (1..=self.count).flat_map(copies).collect()
    }

    /// The data of imputation `m`, or of m = 0, as they are without `mi`.
    fn set(&self, data: &StataDataset, m: usize) -> Outcome<StataDataset> {
        let rows = self.rows.get(m).map(|rows| data.select_rows(rows));
        self.without_mi(data, rows.transpose()?, m)
    }

    /// [`Self::set`] for data that one command reads. The columns are copied then.
    fn set_to_read(&self, data: &StataDataset, m: usize) -> Outcome<StataDataset> {
        let rows = self.rows.get(m).cloned();
        let rows = rows.map(|rows| data.select_rows_when_read(rows));
        self.without_mi(data, rows.transpose()?, m)
    }

    /// `rows`: those of imputation `m`; `None`: the data are wide.
    fn without_mi(
        &self,
        data: &StataDataset,
        rows: Option<StataDataset>,
        m: usize,
    ) -> Outcome<StataDataset> {
        let mut out = rows.unwrap_or_else(|| data.clone());
        self.take_copies(data, &mut out, m)?;
        let here = self.own.iter().filter(|name| out.variable(name).is_some());
        let here: Vec<String> = here.cloned().collect();
        if here.len() == out.variables().len() {
            // The observations stay without a variable.
            let mut bare = StataDataset::with_obs(out.n_obs());
            bare.set_dataset_label(out.dataset_label().map(String::from));
            bare.value_labels_mut().clone_from(out.value_labels());
            bare.characteristics_mut().clone_from(out.characteristics());
            out = bare;
        } else {
            out.remove_variables(&here)?;
        }
        out.characteristics_mut()
            .retain(|(target, name), _| target != "_dta" || !name.starts_with("_mi_"));
        Ok(out)
    }

    /// Gives the variables of `out` the values that they have in imputation `m` of wide data.
    fn take_copies(&self, data: &StataDataset, out: &mut StataDataset, m: usize) -> Outcome {
        for name in self.varying().filter(|_| self.wide() && m > 0) {
            let copy = data.variable(&copy_name(m, name));
            if let Some(copy) = copy.filter(|_| out.variable(name).is_some()) {
                out.replace_variable_shared(name, copy.data_arc())?;
            }
        }
        Ok(())
    }

    /// The data of m = 0 and of each imputation, as [`Self::set`] gives them.
    fn sets(&self, data: &StataDataset) -> Outcome<Vec<StataDataset>> {
        let mut sets = vec![self.set(data, 0)?];
        for m in 1..=self.count {
            sets.push(if self.wide() {
                // Without the copies of all imputations, which m = 0 has left out already.
                let mut out = sets[0].clone();
                self.take_copies(data, &mut out, m)?;
                out
            } else {
                self.set(data, m)?
            });
        }
        Ok(sets)
    }

    /// Give `data` in a long style the marks and the new variables that a command gave to `base`,
    /// its m = 0. Those of an old `stset` go, and rows without an observation in m = 0.
    fn mark(&self, data: &mut StataDataset, base: &StataDataset, word: &str) -> Outcome {
        let mut places = vec![None; data.n_obs()];
        for (place, row) in self.rows.iter().flat_map(|rows| rows.iter().enumerate()) {
            places[*row] = Some(place);
        }
        data.retain_rows(&places.iter().map(Option::is_some).collect::<Vec<_>>())?;
        let places: Vec<usize> = places.into_iter().flatten().collect();
        let ids: Vec<usize> = places.iter().map(|place| place + 1).collect();
        let keys = data.sort_keys().to_vec();
        data.replace_variable_data("_mi_id", counter(&ids))?;
        data.set_sort_keys(keys);
        let mut old = names(data);
        old.retain(|name| word == "stset" && STSET.contains(&&**name));
        data.remove_variables(&old)?;
        for var in base.select_rows(&places)?.variables() {
            if data.variable(&var.name).is_none() {
                data.add_variable(var.clone())?;
            }
        }
        let marks = data.characteristics_mut();
        marks.retain(|(target, name), _| target != "_dta" || name.starts_with("_mi_"));
        marks.extend(base.characteristics().clone());
        data.set_characteristic("_dta", "_mi_N", base.n_obs().to_string());
        Ok(())
    }

    /// Which observations have a `.` in an imputed variable. Those with `.a` stay as they are.
    fn incomplete(&self, base: &StataDataset) -> Vec<bool> {
        let vars = self.lists[0].iter().filter_map(|name| base.variable(name));
        let mut found = vec![false; base.n_obs()];
        for var in vars {
            let own = found.iter_mut().zip(dots(var.data()));
            own.for_each(|(found, is_dot)| *found |= is_dot);
        }
        found
    }

    /// The variables in their order. `_mi_miss` is made anew, at the end and without its label, if it
    /// does not agree with `base`, the data of m = 0.
    fn refresh(&self, session: &mut StataSession, base: &StataDataset) -> Outcome<Vec<String>> {
        let data = session.dataset_mut();
        let old = numbers(data, "_mi_miss")?;
        let row = |at: usize| self.rows.first().map_or(at, |rows| rows[at]);
        let new = self.incomplete(base).into_iter().map(usize::from);
        let mut order = names(data);
        if new.enumerate().any(|(at, miss)| old[row(at)] != Some(miss)) {
            renew(data, &mut order, "_mi_miss")?;
        }
        Ok(order)
    }

    /// Make `sets`, which have the same observations, the data of the session. `order` names the
    /// variables; those that it does not name go to the end. The long styles are `sorted`, or keep the
    /// mark that they have.
    fn write(
        &self,
        session: &mut StataSession,
        mut sets: Vec<StataDataset>,
        order: &[String],
        sorted: bool,
    ) -> Outcome {
        let base_only = self.wide() || self.style == "mlong" && self.passive;
        let was_wide = session.dataset().characteristic("_dta", "_mi_style") == Some("wide");
        let base = sets.remove(0);
        let n = base.n_obs();
        let incomplete = self.incomplete(&base);
        // The values of a variable in each imputation, or none if they are those of m = 0.
        let values = |name: &String| -> Outcome<Option<Vec<Arc<ColumnData>>>> {
            let listed = self.lists.iter().position(|list| list.contains(name));
            if listed == Some(2) || listed.is_none() && base_only || sets.is_empty() {
                return Ok(None);
            }
            let Some(first) = base.variable(name) else {
                return Ok(None);
            };
            let dots = dots(first.data());
            let own = |row: &usize| match listed {
                Some(0) => incomplete[*row] && dots[*row],
                Some(_) => incomplete[*row] || self.wide() && self.passive,
                None => true,
            };
            let own: Vec<usize> = (0..n).filter(own).collect();
            let column = |set: &StataDataset| {
                let new = set.variable(name).unwrap_or(first);
                let same = first.held_data().zip(new.held_data());
                match same.filter(|(old, new)| Arc::ptr_eq(old, new)) {
                    Some((old, _)) => Ok(Arc::clone(old)),
                    None => with_cells(first.data(), new.data(), &own).map(Arc::new),
                }
            };
            let columns: Result<Vec<_>, _> = sets.iter().map(column).collect();
            columns.map(Some)
        };
        let mut out;
        let byte = |miss: &bool| PackedByte::finite(i8::from(*miss));
        let mut miss: Vec<_> = incomplete.iter().map(byte).collect();
        let marker = |miss: Vec<PackedByte>| {
            StataVariable::new("_mi_miss", ColumnData::Byte(miss.into_iter().collect()))
        };
        if self.wide() {
            out = base.clone();
            out.add_variable(marker(miss))?;
            for name in self.varying() {
                for (m, data) in values(name)?.unwrap_or_default().into_iter().enumerate() {
                    let mut copy = StataVariable::with_arc(copy_name(m + 1, name), data);
                    if let Some(var) = base.variable(name) {
                        // Copies that `mi set` or `mi register` make have no label.
                        let old = session.dataset().variable(&copy.name);
                        let ran = !self.rows.is_empty() && (!self.passive || old.is_none());
                        let from = if ran || !was_wide { Some(var) } else { old };
                        copy.label = from.and_then(|from| from.label.clone());
                        copy.display_format.clone_from(&var.display_format);
                        copy.value_label_name.clone_from(&var.value_label_name);
                    }
                    // The cells are those of variables.
                    out.add_variable_unchecked_valid(copy)?;
                }
            }
        } else {
            let all = self.style == "flong";
            let used: Vec<usize> = (0..n).filter(|row| all || incomplete[*row]).collect();
            let mut rows: Vec<usize> = (0..n).collect();
            let mut m = vec![0; n];
            for set in 1..=self.count {
                rows.extend(&used);
                m.resize(rows.len(), set);
            }
            out = base.select_rows(&rows)?;
            let some: Vec<_> = used.iter().map(|row| Some(*row)).collect();
            for name in &names(&base) {
                let Some((first, columns)) = base.variable(name).zip(values(name)?) else {
                    continue;
                };
                let own: Vec<_> = columns.iter().map(|c| gather_column(c, &some)).collect();
                let parts: Vec<_> = std::iter::once(first.data()).chain(&own).collect();
                out.replace_variable_data(name, joined(&parts)?)?;
            }
            miss.resize(rows.len(), PackedByte::MISSING_DOT);
            out.add_variable(marker(miss))?;
            let ids: Vec<usize> = rows.iter().map(|row| row + 1).collect();
            let number = column(StataStorageType::Int, &m);
            out.add_variable(StataVariable::new("_mi_m", number))?;
            out.add_variable(StataVariable::new("_mi_id", counter(&ids)))?;
            // The old rows keep their order, as far as the new values agree with the sort mark.
            let mut keys = SYSTEM.map(String::from).to_vec().split_off(1);
            let mut places: Vec<usize> = (0..rows.len()).collect();
            if !sorted {
                keys = session.dataset().sort_keys().to_vec();
                let old = |new: usize| self.rows.get(m[new])?.get(rows[new]);
                places.sort_by_key(|new| old(*new).map_or(usize::MAX, |old| *old));
            }
            out = out.select_rows(&places)?;
            let by = keys.iter().filter_map(|key| out.variable_index(key));
            let by: Vec<usize> = by.collect();
            if let Some(places) = out.sort_order_for_keys(&by, 0, rows.len()) {
                out = out.select_rows(&places)?;
            }
            out.set_sort_keys(keys);
        }
        for name in SYSTEM {
            let old = session.dataset().variable(name);
            if let (Some(old), true) = (old, out.variable(name).is_some()) {
                out.set_variable_label(name, old.label.clone())?;
            }
        }
        let known = |name: &&String| out.variable(name).is_some();
        let mut all: Vec<String> = order.iter().filter(known).cloned().collect();
        let named: HashSet<&String> = order.iter().collect();
        all.extend(names(&out).into_iter().filter(|name| !named.contains(name)));
        out.reorder_variables(&all)?;

        let mut chars = vec![
            ("_mi_marker", "_mi_ds_1".to_string()),
            ("_mi_style", self.style.clone()),
            ("_mi_M", self.count.to_string()),
            ("_mi_update", "0".to_string()),
        ];
        let lists = self.lists.iter().map(|list| list.join(" "));
        chars.extend(LISTS.into_iter().zip(lists));
        let missing = incomplete.iter().filter(|miss| **miss).count();
        chars.extend((!self.wide()).then(|| ("_mi_N", n.to_string())));
        chars.extend((self.style == "mlong").then(|| ("_mi_n", missing.to_string())));
        for (name, value) in chars.into_iter().filter(|(_, value)| !value.is_empty()) {
            out.set_characteristic("_dta", name, value);
        }
        session.set_dataset(out);
        session.dataset_mut().mark_dirty();
        Ok(())
    }
}

fn is_dot(var: &StataVariable, row: usize) -> bool {
    var.data().get_num(row) == Some(StataNum::Missing(StataMissing::Dot))
}

/// [`is_dot`] for all rows.
fn dots(column: &ColumnData) -> Vec<bool> {
    fn of<P: PackedNum>(cells: &[P]) -> Vec<bool> {
        let is_dot = |cell: &P| cell.missing_tag() == Some(StataMissing::Dot);
        cells.iter().map(is_dot).collect()
    }
    match column {
        ColumnData::Byte(cells) => of(cells),
        ColumnData::Int(cells) => of(cells),
        ColumnData::Long(cells) => of(cells),
        ColumnData::Float(cells) => of(cells),
        ColumnData::Double(cells) => of(cells),
        ColumnData::Str(_) | ColumnData::StrL(_) => vec![false; column.len()],
    }
}

fn names(data: &StataDataset) -> Vec<String> {
    data.variables().iter().map(|v| v.name.clone()).collect()
}

fn renew(data: &mut StataDataset, order: &mut Vec<String>, name: &str) -> Outcome {
    order.retain(|other| other != name);
    order.push(name.to_string());
    data.set_variable_label(name, None)?;
    Ok(())
}

/// The columns one below the other, in a type that holds them all.
fn joined(parts: &[&ColumnData]) -> Outcome<ColumnData> {
    let mut types = parts.iter().map(|part| part.storage_type());
    let first = types.next().unwrap_or(StataStorageType::Byte);
    let kind = types.try_fold(first, promote_storage_types);
    let kind = kind.ok_or_else(|| fail(109, "type mismatch"))?;
    let counts: Vec<usize> = parts.iter().map(|part| part.len()).collect();
    let parts: Vec<_> = parts.iter().map(|part| Some(*part)).collect();
    concat_cast_columns(&parts, &counts, kind)
}

/// `old` with the cells of `new` in these `rows`, which rise, in a type that holds both.
fn with_cells(old: &ColumnData, new: &ColumnData, rows: &[usize]) -> Outcome<ColumnData> {
    fn put<P: PackedNum>(old: &PackedCol<P>, new: &PackedCol<P>, rows: &[usize]) -> PackedCol<P> {
        if rows.len() == old.len() {
            return new.clone();
        }
        let mut cells = old.to_vec();
        rows.iter().for_each(|row| cells[*row] = new[*row]);
        PackedCol::from_vec_with_hint(cells, None)
    }
    Ok(match (old, new) {
        (ColumnData::Byte(old), ColumnData::Byte(new)) => ColumnData::Byte(put(old, new, rows)),
        (ColumnData::Int(old), ColumnData::Int(new)) => ColumnData::Int(put(old, new, rows)),
        (ColumnData::Long(old), ColumnData::Long(new)) => ColumnData::Long(put(old, new, rows)),
        (ColumnData::Float(old), ColumnData::Float(new)) => ColumnData::Float(put(old, new, rows)),
        (ColumnData::Double(old), ColumnData::Double(new)) => {
            ColumnData::Double(put(old, new, rows))
        }
        _ => {
            let mut places: Vec<_> = (0..old.len()).map(Some).collect();
            rows.iter()
                .for_each(|row| places[*row] = Some(old.len() + row));
            gather_column(&joined(&[old, new])?, &places)
        }
    })
}

/// `mi subcommand ...`.
pub fn exec_mi(session: &mut StataSession, rest: &str, run: &Repeat<'_>) -> Outcome {
    let rest = rest.trim();
    let end = rest.find(|c: char| !c.is_alphanumeric() && c != '_');
    let (word, args) = rest.split_at(end.unwrap_or(rest.len()));
    let args = args.trim();
    let is = |full: &str, least| word.len() >= least && full.starts_with(word);
    let dirty = session.dataset().is_dirty();
    let shape = |session: &StataSession| {
        let data = session.dataset();
        let style = data.characteristic("_dta", "_mi_style").map(String::from);
        (style, data.variables().len(), data.n_obs())
    };
    let old = shape(session);
    match word {
        "" => Err(fail(198, "subcommand required")),
        "set" => set(session, args),
        "import" => import(session, args),
        "convert" => convert(session, args),
        "extract" => extract(session, args),
        "xeq" => execute(session, args, run, false),
        "update" => unregister(session, &[], false),
        // They mark the data, the same way in all imputations.
        "tsset" | "xtset" | "svyset" | "stset" => {
            let marked = mark(session, word, rest, args, run);
            if marked.is_err() {
                session.r_returns_mut().clear();
            }
            marked
        }
        _ if is("passive", 3) => {
            session.with_own_dates(|session| execute(session, args, run, true))
        }
        _ if is("register", 3) => register(session, args),
        _ if is("unregister", 5) => {
            let names = listed(session.dataset(), args)?;
            unregister(session, &names, false)
        }
        _ if is("estimate", 3) => estimate(session, args, run),
        _ if is("impute", 3) => {
            session.with_own_dates(|session| impute::impute(session, args, run))
        }
        _ if is("query", 1) || is("describe", 1) => describe(session, is("query", 1)),
        _ => Err(absent(format!("mi {word}"))),
    }?;
    // Most of them do not count as a change of the data.
    let new = shape(session);
    let changes = ["xeq", "extract", "import"].contains(&word) || is("impute", 3);
    let changes = changes || new.0.as_deref() != Some("wide") && ["set", "stset"].contains(&word);
    // `esample()` makes a variable, and the update may change the observations.
    let changes =
        changes || is("estimate", 3) && new.1 != old.1 || new.0 == old.0 && new.2 != old.2;
    if !(dirty || changes || is("passive", 3)) {
        session.dataset_mut().mark_clean();
    }
    Ok(())
}

/// `mi tsset`, `mi xtset`, `mi svyset` and `mi stset`: the command runs on m = 0 and marks all.
fn mark(
    session: &mut StataSession,
    word: &str,
    rest: &str,
    args: &str,
    run: &Repeat<'_>,
) -> Outcome {
    let data = session.dataset().clone();
    let mi = Mi::of(&data)?;
    let (main, options) = split_options(args);
    let (names, weight) = extract_raw_weight_clause(main);
    let (main, _, _) = extract_if_in(&names)?;
    let condition = &names.trim()[main.len()..];
    let weight = weight.unwrap_or_default();
    let pattern = |text: &str| text.contains(['*', '?', '~']);
    let imputed = |name: &str| {
        let names = resolve_varlist(&data, name, false).unwrap_or_default();
        mi.varying().any(|name| names.contains(name))
    };
    if word == "svyset" && pattern(&main) {
        let refused = run_on(session, run, data, &format!("svyset {main}")).err();
        let refused = refused.filter(|error| error.rc() == 111);
        let refused =
            refused.unwrap_or_else(|| fail(198, "the PSU must be the name of a variable"));
        return Err(refused);
    }
    let mut names = main.split_whitespace();
    if names.any(|name| pattern(name) && imputed(name)) {
        return Err(fail(459, VARYING));
    }
    // Where Stata reads a variable, the one that a pattern finds takes its place. Elsewhere `inc*2`
    // is a product. A short name stays, and so does a pattern that finds a variable with the name of
    // a word of the commands: `_n`, `min`, `failure` and `time` have a meaning of their own.
    let changed = Cell::new(false);
    let one = |word: &str| {
        let name = word.trim_matches([' ', '(', ')']);
        let mixed = name.contains('~') && name.contains(['*', '?']);
        if !pattern(name) || mixed || name.contains([' ', '(', ')']) {
            return word.to_string();
        }
        let found = resolve_varlist(&data, &name.replace('~', "*"), false);
        match &found.unwrap_or_default()[..] {
            [full] if !["min", "failure", "time", "t"].contains(&&**full) => {
                changed.set(true);
                word.replacen(name, full, 1)
            }
            _ => word.to_string(),
        }
    };
    let main = main.split_whitespace().map(one).collect::<Vec<_>>();
    let main = main.join(" ");
    let parts = weight.strip_suffix(']').and_then(|w| w.split_once('='));
    let mut weight = weight.clone();
    if let Some((kind, of)) = parts
        && let Some(name) = weight_variable(session, of)?
    {
        changed.set(true);
        weight = format!("{kind}={name}]");
    }
    let options = parse_options(options)?.into_iter().map(|option| {
        let name = option.raw_name;
        let Some(arg) = option.raw_arg else {
            return name;
        };
        let of_variable = "id failure strata fpc psu enter exit origin time0";
        let (var, values) = arg.split_at(arg.find('=').unwrap_or(arg.len()));
        match of_variable.split(' ').any(|full| full.starts_with(&*name)) {
            true => format!("{name}({}{values})", one(var)),
            false => format!("{name}({arg})"),
        }
    });
    let options = options.collect::<Vec<_>>().join(" ");
    let text = format!("quietly {word} {main} {weight}, {options}");
    // Two variables in the place of each imputed or passive one make its names ambiguous.
    let mut trial = data.clone();
    trial.remove_variables(&mi.varying().cloned().collect::<Vec<_>>())?;
    for var in mi.varying().filter_map(|name| data.variable(name)) {
        for end in ["__mi_1", "__mi_2"] {
            let mut copy = var.clone();
            copy.name += end;
            trial.add_variable(copy)?;
        }
    }
    let of_names = |error: &SessionError| [103, 111].contains(&error.rc());
    let trial = run_on(session, run, trial, &text).err();
    if trial.is_some_and(|error| of_names(&error)) {
        let error = run_on(session, run, data, &text).err().filter(of_names);
        return Err(error.unwrap_or_else(|| fail(459, VARYING)));
    }
    // With another name only what the trial saw.
    let text = match changed.get() {
        true => format!("{word} {main} {condition} {weight}, {options}"),
        false => rest.to_string(),
    };
    let mut out = data;
    if mi.wide() {
        out = run_on(session, run, out, &text)?;
    } else {
        let base = run_on(session, run, numbered(mi.set(&out, 0)?, "_mi_id")?, &text)?;
        mi.mark(&mut out, &base, word)?;
    }
    if word == "stset" {
        let mut list = mi.lists[2].clone();
        list.retain(|name| !mi.wide() || !STSET.contains(&&**name));
        if mi.wide() || list.is_empty() {
            list.extend(STSET.map(String::from));
            list.retain(|name| out.variable(name).is_some());
        }
        out.set_characteristic("_dta", LISTS[2], list.join(" "));
    }
    session.set_dataset(out);
    Ok(())
}

/// `data` with the numbers of the observations in the new variable `name`.
fn numbered(mut data: StataDataset, name: &str) -> Outcome<StataDataset> {
    let ids: Vec<usize> = (1..=data.n_obs()).collect();
    data.add_variable(StataVariable::new(name, counter(&ids)))?;
    Ok(data)
}

/// The commands of `mi xeq`, with a `;` between them.
fn pieces(mut text: &str) -> Vec<&str> {
    let mut all = Vec::new();
    while let Some(end) = find_top_level(text, ';') {
        all.push(text[..end].trim());
        text = &text[end + 1..];
    }
    all.push(text.trim());
    all.retain(|command| !command.is_empty());
    all
}

/// The variables in `list`, which must name one. Those named twice are there twice.
fn listed(data: &StataDataset, list: &str) -> Outcome<Vec<String>> {
    if list.trim().is_empty() {
        return Err(fail(100, "varlist required"));
    }
    resolve_varlist_repeats(data, list)
}

/// The data that `command` makes of `data`. Those of the session stay.
fn run_on(
    session: &mut StataSession,
    run: &Repeat<'_>,
    data: StataDataset,
    command: &str,
) -> Outcome<StataDataset> {
    let own = session.dataset().clone();
    session.set_dataset(data);
    let result = run(session, command);
    let out = session.dataset().clone();
    session.set_dataset(own);
    result.map(|()| out)
}

/// `mi set style`, `mi set M = #`, `mi set M += #`, `mi set M -= #`.
fn set(session: &mut StataSession, args: &str) -> Outcome {
    if args.is_empty() {
        return describe(session, true);
    }
    if let Some(change) = args.strip_prefix('M') {
        let mut mi = Mi::of(session.dataset())?;
        let old = mi.count;
        let parts = change.split_once('=');
        let (sign, number) = parts.ok_or_else(|| fail(198, "= expected"))?;
        let number = number.trim().parse::<i64>().ok();
        let new = match sign.trim_start() {
            "" => number,
            "+" if sign != "+" => number.map(|number| number.saturating_add(old as i64)),
            "-" if sign != "-" => number.map(|number| (old as i64).saturating_sub(number)),
            _ => None,
        };
        let new = new
            .filter(|new| (0..=1000).contains(new))
            .map(|new| new as usize);
        let new = new.ok_or_else(|| fail(198, "M must be between 0 and 1000"))?;
        let data = session.dataset();
        let mut sets = mi.sets(data)?;
        sets.resize(new + 1, sets[0].clone());
        let mut order = mi.refresh(session, &sets[0])?;
        if mi.style == "flong" && new > old {
            renew(session.dataset_mut(), &mut order, "_mi_m")?;
        }
        mi.count = new;
        return mi.write(session, sets, &order, false);
    }
    let mut styles = ["wide", "mlong", "flong"].into_iter();
    let short = |style: &&str| style.starts_with(args) && (args.len() > 1 || args == "w");
    let style = styles.find(short);
    let style = style.ok_or_else(|| match args.split_whitespace().next() {
        Some("flongsep" | "m") => absent(format!("mi set {args}")),
        _ => fail(198, format!("mi set {args} invalid")),
    })?;
    let data = session.dataset();
    match data.characteristic("_dta", "_mi_style") {
        Some(old) if old == style => return Ok(()),
        Some(_) => return Err(fail(459, "data already mi set")),
        None if data.n_obs() == 0 => return Err(fail(2000, "no observations")),
        None => {}
    }

    let mi = Mi::new(style);
    let mut order = names(data);
    order.extend(SYSTEM.map(String::from));
    let sets = vec![data.clone()];
    mi.write(session, sets, &order, false)?;
    let data = session.dataset_mut();
    for (name, label) in SYSTEM.iter().zip(LABELS.split('|')) {
        if data.variable(name).is_some() {
            data.set_variable_label(name, Some(label.to_string()))?;
        }
    }
    Ok(())
}

fn register(session: &mut StataSession, args: &str) -> Outcome {
    let mut mi = Mi::of(session.dataset())?;
    let (kind, list) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
    let named = |full: &&str| kind.len() >= 3 && full.starts_with(kind);
    let kind = ["imputed", "passive", "regular"].iter().position(named);
    let kind = kind.ok_or_else(|| fail(198, "imputed, passive or regular expected"))?;
    let data = session.dataset();
    let names = listed(data, list)?;
    if names.iter().collect::<HashSet<_>>().len() < names.len() {
        return Err(fail(198, "variables may be named only once"));
    }
    if names.iter().any(|name| mi.own.contains(name)) {
        return Err(fail(198, "variables of mi may not be registered"));
    }
    let text = |name: &String| {
        data.variable(name)
            .is_some_and(|v| v.storage_type().is_string())
    };
    if kind < 2 && names.iter().any(text) {
        return Err(fail(109, "string variables can only be regular"));
    }
    // Regular variables stay regular, only passive ones may change.
    let taken = [&mi.lists[0], &mi.lists[2], &mi.lists[1]];
    let taken = [&taken[..2], &taken[1..], &taken[..1]][kind];
    let known = |name: &String| taken.iter().any(|list| list.contains(name));
    if names.iter().any(known) {
        return Err(fail(110, "variable already registered"));
    }
    let sets = mi.sets(data)?;
    if kind < 2 {
        mi.forget(&names);
    }
    mi.lists[kind].retain(|name| !names.contains(name));
    mi.lists[kind].extend(names);
    if kind == 0 {
        let incomplete = mi.incomplete(&sets[0]).iter().filter(|miss| **miss).count();
        session.write_output_line(&format!("({incomplete} m=0 obs now marked as incomplete)"));
    }
    let order = match mi.wide() && kind == 0 {
        true => self::names(session.dataset()),
        false => mi.refresh(session, &sets[0])?,
    };
    mi.write(session, sets, &order, false)
}

/// Without `names` only the update that some commands do before they run.
fn unregister(session: &mut StataSession, names: &[String], passive: bool) -> Outcome {
    let (dirty, rows) = (session.dataset().is_dirty(), session.dataset().n_obs());
    let mut mi = Mi::of(session.dataset())?;
    mi.passive = passive;
    let sets = mi.sets(session.dataset())?;
    mi.forget(names);
    let order = mi.refresh(session, &sets[0])?;
    mi.write(session, sets, &order, false)?;
    if !dirty && session.dataset().n_obs() == rows {
        session.dataset_mut().mark_clean();
    }
    Ok(())
}

/// The only option `clear`, which data with unsaved changes need.
fn cleared(session: &StataSession, options: &str) -> Outcome {
    match options.trim() {
        "" if session.dataset().is_dirty() => Err(fail(4, "no; data have changed since saved")),
        "" | "clear" => Ok(()),
        other => Err(absent(format!("mi option {other}"))),
    }
}

fn convert(session: &mut StataSession, args: &str) -> Outcome {
    let (style, options) = split_options(args);
    let mut mi = Mi::of(session.dataset())?;
    let style = style.trim();
    if !["wide", "mlong", "flong"].contains(&style) {
        return Err(absent(format!("mi convert {style}")));
    }
    if style == mi.style {
        return Ok(());
    }
    cleared(session, options)?;
    let sets = mi.sets(session.dataset())?;
    let mut order = mi.refresh(session, &sets[0])?;
    let was_wide = mi.wide();
    mi.style = style.to_string();
    if mi.wide() {
        order.retain(|name| !SYSTEM[1..].contains(&&**name));
        order.extend(mi.copies(&sets[0]));
    } else if was_wide {
        order.extend(SYSTEM[1..].iter().map(|name| name.to_string()));
    }
    mi.write(session, sets, &order, true)
}

fn extract(session: &mut StataSession, args: &str) -> Outcome {
    let (m, options) = split_options(args);
    let mi = Mi::of(session.dataset())?;
    cleared(session, options)?;
    let m = m.trim().parse::<usize>().ok().filter(|m| *m <= mi.count);
    let m = m.ok_or_else(|| fail(198, "imputation number invalid"))?;
    let mut out = mi.set(session.dataset(), m)?;
    if out.variables().is_empty() {
        let mut empty = StataDataset::new();
        empty.value_labels_mut().clone_from(out.value_labels());
        session.set_dataset(empty);
        session.dataset_mut().mark_clean();
        return Ok(());
    }
    if mi.style == "mlong" && m > 0 {
        // The complete observations come first.
        let incomplete = mi.incomplete(&mi.set(session.dataset(), 0)?);
        let mut rows: Vec<usize> = (0..out.n_obs()).collect();
        rows.sort_by_key(|row| incomplete[*row]);
        out = out.select_rows(&rows)?;
    }
    session.set_dataset(out);
    session.dataset_mut().mark_dirty();
    Ok(())
}

fn describe(session: &mut StataSession, query: bool) -> Outcome {
    let mi = match Mi::of(session.dataset()) {
        Err(error) if error.rc() == 119 && query => Mi::new(""),
        mi => mi?,
    };
    let base = mi.set(session.dataset(), 0)?;
    let missing = mi.incomplete(&base).iter().filter(|miss| **miss).count();
    session.write_output_line(&match &*mi.style {
        "" => "(data not mi set)".to_string(),
        style => format!("data mi set {style}, M = {}", mi.count),
    });
    let r = session.r_returns_mut();
    r.clear();
    let mut results = vec![("update", 0), ("M", mi.count)];
    if !query {
        let n = base.n_obs();
        results.extend([("N", n), ("N_incomplete", missing)]);
        results.push(("N_complete", n - missing));
        for (name, list) in ["ivars", "pvars", "rvars"].iter().zip(&mi.lists) {
            r.set_macro(*name, list.join(" "));
        }
    }
    for (name, value) in results {
        r.set_scalar(name, StataScalar::from_f64(value as f64));
    }
    if !mi.style.is_empty() {
        r.set_macro("style", mi.style);
    }
    Ok(())
}

/// `mi import flong`.
fn import(session: &mut StataSession, args: &str) -> Outcome {
    let (style, options) = split_options(args);
    if style.trim() != "flong" {
        return Err(absent(format!("mi import {}", style.trim())));
    }
    let data = session.dataset();
    if data.characteristic("_dta", "_mi_style").is_some() {
        return Err(fail(459, "data already mi set"));
    }
    // The texts of imputed(), passive(), m() and id().
    let (mut given, mut clear) = ([""; 4], "");
    let parsed = parse_options(options)?;
    for option in &parsed {
        let text = option.arg.as_deref().unwrap_or_default();
        match (&*option.raw_name, option.arg.is_some()) {
            ("m", true) => given[2] = text,
            ("id", true) => given[3] = text,
            ("clear", false) => clear = "clear",
            (name, true) if name.len() >= 3 && "imputed".starts_with(name) => given[0] = text,
            (name, true) if name.len() >= 3 && "passive".starts_with(name) => given[1] = text,
            (name, _) => return Err(fail(198, format!("option {name} not allowed"))),
        }
    }
    cleared(session, clear)?;
    let list = |at: usize| match given[at] {
        "" => Ok(Vec::new()),
        text => resolve_varlist(data, text, false),
    };
    let mut mi = Mi::new("flong");
    mi.lists = [list(0)?, list(1)?, Vec::new()];
    let (mut keys, id) = (list(2)?, list(3)?);
    if keys.len() != 1 {
        return Err(fail(198, "m() must be one variable"));
    }
    keys.extend(id.iter().cloned());
    let places = keys.iter().filter_map(|name| data.variable_index(name));
    let places: Vec<usize> = places.collect();
    let mut sets = Vec::new();
    let all: Vec<usize> = (0..data.n_obs()).collect();
    for rows in data.group_rows_sorted(&places[..1], &all).iter() {
        let groups = data.group_rows_sorted(&places[1..], rows);
        let rows: Vec<usize> = groups.iter().flatten().copied().collect();
        if groups.len() < rows.len() {
            return Err(fail(459, "id() does not identify the observations"));
        }
        sets.push(data.select_rows(&rows)?);
    }
    let same = |set: &StataDataset| {
        id.iter().all(|name| {
            let [a, b] = [set, &sets[0]].map(|set| set.variable(name).map(|v| v.data()));
            a == b
        })
    };
    if sets.is_empty() || !sets.iter().all(same) {
        return Err(absent("mi import with different observations"));
    }
    mi.count = sets.len() - 1;
    let mut order = names(&sets[0]);
    order.extend(["_mi_m", "_mi_id", "_mi_miss"].map(String::from));
    mi.write(session, sets, &order, true)
}

/// `mi xeq [numlist]: command [; command ...]` and `mi passive: command`.
fn execute(session: &mut StataSession, args: &str, run: &Repeat<'_>, passive: bool) -> Outcome {
    let mut mi = Mi::of(session.dataset())?;
    let colon = find_top_level(args, ':').ok_or_else(|| fail(198, "command required"))?;
    let (list, mut command) = (args[..colon].trim(), Cow::from(args[colon + 1..].trim()));
    let mut chosen: Vec<usize> = (0..=mi.count).collect();
    // Only flong has `_mi_id` for `mi passive`.
    let own_id = !passive || mi.style == "flong";
    let id_name = if own_id { "_mi_id" } else { "__mi_row" };
    let mut made = None;
    if passive {
        // `by` may stand in front of the command, and sorts here.
        let sorts = command.starts_with("bys");
        let by = command.strip_prefix("by ").map(|by| format!("bysort {by}"));
        command = by.map_or(command, Cow::Owned);
        let own = find_top_level(&command, ':').map_or(0, |colon| colon + 1);
        let (body, _) = split_options(&command[own..]);
        let left = body.split('=').next().unwrap_or_default();
        let words: Vec<&str> = left.split_whitespace().collect();
        let [verb, name] = [0, 1].map(|at| words.get(at).copied().unwrap_or_default());
        if verb == "replace" {
            let names = resolve_varlist(session.dataset(), name, false).unwrap_or_default();
            if name.contains('*') || names.len() != 1 || !mi.lists[1].contains(&names[0]) {
                return Err(fail(111, format!("{name} is not a passive variable")));
            }
        }
        let creates = "generate".starts_with(verb) || verb == "egen" || verb == "replace";
        if verb.is_empty() || !creates || sorts || !["", ", nopreserve"].contains(&list) {
            return Err(fail(198, "mi passive: generate, egen or replace expected"));
        }
        if extract_if_in_after_exp(body).is_ok_and(|(_, _, range)| range.is_some()) {
            return Err(fail(101, "in range not allowed"));
        }
        if words.len() == 3 && name.starts_with("str") {
            return Err(fail(
                if name == "strL" { 7 } else { 198 },
                "string type not allowed",
            ));
        }
        // `egen` may make a string, except in flong.
        if verb != "egen" || own_id {
            made = words.last().map(|name| name.to_string());
        }
    } else if !list.is_empty() {
        chosen = numlist(list, mi.count)?;
    }
    let before = session.dataset().clone();
    // `mi passive` in the wide style and `mi xeq` in the long ones run on the data as they are.
    if passive != mi.wide() {
        unregister(session, &[], passive)?;
        mi = Mi::of(session.dataset())?;
    }
    let data = session.dataset().clone();
    let mut changed = data.is_dirty();
    let result = (|| {
        let mut sets = mi.sets(&data)?;
        let commands = pieces(&command);
        for m in chosen {
            session.set_dataset(numbered(std::mem::take(&mut sets[m]), id_name)?);
            session.dataset_mut().mark_clean();
            if !passive {
                session.write_output_line(&format!("\nm={m} data:"));
            }
            for command in &commands {
                session.check_cancelled()?;
                if !passive {
                    session.write_output_line(&format!("-> {command}"));
                }
                run(session, command)?;
            }
            let var = |name: &str| session.dataset().variable(name);
            if var(id_name).is_none() {
                return Err(fail(111, "variable _mi_id not found"));
            }
            let made = made.as_deref().and_then(var);
            if made.is_some_and(|var| var.storage_type().is_string()) {
                return Err(fail(109, "passive variables must be numeric"));
            }
            changed |= session.dataset().is_dirty();
            sets[m] = session.dataset().clone();
        }
        let mut kept: Option<Vec<Option<usize>>> = None;
        for set in &mut sets {
            // Those without a run have all of the observations.
            if set.variable(id_name).is_none() {
                *set = numbered(std::mem::take(set), id_name)?;
            }
            let id = numbers(set, id_name)?;
            let first = kept.get_or_insert_with(|| {
                let mut first = id.clone();
                // Only `mi passive` leaves the data in a new order, except in flong.
                (!passive || mi.style == "flong").then(|| first.sort_unstable());
                first
            });
            let places = id.iter().enumerate().map(|(row, id)| (*id, row));
            let places: HashMap<_, _> = places.collect();
            let rows: Option<Vec<usize>> = first.iter().map(|id| places.get(id).copied()).collect();
            let whole = places.len() == id.len() && !places.contains_key(&None);
            let Some(rows) = rows.filter(|rows| whole || rows.is_empty()) else {
                return Err(absent("mi xeq that changes the observations differently"));
            };
            if *first != id {
                *set = set.select_rows(&rows)?;
            }
            set.remove_variable(id_name)?;
        }
        Ok(sets)
    })();
    let failed = passive && result.is_err();
    session.set_dataset(if failed { before } else { data });
    let mut sets: Vec<StataDataset> = result?;
    let old = mi.set(session.dataset(), 0)?;
    let mut order = mi.refresh(session, &old)?;
    if !passive {
        sets[0].set_sort_keys(Vec::new());
    }
    let mut new = names(&sets[0]);
    new.retain(|name| old.variable(name).is_none());
    mi.passive = passive;
    if passive {
        mi.lists[1].extend(new.clone());
        if let (Some(name), true) = (new.first().cloned(), mi.wide()) {
            new.extend((1..=mi.count).map(|m| copy_name(m, &name)));
        }
    }
    for list in &mut mi.lists {
        list.retain(|name| sets[0].variable(name).is_some());
    }
    order.extend(new);
    if mi.wide() && !passive {
        // The copies go to the end, by imputation.
        let copies = mi.copies(&sets[0]);
        let own: HashSet<&String> = copies.iter().collect();
        order.retain(|name| !own.contains(name));
        order.extend(copies);
    } else if mi.style == "mlong" || mi.style == "flong" && !passive {
        let own = if passive { &SYSTEM[1..] } else { &SYSTEM[1..2] };
        for name in own {
            renew(session.dataset_mut(), &mut order, name)?;
        }
    }
    session.dataset_mut().set_sort_keys(Vec::new());
    mi.rows = vec![Vec::new()];
    mi.write(session, sets, &order, passive && mi.style != "flong")?;
    if !changed {
        session.dataset_mut().mark_clean();
    }
    Ok(())
}

/// Numbers of imputations.
fn numlist(text: &str, count: usize) -> Outcome<Vec<usize>> {
    let inside = |m: f64| m >= 0.0 && m.fract() == 0.0 && m <= count as f64;
    let list = expand_numlist_capped(text, 1001)?;
    match list.iter().all(|m| inside(*m)) {
        true => Ok(list.iter().map(|m| *m as usize).collect()),
        false => Err(fail(125, "imputation number out of range")),
    }
}

/// The options of `mi estimate`.
#[derive(Default)]
struct Options {
    replay: bool,
    level: f64,
    /// The options without an argument, by their full names.
    on: Vec<&'static str>,
    /// How the exponentiated coefficients are called.
    eform: Option<String>,
    /// The option that asked for them, one of [`table::RATIOS`].
    ratio: Option<&'static str>,
    imputations: Option<Vec<usize>>,
    /// The name of the new variable with the estimation samples.
    sample: Option<String>,
}

/// The options without an argument, with the length of the shortest abbreviation.
const SWITCHES: &str = "post/4 cmdok/5 esampvaryok/11 nosmall/7 dots/4 noisily/3 nocoef/6 \
    notable/5 noheader/3 nogroup/4 nolegend/4 noupdate/4 noci/4 nocitable/5";
/// Those that are not here.
const ABSENT: &str = "errorok/7 ufmitest/8 coeflegend/6 mcerror/7 trace/5 vartable/5 dftable/3 \
    saving/3 nopvalues/4 noomitted/6 vsquish/2 noemptycells/7 baselevels/4 allbaselevels/7 \
    nofvlabel/9 fvwrap/6 fvwrapon/8 cformat/7 pformat/7 sformat/7 nolstretch/10";

/// The full name of `word` in one of the lists with the shortest abbreviations.
fn full_name(list: &'static str, word: &str) -> Option<&'static str> {
    let entries = list.split_whitespace();
    let entries = entries.filter_map(|entry| entry.split_once('/'));
    let known = |least: &str| least.parse().is_ok_and(|least: usize| word.len() >= least);
    let mut full = entries.filter(|(full, least)| full.starts_with(word) && known(least));
    full.next().map(|(full, _)| full)
}

impl Options {
    fn has(&self, name: &str) -> bool {
        self.on.contains(&name)
    }
}

/// `usual` is the level without an option.
fn read_options(text: &str, count: usize, usual: f64, replay: bool) -> Outcome<Options> {
    let mut o = Options {
        replay,
        ..Options::default()
    };
    let mut levels = Vec::new();
    for option in parse_options(text)? {
        let name = &*option.raw_name;
        let is = |full: &str, least| name.len() >= least && full.starts_with(name);
        let bad = || match full_name(ABSENT, name) {
            Some(full) => absent(format!("mi estimate, {full}")),
            None => fail(198, format!("option {name} not allowed")),
        };
        let Some(arg) = option.arg.as_deref() else {
            let ratio = table::RATIOS.iter().find(|ratio| ratio.0 == name);
            if ratio.is_some() || name == "eform" {
                if o.eform.is_some() {
                    return Err(fail(198, "only one of the options for ratios is allowed"));
                }
                o.eform = Some(ratio.map_or("exp(b)", |ratio| ratio.1).to_string());
                o.ratio = ratio.map(|ratio| ratio.0);
            } else if let Some(full) = full_name(SWITCHES, name) {
                if o.has(full) && full != "cmdok" && full != "nocitable" {
                    return Err(fail(198, format!("option {full} repeated")));
                }
                o.on.push(full);
            } else {
                return Err(bad());
            }
            continue;
        };
        if is_level_option(name) {
            levels.push(parse_level_option(Some(arg))?);
        } else if name == "eform" && o.eform.is_none() {
            o.eform = Some(arg.trim_matches('"').to_string());
        } else if is("nimputations", 2) && o.imputations.is_none() {
            let number = arg.trim().parse::<usize>().ok();
            let number = number.filter(|number| *number >= 2 && *number <= count);
            let number = number.ok_or_else(|| fail(198, "nimputations() invalid"))?;
            o.imputations = Some((1..=number).collect());
        } else if is("imputations", 2) && o.imputations.is_none() {
            let list = numlist(arg, count)?;
            let once = list.iter().collect::<HashSet<_>>().len() == list.len();
            if list.contains(&0) || list.len() < 2 || !once {
                let rc = if !once {
                    198
                } else {
                    122 + 3 * i32::from(list.contains(&0))
                };
                return Err(fail(rc, "imputations() invalid"));
            }
            o.imputations = Some(list);
        } else if name == "esample" && o.sample.is_none() {
            if arg.split_whitespace().count() != 1 {
                return Err(fail(103, "esample() needs one new variable"));
            }
            o.sample = Some(arg.trim().to_string());
        } else {
            return Err(bad());
        }
    }
    // Of two levels Stata takes the last one that is not the usual one, and `mi estimate` alone the
    // first one. A third one has to be the usual one.
    o.level = match levels[..] {
        [] => usual,
        [_, _, last] if last != usual => return Err(fail(198, "option level() not allowed")),
        [_, _, _, _, ..] => return Err(fail(198, "option level() not allowed")),
        [_, second, ..] if !replay && second != usual => second,
        [first, ..] => first,
    };
    Ok(o)
}

/// The commands that need no `cmdok`, with the length of the shortest abbreviation.
const COMMANDS: &str = "regress/3 cnsreg/4 mean/4 proportion/4 ratio/5 total/3 logistic/8 logit/4 \
    probit/4 cloglog/7 binreg/6 ologit/3 oprobit/3 mlogit/4 mprobit/7 clogit/5 poisson/4 nbreg/5 \
    gnbreg/6 glm/3 qreg/4 iqreg/5 sqreg/5 bsqreg/6 rreg/4 truncreg/8 stcox/5 streg/3 stcrreg/7 \
    xtreg/5 xtmixed/7 mixed/5 xtrc/4 xtlogit/7 xtprobit/8 xtcloglog/9 xtpoisson/7 xtnbreg/7 \
    xtgee/5 areg/4 meqrlogit/9 meqrpoisson/11 xtmelogit/9 xtmepoisson/11";

/// The first word of the command, in full for those that need no `cmdok`, and whether it is one.
fn command_word(command: &str) -> (&str, bool) {
    // `svy, subpop(x): logit ...`, `quietly logit ...`.
    let prefix = find_top_level(command, ':').filter(|_| command.starts_with("svy"));
    let command = &command[prefix.map_or(0, |colon| colon + 1)..];
    let mut words = command.split(|c: char| !c.is_alphanumeric() && c != '_');
    let quiet = ["", "qui", "quietly", "cap", "capture", "noi", "noisily"];
    let word = words.find(|word| !quiet.contains(word)).unwrap_or_default();
    let full = full_name(COMMANDS, word);
    (full.unwrap_or(word), full.is_some())
}

fn cell(value: f64) -> MatrixCell {
    match value.is_finite() {
        true => MatrixCell::Finite(value),
        false => MatrixCell::Missing(StataMissing::Dot),
    }
}

fn floats(m: &StataMatrix) -> Vec<f64> {
    m.values.iter().map(matrix_cell_f64).collect()
}

fn scalar(e: &ReturnStore, name: &str) -> Option<f64> {
    match e.get_scalar(name) {
        Some(StataScalar::Float(x)) if x.is_finite() => Some(*x),
        _ => None,
    }
}

fn estimate(session: &mut StataSession, args: &str, run: &Repeat<'_>) -> Outcome {
    let Some(colon) = find_top_level(args, ':') else {
        if session.e_returns().get_macro("mi") != Some("mi") {
            return Err(fail(301, "last mi estimates not found"));
        }
        if session.e_returns().get_macro("cmd_mi").is_none() {
            return Err(fail(100, "last mi estimates are not complete"));
        }
        let (what, options) = split_options(args);
        let o = read_options(options, 0, confidence_level(session), true)?;
        let fits = ["post", "cmdok", "esampvaryok", "nosmall"];
        if !what.trim().is_empty() || fits.iter().any(|name| o.has(name)) {
            return Err(fail(198, "invalid replay of mi estimate"));
        }
        return show(session, &o);
    };
    let mut mi = Mi::of(session.dataset())?;
    let (spec, options) = split_options(&args[..colon]);
    if !spec.trim().is_empty() {
        return Err(absent("mi estimate with expressions"));
    }
    let o = read_options(options, mi.count, confidence_level(session), false)?;
    let command = args[colon + 1..].trim();
    let (word, supported) = command_word(command);
    if !o.has("cmdok") && !supported {
        let text = "mi estimate: command not supported; use option cmdok";
        return Err(fail(198, text));
    }
    let ratio = table::RATIOS.iter().find(|ratio| o.ratio == Some(ratio.0));
    if let Some(ratio) = ratio.filter(|ratio| !ratio.4.split(' ').any(|name| name == word)) {
        let text = format!("option {} not allowed with mi estimate: {word}", ratio.0);
        return Err(fail(198, text));
    }
    if !o.has("noupdate") {
        unregister(session, &[], false)?;
        mi = Mi::of(session.dataset())?;
    }
    if mi.count < 2 {
        return Err(fail([2000, 2001][mi.count], "insufficient imputations"));
    }
    let data = session.dataset();
    let mut marks: Vec<&str> = data.ts_panel().into_iter().chain(data.ts_var()).collect();
    if data.characteristic("_dta", "_dta") == Some("st") {
        marks.extend(&STSET[..4]);
        marks.extend(data.characteristic("_dta", "st_id"));
    }
    let gone = |name: &&&str| **name != "_mi_id" && data.variable(name).is_none();
    if let Some(name) = marks.iter().find(gone) {
        return Err(fail(111, format!("variable {name} not found")));
    }
    if let Some(name) = &o.sample {
        if mi.style != "flong" {
            return Err(fail(198, "esample() is only for the style flong"));
        }
        if session.dataset().variable(name).is_some() {
            return Err(fail(110, format!("variable {name} already defined")));
        }
    }
    let chosen = o.imputations.clone();
    let chosen = chosen.unwrap_or_else(|| (1..=mi.count).collect());

    let data = session.dataset().clone();
    // The command runs on data sorted by panel and time, if they are set.
    let keys = data.ts_panel().into_iter().chain(data.ts_var());
    let keys: Vec<String> = keys.map(String::from).collect();
    let before = session.estimation_snapshot();
    let output = session.output_enabled();
    let (shared, is_sorted) = (SharedData::new(data.clone()), data.ts_var().is_some());
    // The rows that the first fit used, and the terms that it left out
    let first = OnceLock::new();
    let fit = |session: &mut StataSession, i: usize| {
        session.check_cancelled()?;
        let mut set = numbered(mi.set_to_read(&shared.copy(), chosen[i])?, "_mi_id")?;
        let mut rows: Vec<usize> = (0..set.n_obs()).collect();
        if is_sorted {
            let at = keys.iter().filter_map(|key| set.variable_index(key));
            let order = set.sort_order_for_keys(&at.collect::<Vec<_>>(), 0, rows.len());
            rows = order.unwrap_or(rows);
            set = set.select_rows(&rows)?;
            set.set_sort_keys(keys.clone());
        }
        session.set_dataset(set);
        session.clear_estimation();
        session.set_output_enabled(output && o.has("noisily"));
        let result = run(session, command);
        session.set_output_enabled(output);
        result?;
        session.materialize_deferred_esample();
        let used = session.e_sample().map(|used| {
            let mut own = vec![false; rows.len()];
            (rows.iter().zip(used)).for_each(|(row, used)| own[*row] = *used);
            own
        });
        let (sample, left) = first.get_or_init(|| (used.clone(), left_out(session)));
        if *sample != used && !o.has("esampvaryok") {
            let text = "estimation sample varies between imputations; use esampvaryok";
            return Err(fail(459, text));
        }
        if !leaves_out_the_same(session, left) {
            return Err(fail(498, "omitted terms vary between imputations"));
        }
        Ok((session.e_returns().clone(), used))
    };
    // The first fit runs before all others.
    let mut fits = Vec::with_capacity(chosen.len());
    let result = repeat_all(session, chosen.len(), o.has("noisily"), fit, &mut fits);
    session.set_dataset(data);
    session.restore_estimation_snapshot(before);
    result?;
    let (fits, samples): (Vec<ReturnStore>, Vec<_>) = fits.into_iter().unzip();
    let vary = samples.windows(2).any(|pair| pair[0] != pair[1]);
    let mut posted = pool(&fits, &chosen, vary, &o)?;
    posted.set_macro("cmdline_mi", format!("mi estimate {}", args.trim()));
    if let Some(name) = &o.sample {
        let mut inside = vec![0; session.dataset().n_obs()];
        for (m, used) in chosen.iter().zip(samples) {
            let used = used.unwrap_or_default().into_iter();
            for (row, _) in mi.rows[*m].iter().zip(used).filter(|(_, used)| *used) {
                inside[*row] = 1;
            }
        }
        let sample = StataVariable::new(name.clone(), column(StataStorageType::Byte, &inside));
        session.dataset_mut().add_variable(sample)?;
    }
    session.clear_estimation();
    *session.e_returns_mut() = posted;
    if o.has("dots") {
        let (n, marks) = (chosen.len(), ".".repeat(chosen.len()));
        session.write_output_line(&format!("\nImputations ({n}):\n  {marks} done"));
    }
    show(session, &o)
}

/// Rubin's rules, with the degrees of freedom of Barnard and Rubin (1999) for the coefficients and
/// of Li, Raghunathan and Rubin (1991) or Reiter (2007) for the model test.
fn pool(fits: &[ReturnStore], chosen: &[usize], vary: bool, o: &Options) -> Outcome<ReturnStore> {
    let first = &fits[0];
    let get = |e: &ReturnStore, name: &str| {
        let matrix = e.get_matrix(name).filter(|matrix| matrix.cols > 0);
        let matrix = matrix.cloned();
        matrix.ok_or_else(|| fail(301, "the command stores no coefficients in e(b) and e(V)"))
    };
    let (b0, v0) = (get(first, "b")?, get(first, "V")?);
    let (k, count) = (b0.cols, fits.len() as f64);
    let (mut b, mut within) = (vec![0.0; k], vec![0.0; k * k]);
    let mut all = Vec::new();
    // Of a coefficient with a variance of zero the variance is not known, unless it is the mean of
    // several equal values or the sample is the whole population. One that is zero itself counts as
    // omitted, but not the mean of a group and not a share.
    let command = first.get_macro("cmd").unwrap_or_default();
    let by_group = first.get_macro("over").is_some() || command == "proportion";
    let means = ["mean", "total", "proportion"].contains(&command);
    let plain = means && first.get_macro("prefix") != Some("svy");
    let census = fits.iter().all(|e| scalar(e, "census") == Some(1.0));
    let (mut unknown, mut omitted) = (vec![false; k], None);
    for e in fits {
        let (bm, vm) = (get(e, "b")?, get(e, "V")?);
        if bm.col_stripes != b0.col_stripes || vm.values.len() != k * k {
            return Err(fail(498, "the coefficients vary between imputations"));
        }
        let (bm, vm) = (floats(&bm), floats(&vm));
        let rows = e.get_matrix("_N").map(floats).unwrap_or_default();
        let without: Vec<bool> = (0..k).map(|j| vm[j * (k + 1)] == 0.0).collect();
        for j in (0..k).filter(|j| without[*j]) {
            unknown[j] |= match bm[j] == 0.0 {
                _ if census => false,
                true => by_group,
                false => !(plain && rows.get(j).is_some_and(|rows| *rows > 1.0)),
            };
        }
        let zeros: Vec<bool> = (0..k).map(|j| without[j] && bm[j] == 0.0).collect();
        // A group without weight has a zero as well, but does not count as a group of zeros.
        let errors = e.get_matrix("error");
        let is_blank = |j| super::result::EstimationResult::is_unweighted(command, errors, j);
        let found = (zeros, (0..k).map(is_blank).collect::<Vec<_>>());
        if omitted.get_or_insert_with(|| found.clone()) != &found {
            return Err(fail(498, "omitted terms vary between imputations"));
        }
        (b.iter_mut().zip(&bm)).for_each(|(sum, x)| *sum += x / count);
        (within.iter_mut().zip(vm)).for_each(|(sum, x)| *sum += x / count);
        all.push(bm);
    }
    let (omitted, _) = omitted.unwrap_or_default();
    // Beside a variance of zero the rounding of the mean of equal estimates would be all there is.
    for j in (0..k).filter(|j| within[j * (k + 1)] == 0.0) {
        if all.iter().all(|bm: &Vec<f64>| bm[j] == all[0][j]) {
            b[j] = all[0][j];
        }
    }
    let mut between = vec![0.0; k * k];
    for bm in &all {
        for i in 0..k {
            for j in 0..k {
                between[i * k + j] += (bm[i] - b[i]) * (bm[j] - b[j]) / (count - 1.0);
            }
        }
    }
    let more = 1.0 + 1.0 / count;
    let total = within.iter().zip(&between).map(|(w, b)| w + more * b);
    let mut total: Vec<f64> = total.collect();
    for at in (0..k * k).filter(|at| unknown[at / k] && unknown[at % k]) {
        (within[at], total[at]) = (0.0, 0.0);
    }
    // The degrees of freedom of the complete data and all counts come from one imputation: the first
    // with the fewest degrees of freedom, or the fewest observations if the first of all has none.
    // The whole population has no degrees of freedom.
    let size = scalar(first, "df_r").map_or("N", |_| "df_r");
    let size = |e: &ReturnStore| scalar(e, size).unwrap_or(f64::INFINITY);
    let fewest = fits.iter().min_by(|a, b| size(a).total_cmp(&size(b)));
    let fewest = fewest.unwrap_or(first);
    let complete = scalar(fewest, "df_r").filter(|_| !census);
    let small = complete.filter(|_| !o.has("nosmall"));
    let observed = small.map(|df| df * (df + 1.0) / (df + 3.0));
    // `r` is the relative increase in variance, `share` that part of the total.
    let freedom = |r: f64, share: f64| {
        let large = (count - 1.0) * (1.0 + 1.0 / r).powi(2);
        match observed {
            // Without any in the complete data the normal distribution is used.
            Some(0.0) => f64::INFINITY,
            Some(df) => 1.0 / (1.0 / large + 1.0 / (df * (1.0 - share))),
            None => large,
        }
    };
    let mut shares = [(); 5].map(|()| vec![0.0; k]);
    let [df, rvi, fmi, re, pise] = &mut shares;
    let live: Vec<usize> = (0..k).filter(|j| total[j * (k + 1)] > 0.0).collect();
    let present: Vec<usize> = (0..k).filter(|j| by_group || !omitted[*j]).collect();
    for &j in &present {
        let at = j * (k + 1);
        if unknown[j] {
            for share in [&mut *df, rvi, fmi, re, pise] {
                share[j] = f64::NAN;
            }
            continue;
        }
        let r = more * between[at] / within[at];
        // Without any variation there is no loss of information, whatever the sample.
        let r = if r > 1e-20 { r } else { 0.0 };
        df[j] = freedom(r, r / (1.0 + r));
        rvi[j] = r;
        let known = |df: f64| 1.0 - 2.0 / (df + 3.0);
        let whole = small.map_or(1.0, known);
        fmi[j] = match r {
            0.0 => 0.0,
            f64::INFINITY => 1.0,
            _ if small == Some(0.0) => f64::NAN,
            _ => 1.0 - known(df[j]) / whole / (1.0 + r),
        };
        // A missing fraction counts as a very large one.
        re[j] = match fmi[j].is_nan() {
            true => 0.0,
            false => 1.0 / (1.0 + fmi[j] / count),
        };
        pise[j] = 100.0 * (((within[at] + more * between[at]) / within[at]).sqrt() - 1.0);
    }
    // Without the variance of one of them there are no averages over all.
    let all_known = match census {
        true => !present.iter().any(|j| unknown[*j]),
        false => present.len() == live.len(),
    };

    let mut e = common(fits);
    let mut scalars: Vec<(&str, f64)> = Vec::new();
    // The model test is about all slopes in the equations of the model, the first ones. A later
    // equation can have the name of the first one, if the outcome is called `sigma_e`.
    let (mut place, mut before) = (0, "/");
    let mut places = Vec::new();
    for (equation, _) in &b0.col_stripes {
        place += usize::from(equation != "/" && equation != before);
        before = equation;
        places.push(place);
    }
    let equations = match scalar(first, "k_eq_model") {
        Some(_) if command == "glm" => 1,
        Some(equations) => equations as usize,
        None => place,
    };
    let slope = |j: usize, of_model: bool| {
        let (equation, name) = &b0.col_stripes[j];
        equation != "/" && name != "_cons" && (places[j] <= equations) == of_model
    };
    let among = |of_model| -> Vec<usize> {
        let mut live = live.clone();
        live.retain(|j| slope(*j, of_model));
        live
    };
    let slopes = among(true);
    // The survey models among them do not store `e(df_m)` if they have no test of their own.
    let survey = [
        "regress", "logit", "logistic", "probit", "poisson", "fracreg",
    ];
    let survey = first.get_macro("prefix") == Some("svy") && survey.contains(&command);
    let tested = survey || scalar(first, "df_m").is_some();
    let (q, n) = (slopes.len(), live.len());

    let part = |m: &[f64], of: &[usize]| -> Vec<f64> {
        let cells = of.iter().flat_map(|i| of.iter().map(move |j| i * k + j));
        cells.map(|at| m[at]).collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let inverse = |m: &[f64], of: &[usize]| sym_invsym_pivoted(&part(m, of), of.len());
    // The rank as Mata finds it, which counts smaller parts than `invsym()` does.
    let all = faer::Mat::from_fn(n, n, |i, j| total[live[i] * k + live[j]]);
    let all = rustata_mata::dense::singular_values(all.as_ref()).unwrap_or_default();
    let counts = |x: &&f64| **x > all[0] * n as f64 * f64::EPSILON;
    let rank = all.iter().filter(counts).count();
    let average = more * dot(&inverse(&within, &live).0, &part(&between, &live)) / rank as f64;
    let last = get(&fits[fits.len() - 1], "V")?;
    let (_, own_rank) = inverse(&floats(&last), &slopes);
    let ((inverse, rank), (whole, _)) = (inverse(&within, &slopes), inverse(&total, &slopes));
    scalars.push(("df_m_mi", if tested { rank as f64 } else { f64::NAN }));
    // There is no test if more parameters stand outside the model, slopes and `/lnalpha` alike, than
    // `e(k_aux)` says. One more is allowed if a term is omitted, if a variance is not known or if few
    // clusters make the slopes of the last one dependent.
    let lost = own_rank < (0..k).filter(|j| slope(*j, true)).count();
    let parameter = |j: &usize| {
        let (equation, name) = &b0.col_stripes[*j];
        equation == "/" && !omitted[*j] && name != "_cons" && !name.starts_with("var(")
    };
    let others = (0..k).filter(parameter).count();
    let others = match command {
        "gnbreg" | "treatreg" => others,
        _ => others + among(false).len(),
    };
    let without = (0..k).filter(|j| unknown[*j] && slope(*j, true)).count();
    let known = match command {
        // It has no effect for these two, and the multilevel models do not store it in Stata.
        "xttobit" | "llogistic" => 0.0,
        _ if command.starts_with("me") => 0.0,
        _ => scalar(first, "k_aux").unwrap_or(0.0).max(0.0),
    };
    let spare = usize::from(lost) + known as usize;
    if tested && rank > 0 && rank + spare >= q + without + others {
        let between = part(&between, &slopes);
        let trace = |a: &[f64]| dot(a, &between);
        let kq = rank as f64;
        let r = more * trace(&inverse) / kq;
        let slope: Vec<f64> = slopes.iter().map(|j| b[*j]).collect();
        let wald = dot(&slope, &super::ml_common::mat_vec(&inverse, &slope, q));
        let stat = wald / (kq * (1.0 + r));
        let t = kq * (count - 1.0);
        let few = (kq + 1.0) / 2.0 * freedom(r, more * trace(&whole) / kq);
        let second = if q == 1 {
            df[slopes[0]]
        } else if t <= 4.0 {
            few
        } else if let Some(df) = observed {
            let a = r * t / (t - 2.0);
            let (c, x, y) = (1.0 + a, df - 2.0 * (1.0 + a), df - 4.0 * (1.0 + a));
            let terms = x / (c * c * y) + 8.0 * x / (c * y * y) + 4.0 / (c * y) + 4.0 / (x * y);
            let terms = terms + (8.0 * x + 16.0 * (y + c)) / y.powi(3);
            let second = 4.0 + 1.0 / (1.0 / y + a * a * terms / (t - 4.0));
            if second <= 0.0 { few } else { second }
        } else {
            4.0 + (t - 4.0) * (1.0 + (1.0 - 2.0 / t) / r).powi(2)
        };
        let p = match second < MANY {
            true => f_tail(kq, second, stat),
            false => super::ml_common::chi2_tail(kq, kq * stat),
        };
        scalars.extend([("F_mi", stat), ("df_r_mi", second)]);
        scalars.extend([("p_mi", p), ("rvi_avg_F_mi", r)]);
    }
    // The smallest, the mean and the largest. A missing value is larger than all others.
    let range = |x: Vec<f64>| {
        let known: Vec<f64> = x.iter().copied().filter(|x| x.is_finite()).collect();
        let [least, most] =
            [f64::min, f64::max].map(|pick| known.iter().copied().fold(f64::NAN, pick));
        let most = if known.len() < x.len() {
            f64::NAN
        } else {
            most
        };
        [least, known.iter().sum::<f64>() / known.len() as f64, most]
    };
    let averages = |x: &[f64]| match all_known {
        true if present.is_empty() => [0.0; 3],
        true => range(present.iter().map(|j| x[*j]).collect()),
        // Then the zeros of the omitted terms count for the smallest.
        false => [range(x.to_vec())[0], f64::NAN, f64::NAN],
    };
    let [df_min, df_avg, df_max] = averages(df);
    let average = match all_known {
        true if present.is_empty() && k == 1 => 0.0,
        // In the whole population the variance grows without limit or not at all.
        true if census && present.len() > live.len() => 0.0,
        true if census || present.is_empty() => f64::NAN,
        true => average,
        false => f64::NAN,
    };
    let [least, _, most] = range(fits.iter().filter_map(|e| scalar(e, "N")).collect());
    scalars.extend([
        ("M_mi", count),
        ("N_mi", scalar(fewest, "N").unwrap_or(f64::NAN)),
        ("N_min_mi", least),
        ("N_max_mi", most),
        ("esampvary_mi", f64::from(u8::from(vary))),
        ("df_c_mi", complete.unwrap_or(f64::NAN)),
        ("rvi_avg_mi", average),
        ("fmi_max_mi", averages(fmi)[2]),
        ("df_min_mi", df_min),
        ("df_avg_mi", df_avg),
        ("df_max_mi", df_max),
        ("k_eq_model_mi", equations as f64),
    ]);
    for name in table::COUNTS.map(|count| count.0) {
        if let Some(count) = scalar(fewest, name) {
            e.set_scalar(format!("{name}_mi"), StataScalar::from_f64(count));
        }
        // `mixed` has a number for each level.
        if let Some(counts) = fewest.get_matrix(name) {
            e.set_matrix(format!("{name}_mi"), counts.clone());
        }
    }
    for (name, new) in [("sigma_u", "sigma_u_mi"), ("sigma_e", "sigma_e_mi")] {
        let values: Option<Vec<f64>> = fits.iter().map(|e| scalar(e, name)).collect();
        let mean = values.map(|values| values.iter().sum::<f64>() / count);
        scalars.extend(mean.filter(|_| command == "xtreg").map(|mean| (new, mean)));
    }

    for (name, value) in scalars {
        e.set_scalar(name, StataScalar::from_f64(value));
    }
    let small = ["Large sample", "Small sample"][usize::from(observed.is_some())];
    let chosen: Vec<String> = chosen.iter().map(usize::to_string).collect();
    let chosen = chosen.join(" ");
    let macros = [
        ("mi", "mi"),
        ("cmd_mi", first.get_macro("cmd2").unwrap_or(command)),
        ("ecmd_mi", command),
        ("prefix_mi", "mi estimate"),
        ("title_mi", "Multiple-imputation estimates"),
        ("modeltest_mi", "Equal FMI"),
        ("dfadjust_mi", small),
        ("m_mi", &chosen),
        ("m_est_mi", &chosen),
        ("rc_mi", &vec!["0"; fits.len()].join(" ")),
        ("wvce_mi", first.get_macro("vce").unwrap_or_default()),
        ("cmd", ["mi estimate", command][usize::from(o.has("post"))]),
    ];
    for (name, value) in macros.into_iter().filter(|(_, value)| !value.is_empty()) {
        e.set_macro(name, value);
    }
    let filled = |like: &StataMatrix, values: &[f64]| StataMatrix {
        values: values.iter().map(|x| cell(*x)).collect(),
        ..like.clone()
    };
    if o.has("post") {
        e.set_matrix("b", filled(&b0, &b));
        e.set_matrix("V", filled(&v0, &total));
        let own = ["_predict_mi", "_marginsok_mi", "_estat_cmd_mi"];
        e.macros.retain(|name, _| !own.contains(&&**name));
        if command == "regress" {
            e.set_macro("prefix", "mi estimate");
        }
        e.set_macro("properties", "b V");
    } else {
        e.macros.remove("cmd2");
    }
    let mut row = b0.clone();
    row.row_stripes = vec![(String::new(), "r1".to_string())];
    e.set_matrix("b_mi", filled(&row, &b));
    let names = ["df_mi", "rvi_mi", "fmi_mi", "re_mi", "pise_mi"];
    for (name, values) in names.iter().zip(&shares) {
        e.set_matrix(*name, filled(&row, values));
    }
    for (name, values) in [("V_mi", &total), ("B_mi", &between), ("W_mi", &within)] {
        e.set_matrix(name, filled(&v0, values));
    }
    Ok(e)
}

/// The results of the command that are the same in all imputations. The other numbers are missing.
fn common(fits: &[ReturnStore]) -> ReturnStore {
    let mut e = fits[0].clone();
    e.matrices.retain(|name, _| name != "b" && name != "V");
    let other = |name: &str| name != "properties" && name != "prefix";
    e.macros.retain(|name, _| other(name));
    let own = [("predict", "_predict_mi"), ("marginsok", "_marginsok_mi")];
    for (old, new) in own.into_iter().chain([("estat_cmd", "_estat_cmd_mi")]) {
        if let Some(text) = e.macros.remove(old) {
            e.set_macro(new, text);
        }
    }
    for (name, value) in &mut e.scalars {
        let blank = ["df_m", "rank", "ll_0"].contains(&&**name);
        if blank || fits.iter().any(|fit| fit.scalars.get(name) != Some(value)) {
            *value = StataScalar::from_f64(f64::NAN);
        }
    }
    for (name, value) in &mut e.matrices {
        if fits.iter().any(|fit| fit.matrices.get(name) != Some(value)) {
            let names = |name: &str| vec![(String::new(), name.to_string())];
            *value = StataMatrix::new(1, 1, names("r1"), names("c1"), vec![cell(f64::NAN)]);
        }
    }
    let same = |name: &String, value: &String| {
        let mut others = fits.iter().map(|fit| fit.macros.get(name));
        others.all(|other| other.is_none_or(|other| other == value))
    };
    e.macros.retain(|name, value| same(name, value));
    e
}

/// The equations with one parameter each that count as ancillary, by position: old versions name
/// `/lnalpha` `lnalpha:_cons`. They are the last `e(k_aux)` equations.
fn lone_parameters(e: &ReturnStore, stripes: &[(String, String)]) -> Vec<usize> {
    let named = stripes.iter().any(|(equation, _)| equation == "/");
    let count = scalar(e, "k_aux").filter(|_| !named).unwrap_or(0.0) as usize;
    let mut end = stripes.len();
    let mut lone = Vec::new();
    for equation in stripes.chunk_by(|a, b| a.0 == b.0).rev().take(count) {
        end -= equation.len();
        let plain = !equation[0].0.is_empty() && !equation[0].0.starts_with('/');
        lone.extend((equation.len() == 1 && plain).then_some(end));
    }
    lone
}

/// The table, from the stored results, and `r()`.
fn show(session: &mut StataSession, o: &Options) -> Outcome {
    let level = o.level;
    let e = session.e_returns().clone();
    let get = |name: &str| e.get_matrix(name).map(floats).unwrap_or_default();
    let Some(b) = e.get_matrix("b_mi") else {
        return Err(fail(301, "last mi estimates not found"));
    };
    let (k, stripes) = (b.cols, &b.col_stripes);
    let (b, v, df, fmi) = (floats(b), get("V_mi"), get("df_mi"), get("fmi_mi"));
    let text = |name: &str| e.get_macro(name).unwrap_or_default().to_string();
    // A program can set `e(mi)` and some of the matrices by hand.
    let sizes = [b.len(), df.len(), fmi.len(), v.len()];
    if k == 0 || sizes != [k, k, k, k * k] {
        return Err(fail(301, "last mi estimates not found"));
    }
    let among = |list: &str| list.split(' ').any(|name| name == text("cmd_mi"));
    // Means and the like stay as they are, and most commands exponentiate only their first equation.
    let means = among("mean total proportion ratio");
    if o.eform.is_some() && means {
        let note = "note: eform options are ignored with mi estimate";
        session.write_output_line(&format!("{note}: {}.", text("cmd_mi")));
    }
    let time = o.ratio == Some("hr") && !o.replay && text("frm2") == "time";
    let title = o.eform.as_deref().filter(|_| !means && !time);
    let eform = title.is_some();
    let every = among("mlogit mprobit sureg reg3");
    // `xtreg, mle` and old versions of `xttobit` end with two standard deviations, whatever the
    // outcome is called.
    let last = stripes.iter().rev().map(|(equation, _)| &**equation);
    let two = among("xtreg xttobit") && last.take(2).eq(["sigma_e", "sigma_u"]);
    let deviation = |j: usize| two && j + 2 >= k;
    let several = scalar(&e, "N_mi").is_some_and(|n| n > 1.0);
    let plain = among("mean total proportion") && e.get_scalar("N_psu").is_none() && several
        || scalar(&e, "census") == Some(1.0);
    let ancillary = |j: usize| deviation(j) || stripes[j].0 == "/" || stripes[j].1.starts_with('/');
    // Some commands test these too. The limits of a variance come from those of its logarithm.
    let tests = among("xttobit truncreg streg heckman zinb heckprobit heckprob biprobit ivprobit");
    let variance = |j: usize| {
        let name = stripes[j].1.trim_start_matches('/');
        let named = ancillary(j) && (name.starts_with("var(") || name == "sigma2_u");
        named || deviation(j) && among("xtreg")
    };
    let mut table = vec![cell(f64::NAN); 9 * k];
    for j in 0..k {
        // The variance is not known if the shares are missing.
        let se = v[j * (k + 1)].sqrt();
        let unknown = fmi[j].is_nan();
        // Cut points and the like have no test.
        let other = ancillary(j) && !tests;
        let free = Some(df[j]).filter(|df| *df < MANY);
        let crit = match free {
            Some(df) => invttail(df, (1.0 - level / 100.0) / 2.0),
            None => crate::commands::data_glue::norm_inv(0.5 + level / 200.0),
        };
        let eform = eform && !ancillary(j) && (every || stripes[j].0 == stripes[0].0);
        let shown = |x: f64| cell(if eform { x.exp() } else { x });
        let test = |x: f64| match other {
            true => MatrixCell::Missing(StataMissing::B),
            false => cell(x),
        };
        let t = b[j] / se;
        let limit = |away: f64| match variance(j) {
            true if (crit * se / b[j]).exp().is_infinite() => cell(f64::NAN),
            true => cell(b[j] * (away / b[j]).exp()),
            false => shown(b[j] + away),
        };
        let values = [
            match super::result::EstimationResult::is_unweighted(
                &text("cmd_mi"),
                e.get_matrix("error"),
                j,
            ) {
                true => cell(f64::NAN),
                false => shown(b[j]),
            },
            cell(if eform { se * b[j].exp() } else { se }),
            test(t),
            test(two_sided_tail(t, free)),
            limit(-crit * se),
            limit(crit * se),
            cell(df[j]),
            cell(crit),
            cell(f64::from(u8::from(eform))),
        ];
        for (row, value) in values.into_iter().enumerate() {
            let has = match row {
                0 | 6 | 8 => true,
                2 | 3 => other,
                // A constant has a standard error of zero, and as a share limits. A group mean or a
                // share of zero has none.
                1 if b[j] == 0.0 => !unknown && df[j] == 0.0 && plain,
                1 => !unknown && (df[j] != 0.0 || plain),
                4 | 5 => !unknown && b[j] != 0.0 && among("proportion"),
                7 => df[j] != 0.0,
                _ => false,
            };
            if se > 0.0 || has {
                table[row * k + j] = value;
            }
        }
    }
    let rows = ["b", "se", "t", "pvalue", "ll", "ul", "df", "crit", "eform"];
    let rows = rows.map(|name| (String::new(), name.to_string())).to_vec();
    let mut names = stripes.clone();
    for name in names
        .iter_mut()
        .skip(k - 2 * usize::from(two))
        .filter(|_| two)
    {
        *name = ("/".to_string(), std::mem::take(&mut name.0));
    }
    let table = StataMatrix::new(9, k, rows, names, table);
    let mut shown = table.clone();
    for j in lone_parameters(&e, &table.col_stripes) {
        let equation = std::mem::replace(&mut shown.col_stripes[j].0, "/".to_string());
        shown.col_stripes[j].1 = equation;
    }
    let report = table::Report {
        e: &e,
        data: session.dataset(),
        table: &shown,
        level,
        options: o,
        eform: title,
    };
    let lines = report.lines();
    (lines.iter()).for_each(|line| session.write_output_line(line));
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("level", StataScalar::from_f64(level));
    // Models with other parameters than coefficients and cut points have other intervals or more
    // columns in Stata, and those are not here.
    let plain = |j: usize| !ancillary(j) || stripes[j].1.contains("cut");
    let transformed = among("mixed xtmixed nbreg gnbreg streg truncreg tobit intreg");
    let hidden = ["nocoef", "notable", "nocitable"];
    let shown = !hidden.iter().any(|name| o.has(name));
    if shown && !transformed && (0..k).all(plain) {
        r.set_matrix("table", table);
    }
    Ok(())
}
