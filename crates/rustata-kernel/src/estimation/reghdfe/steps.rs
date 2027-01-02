//! `e(ic)` of a fit with two or more fixed effects, worked out when somebody reads it.
//!
//! It is the number of steps of the solver that `reghdfe` has in Stata. Ours takes another way, so
//! the only way to the number is to solve the problem once more by that method. With fixed effects
//! that are hard to tell apart (workers and firms) this takes a hundred times as long as the fit.

use std::sync::Arc;

use super::{ParsedAbsorbTerm, code_reghdfe_ic_groups, map_cg_iteration_count};
use crate::dataset::ts_ops::parse_ts_varname;
use crate::dataset::{StataDataset, StataVariable};
use crate::estimation::factor::{
    ParsedTermList, borrow_finite_column, expand_design_matrix_borrowed,
};
use crate::estimation::fixreg_bridge::extract_factor_values_borrowed;
use crate::estimation::sample::SampleIndexMap;
use crate::session::{LaterNumber, LaterPlan, LaterWork, SessionError, StataMissing, StataScalar};

/// The fit, without weights and slopes, as far as the number depends on it.
pub(super) struct Fit<'a> {
    pub(super) depvar: &'a str,
    pub(super) rhs: &'a ParsedTermList,
    pub(super) absorb: &'a [ParsedAbsorbTerm],
    pub(super) has_constant: bool,
    pub(super) sample: &'a SampleIndexMap,
    /// Places in `sample` of the rows left out as singletons.
    pub(super) singletons: Vec<usize>,
    pub(super) tol: f64,
    pub(super) maxiter: usize,
    pub(super) threads: usize,
}

/// The work with what it needs of the data.
struct Steps {
    /// The variables of the model. They share their cells with the data of the session until one of
    /// the two changes.
    data: StataDataset,
    fit: Arc<OwnFit>,
}

/// A [`Fit`] that has all it needs but the variables.
struct OwnFit {
    depvar: String,
    rhs: ParsedTermList,
    /// The variables of each fixed effect
    absorb: Vec<Vec<String>>,
    has_constant: bool,
    /// The rows of the fit, also the singletons; `None`: all.
    used: Option<Vec<bool>>,
    singletons: Vec<usize>,
    tol: f64,
    maxiter: usize,
    threads: usize,
}

/// The number for later. `None` if a variable is not in the data under its name.
pub(super) fn later(data: &StataDataset, fit: Fit<'_>) -> Option<Arc<LaterNumber>> {
    let has_all_rows = fit.sample.n_kept() == data.n_obs();
    let fit = OwnFit {
        depvar: fit.depvar.to_string(),
        rhs: fit.rhs.clone(),
        absorb: (fit.absorb.iter())
            .map(|term| term.factor_vars.clone())
            .collect(),
        has_constant: fit.has_constant,
        used: (!has_all_rows).then(|| fit.sample.kept_mask()),
        singletons: fit.singletons,
        tol: fit.tol,
        maxiter: fit.maxiter,
        threads: fit.threads,
    };
    let work = Arc::new(fit).work(data)?;
    Some(LaterNumber::new(work))
}

/// The variables that `fit` needs of `data`. `None` if one is not there.
fn variables(data: &StataDataset, fit: &OwnFit) -> Option<StataDataset> {
    let mut columns = StataDataset::with_obs(data.n_obs());
    let factors = fit.absorb.iter().flatten();
    let names = fit.rhs.referenced_variables();
    let names = names.iter().chain(factors).map(String::as_str);
    for name in std::iter::once(fit.depvar.as_str()).chain(names) {
        let source = data.variable(name)?;
        if columns.variable(name).is_none() {
            let variable = StataVariable::with_arc(name, source.data_arc());
            columns.add_variable_unchecked_valid(variable).ok()?;
        }
        // The base level that `fvset` has given to the variable or, for `L.g`, to `g`.
        let of_operator = parse_ts_varname(name).map(|part| part.var);
        for name in std::iter::once(name).chain(of_operator.as_deref()) {
            if let Some(base) = data.characteristic(name, "_fv_base") {
                columns.set_characteristic(name, "_fv_base", base);
            }
        }
    }
    Some(columns)
}

impl Steps {
    fn count(&self) -> Result<usize, SessionError> {
        let n_obs = self.data.n_obs();
        let used = match &self.fit.used {
            None => (0..n_obs).collect(),
            Some(used) => (0..n_obs).filter(|&row| used[row]).collect(),
        };
        let sample = SampleIndexMap::from_kept_rows(n_obs, used);
        let rows = sample.kept_rows();
        let all_rows = rows.len() == n_obs;

        let depvar = self.data.variable(&self.fit.depvar);
        let depvar = depvar.expect("the variable of the fit").data();
        let y = borrow_finite_column(depvar, rows, all_rows, &self.fit.depvar)?;
        let design = expand_design_matrix_borrowed(
            &self.data,
            &sample,
            &self.fit.rhs,
            "",
            self.fit.has_constant,
        )?;
        let constant = (self.fit.has_constant).then(|| design.spec.n_cols() - 1);
        let regressors = design.spec.active_col_indices().into_iter();
        let regressors = regressors
            .filter(|&column| Some(column) != constant)
            .map(|column| {
                let column = &design.full_columns[column];
                column.as_slice().expect("active regressor slice")
            });
        let columns: Vec<&[f64]> = std::iter::once(&*y).chain(regressors).collect();

        let mut factors = Vec::new();
        let mut places = Vec::with_capacity(self.fit.absorb.len());
        for term in &self.fit.absorb {
            places.push((factors.len()..factors.len() + term.len()).collect::<Vec<_>>());
            for name in term {
                factors.push(extract_factor_values_borrowed(&self.data, name, rows)?);
            }
        }

        let mut is_kept = vec![true; rows.len()];
        for &single in &self.fit.singletons {
            is_kept[single] = false;
        }
        let kept: Vec<usize> = (0..rows.len()).filter(|&at| is_kept[at]).collect();
        let has_all = self.fit.singletons.is_empty();
        let threads = self.threads();
        let groups = code_reghdfe_ic_groups(&places, &factors, &kept, has_all, threads);
        let count = |columns: &[&[f64]]| {
            map_cg_iteration_count(&groups, columns, self.fit.tol, self.fit.maxiter, threads)
        };
        if has_all {
            return Ok(count(&columns));
        }
        let of_kept = |column: &&[f64]| kept.iter().map(|&at| column[at]).collect();
        let columns: Vec<Vec<f64>> = columns.iter().map(of_kept).collect();
        Ok(count(
            &columns.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        ))
    }

    /// A thread that helps with something else must not wait for others here: meanwhile it could
    /// take up a task that waits for this very number.
    fn threads(&self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        if rayon::current_thread_index().is_some() {
            return 1;
        }
        self.fit.threads
    }
}

impl LaterWork for Steps {
    fn run(&self) -> StataScalar {
        let steps = self.count();
        debug_assert!(steps.is_ok(), "the fit has read the same variables");
        steps.map_or(StataScalar::Missing(StataMissing::Dot), |steps| {
            StataScalar::from_f64(steps as f64)
        })
    }

    fn data(&self) -> &StataDataset {
        &self.data
    }

    fn plan(&self, data: &StataDataset) -> Option<Arc<dyn LaterPlan>> {
        // A column that the fit had made for itself, such as `L.x`, is not among them any more.
        let is_there = |own: &StataVariable| {
            let theirs = data.variable(&own.name).and_then(StataVariable::held_data);
            (own.held_data().zip(theirs)).is_some_and(|(own, theirs)| Arc::ptr_eq(own, theirs))
        };
        let all = self.data.variables().iter().all(is_there);
        all.then(|| Arc::clone(&self.fit) as Arc<dyn LaterPlan>)
    }
}

impl LaterPlan for OwnFit {
    fn work(self: Arc<Self>, data: &StataDataset) -> Option<Box<dyn LaterWork>> {
        let data = variables(data, &self)?;
        Some(Box::new(Steps { data, fit: self }))
    }

    fn bytes(&self) -> usize {
        let rows = self.used.as_ref().map_or(0, Vec::len);
        1000 + rows + size_of_val(self.singletons.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use crate::session::{ReturnStore, StataScalar, StataSession};

    /// 600 rows of workers who seldom change their firm, and a fit with both effects.
    fn fitted(options: &str) -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        let data = "set obs 600\nset seed 9\ngen w = ceil(_n / 5)\ngen f = ceil(_n / 60)\n\
                    replace f = f + 1 if mod(_n, 47) == 0\ngen k = mod(_n, 3)\n\
                    gen x = rnormal()\ngen y = x + rnormal() + f / 3\nsort x\n";
        let fit = format!("reghdfe y x i.k if x < 2, absorb(w f){options}\n");
        session.run_script(&format!("{data}{fit}")).unwrap();
        session
    }

    /// Whether nobody has read the number yet.
    fn waits(results: &ReturnStore) -> bool {
        let mut scalars = results.scalars.iter_known();
        scalars.any(|(name, value)| name == "ic" && value.is_none())
    }

    fn steps(results: &ReturnStore) -> f64 {
        match results.scalars.get("ic") {
            Some(StataScalar::Float(steps)) => *steps,
            other => panic!("e(ic) is {other:?}"),
        }
    }

    #[test]
    fn the_number_belongs_to_the_data_of_the_fit() {
        let at_once = steps(fitted("").e_returns());
        assert!(at_once > 5.0, "{at_once} steps: too easy for this test");
        for change in [
            "replace y = -y * w",
            "replace f = 1 in 1/300",
            "recast double x",
            "fvset base 2 k",
            "sort y",
            "drop in 1/99",
            "drop w",
            "rename f g",
            "clear",
            "set obs 5000",
            "keep x",
            "estimates store a\nregress y x\nestimates restore a",
            "estimates store a\nreplace x = f\nreghdfe y x, absorb(w k)\nestimates restore a",
            "estimates replay\nreplace x = 1",
        ] {
            let mut session = fitted("");
            assert!(waits(session.e_returns()));
            session.run_script(change).unwrap();
            assert!(waits(session.e_returns()), "{change}");
            assert_eq!(steps(session.e_returns()), at_once, "{change}");
            assert!(!waits(session.e_returns()));
        }
        assert!(steps(fitted(" tolerance(1e-3)").e_returns()) < at_once);
    }

    #[test]
    fn a_checkpoint_has_the_number() {
        let session = fitted("");
        let saved = serde_json::to_vec(&session.export_checkpoint()).unwrap();
        let mut other = StataSession::new(std::env::temp_dir());
        let saved = serde_json::from_slice(&saved).unwrap();
        let restored = other.restore_checkpoint(saved, |part| session.export_checkpoint_part(part));
        restored.unwrap();
        assert_eq!(steps(other.e_returns()), steps(session.e_returns()));
    }

    #[test]
    fn many_readers_at_once() {
        let at_once = steps(fitted("").e_returns());
        let session = fitted("");
        let results = session.e_returns();
        let copy = results.clone();
        assert!(waits(results) && waits(&copy));
        std::thread::scope(|scope| {
            for reader in 0..8 {
                let results = if reader % 2 == 0 { results } else { &copy };
                scope.spawn(move || assert_eq!(steps(results), at_once));
            }
        });
    }
}
