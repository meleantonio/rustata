//! Which variables of `exog()` a vector autoregression can keep.
//!
//! Black-box Stata 19.5: first the exogenous variables among themselves and next to the constant.
//! Of collinear ones the largest stay, and r(100) follows if none is left. Then those that are left
//! next to the dependent variables and their lags: r(198) if they are collinear with these.

use super::{VarSeries, values_at};
use crate::estimation::fvcmd::RMCOLL_TOL;
use crate::session::SessionError;

/// Columns below this root mean square count as zeros.
const TINY: f64 = 1e-11;

/// For each exogenous variable of `series` whether the models with `lags` keep it.
pub(super) fn kept_exogenous(
    series: &VarSeries,
    lags: &[usize],
    constant: bool,
) -> Result<Vec<bool>, SessionError> {
    let sample = series.with_lags(lags.iter().copied());
    // The command itself refuses a sample of one row.
    if series.exog.is_empty() || sample.len() < 2 {
        return Ok(vec![true; series.exog.len()]);
    }
    let places: Vec<usize> = sample.iter().map(|&i| series.places[i]).collect();
    let period = series.declared.period;
    let mut endogenous: Vec<Vec<f64>> = Vec::new();
    for values in &series.endog {
        endogenous.push(values_at(values, &places).into_owned());
        for &lag in lags {
            let earlier = series.periods.lagged(&places, lag, period);
            endogenous.push(values_at(values, &earlier).into_owned());
        }
    }
    let exogenous = series
        .exog
        .iter()
        .map(|x| values_at(x, &sample).into_owned());
    let exogenous: Vec<Vec<f64>> = exogenous.collect();
    let kept = by_size(&exogenous, constant);
    let mut left = (exogenous.into_iter().zip(&kept)).filter_map(|(x, &kept)| kept.then_some(x));
    let all: Vec<Vec<f64>> = endogenous.iter().cloned().chain(left.by_ref()).collect();
    let n_exogenous = all.len() - endogenous.len();
    if n_exogenous == 0 {
        let text = "the exogenous variables are collinear with the constant";
        return Err(SessionError::runtime(100, text));
    }
    let count = |kept: &[bool]| kept.iter().filter(|&&kept| kept).count();
    let collinear =
        count(&by_size(&all, constant)) < count(&by_size(&endogenous, constant)) + n_exogenous;
    if collinear {
        return Err(SessionError::runtime(
            198,
            "the exogenous variables may not be collinear with the dependent variables, or\n    their lags",
        ));
    }
    Ok(kept)
}

fn length(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Takes the part along `direction`, which has the length 1, out of `x`.
fn take_out(x: &mut [f64], direction: &[f64]) {
    let share: f64 = x.iter().zip(direction).map(|(x, d)| x * d).sum();
    for (x, d) in x.iter_mut().zip(direction) {
        *x -= share * d;
    }
}

/// The direction of the constant, if there is one.
fn constant_direction(rows: usize, constant: bool) -> Option<Vec<f64>> {
    constant.then(|| vec![(rows as f64).sqrt().recip(); rows])
}

fn is_enough(left: f64, whole: f64, rows: usize) -> bool {
    whole / (rows as f64).sqrt() > TINY && left > RMCOLL_TOL * whole
}

/// Keep the column of which the most is left, take its direction out of the others, and so on.
fn by_size(columns: &[Vec<f64>], constant: bool) -> Vec<bool> {
    let rows = columns.first().map_or(0, Vec::len);
    let whole: Vec<f64> = columns.iter().map(|x| length(x)).collect();
    let mut rest = columns.to_vec();
    if let Some(direction) = constant_direction(rows, constant) {
        rest.iter_mut().for_each(|x| take_out(x, &direction));
    }
    let mut kept = vec![false; columns.len()];
    loop {
        let mut largest: Option<(usize, f64)> = None;
        for (i, x) in rest.iter().enumerate().filter(|&(i, _)| !kept[i]) {
            let left = length(x);
            if is_enough(left, whole[i], rows) && largest.is_none_or(|(_, most)| left > most) {
                largest = Some((i, left));
            }
        }
        let Some((i, left)) = largest else {
            return kept;
        };
        kept[i] = true;
        let direction: Vec<f64> = rest[i].iter().map(|x| x / left).collect();
        for (x, _) in rest.iter_mut().zip(&kept).filter(|(_, kept)| !**kept) {
            take_out(x, &direction);
        }
    }
}
