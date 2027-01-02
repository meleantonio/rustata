//! `arima`: a linear regression whose disturbances follow an ARMA process, by maximum likelihood.
//!
//! `arima depvar [indepvars] [if] [in] [, ar(numlist) ma(numlist) arima(p,d,q) sarima(P,D,Q,s)
//! mar(numlist, s) mma(numlist, s) noconstant vce(opg|oim|robust) technique() iterate() ...]` and
//! its `predict`. The likelihood comes from a Kalman filter over the time axis, where a gap is an
//! observation that is missing. Every rule marked black-box was read off StataNow/SE 19.5 runs of
//! synthetic data. What is not implemented (`condition`, `diffuse`, `p0()`, `state0()`, `from()`,
//! `constraints()`, `vce(cluster)`, iweights) stops with r(199).

use std::collections::{BTreeMap, HashMap};

use rustata_mata::opt_core::{
    EvalOutput, OptConfig, OptEvaluator, SingularHMethod, TechniqueSchedule, optimize_derivative,
    sandwich_vce, sym_invsym_pivoted,
};

use crate::commands::data::exec_sort;
use crate::commands::{extract_if_in, split_options, split_options_relocated};
use crate::dataset::ts_ops::{
    TsChain, TsVarRef, materialize_ts_columns, parse_ts_varname, resolve_ts_base_var_index,
    ts_delta, with_ts_columns,
};
use crate::dataset::{StataNum, StataStorageType};
use crate::estimation::count_censored::try_replay_cmd;
use crate::estimation::factor::{
    FactorAtom, FittedComponent, expand_plain_wildcards, parse_factor_varlist,
    split_first_var_token,
};
use crate::estimation::fixreg_bridge::with_interrupt_rollback;
use crate::estimation::heavy_math::{aux_column_spec, eval_equation_stdp, eval_equation_xb};
use crate::estimation::ml_common::{
    ModelDataSpec, VceSpec, abbrev, build_model_data, chi2_tail, is_ignorable_ml_option, parse_vce,
    put, put_macros, row_matrix, wald_invsym,
};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink, is_level_option,
    parse_level_option,
};
use crate::estimation::sample::{WeightKind, extract_weight_clause_with_default};
use crate::estimation::timeseries::{
    kept_panels, not_one_panel, numbers, panel_numbers, time_not_set, tsset_names,
};
use crate::estimation::zero_inflated::typed_number;
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::runtime::control_flow::expand_numlist;
use crate::runtime::expr::eval_scalar_expr;
use crate::runtime::expr_ext::format_display;
use crate::session::{
    CancelToken, MatrixCell, SessionError, StataMatrix, StataScalar, StataSession,
};

/// The most time points of the longest lag. Stata itself runs out of memory before that.
const MAX_STATES: usize = 300;

// ---------------------------------------------------------------------------------------------
// The process
// ---------------------------------------------------------------------------------------------

/// The lags of one season (1 for `ar()` and `ma()`). The factors of all seasons multiply.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Factor {
    season: usize,
    ar: Vec<usize>,
    ma: Vec<usize>,
}

/// The largest AR and the largest MA lag of the product of the factors.
fn degrees(factors: &[Factor]) -> (usize, usize) {
    let of = |lags: fn(&Factor) -> &Vec<usize>| {
        let each = factors.iter();
        each.map(|f| f.season * lags(f).iter().max().unwrap_or(&0))
            .sum()
    };
    (of(|f| &f.ar), of(|f| &f.ma))
}

/// The coefficients of the product of the factors from lag 1 on, `y = ar*L.y + ... + e + ma*L.e`.
fn expand(factors: &[Factor], coefs: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut ar, mut ma) = (vec![1.0], vec![1.0]);
    let mut coefs = coefs.iter();
    for factor in factors {
        for (poly, lags, sign) in [(&mut ar, &factor.ar, -1.0), (&mut ma, &factor.ma, 1.0)] {
            let own: Vec<f64> = coefs.by_ref().take(lags.len()).copied().collect();
            let most = factor.season * lags.iter().max().unwrap_or(&0);
            let mut next = poly.clone();
            next.resize(poly.len() + most, 0.0);
            for (at, value) in poly.iter().enumerate() {
                for (lag, coef) in lags.iter().zip(&own) {
                    next[at + lag * factor.season] += sign * value * coef;
                }
            }
            *poly = next;
        }
    }
    (ar[1..].iter().map(|v| -v).collect(), ma.split_off(1))
}

/// The Kalman filter of an ARMA process: the prediction of the state and its variance.
#[derive(Clone)]
struct Filter {
    ar: Vec<f64>,
    noise: Vec<f64>,
    state: Vec<f64>,
    var: Vec<f64>,
}

impl Filter {
    /// The filter before the first observation, or `None` if the process has no such state.
    ///
    /// Black-box: the variance of the state solves `P = T P T' + Q` and has to give the first value
    /// a positive variance. So an AR part that is not stationary can pass beside an MA part that
    /// almost cancels it, and the MA part and the sign of `sigma` are free.
    fn new(factors: &[Factor], coefs: &[f64], sigma: f64) -> Option<Self> {
        let (mut ar, mut shock) = expand(factors, coefs);
        if sigma == 0.0 || !sigma.is_finite() {
            return None;
        }
        shock.insert(0, 1.0);
        let m = ar.len().max(shock.len());
        ar.resize(m, 0.0);
        shock.resize(m, 0.0);
        let mut noise = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                noise[i * m + j] = shock[i] * shock[j] * (sigma * sigma);
            }
        }
        // Along a diagonal, P[i, j] is P[i+1, j+1] and terms with the first row of P, so that the
        // first row solves m equations.
        let mut a = vec![0.0; m * m];
        let mut first = vec![0.0; m];
        for j in 0..m {
            a[j * (m + 1)] = 1.0;
            for (i, j2) in (0..m).zip(j..m) {
                first[j] += noise[i * m + j2];
                a[j * m] -= ar[i] * ar[j2];
                if j2 + 1 < m {
                    a[j * m + j2 + 1] -= ar[i];
                }
                if i + 1 < m {
                    a[j * m + i + 1] -= ar[j2];
                }
            }
        }
        solve(&mut a, &mut first, m)?;
        let at = |row: &[f64], j: usize| row.get(j).copied().unwrap_or(0.0);
        let mut var = vec![0.0; m * m];
        for i in (0..m).rev() {
            for j in (i..m).rev() {
                let below = if j + 1 < m {
                    var[(i + 1) * m + j + 1]
                } else {
                    0.0
                };
                let cross = ar[i] * at(&first, j + 1) + ar[j] * at(&first, i + 1);
                let value = below + noise[i * m + j] + ar[i] * ar[j] * first[0] + cross;
                var[i * m + j] = value;
                var[j * m + i] = value;
            }
        }
        (var[0] > 0.0 && var[0].is_finite()).then_some(Self {
            ar,
            noise,
            state: vec![0.0; m],
            var,
        })
    }

    /// The prediction of the next value and its variance. Then the filter takes the value, if
    /// there is one, and goes on by one period.
    fn step(&mut self, value: Option<f64>) -> (f64, f64) {
        let m = self.ar.len();
        let (mean, f) = (self.state[0], self.var[0]);
        if let Some(value) = value {
            let row: Vec<f64> = self.var[..m].to_vec();
            for i in 0..m {
                let gain = self.var[i * m] / f;
                self.state[i] += gain * (value - mean);
                let own = self.var[i * m..][..m].iter_mut();
                own.zip(&row).for_each(|(p, first)| *p -= gain * first);
            }
        }
        let first = self.state[0];
        self.state.rotate_left(1);
        self.state[m - 1] = 0.0;
        let state = self.state.iter_mut().zip(&self.ar);
        state.for_each(|(s, ar)| *s += ar * first);
        // T P, and then (T P) T' + Q.
        let top: Vec<f64> = self.var[..m].to_vec();
        self.var.copy_within(m.., 0);
        self.var[m * (m - 1)..].fill(0.0);
        for (i, row) in self.var.chunks_mut(m).enumerate() {
            let pairs = row.iter_mut().zip(&top);
            pairs.for_each(|(p, top)| *p += self.ar[i] * top);
            let first = row[0];
            row.rotate_left(1);
            row[m - 1] = 0.0;
            let rest = self.ar.iter().zip(&self.noise[i * m..]);
            let pairs = row.iter_mut().zip(rest);
            pairs.for_each(|(p, (ar, noise))| *p = *p + first * ar + noise);
        }
        (mean, f)
    }
}

/// Solve `a x = b` in place, with rows exchanged for the largest pivot.
fn solve(a: &mut [f64], b: &mut [f64], n: usize) -> Option<()> {
    for c in 0..n {
        let size = |r: &usize| a[r * n + c].abs();
        let pivot = (c..n).max_by(|r, s| size(r).total_cmp(&size(s)))?;
        if a[pivot * n + c] == 0.0 {
            return None;
        }
        (0..n).for_each(|j| a.swap(pivot * n + j, c * n + j));
        b.swap(pivot, c);
        for r in c + 1..n {
            let factor = a[r * n + c] / a[c * n + c];
            (c..n).for_each(|j| a[r * n + j] -= factor * a[c * n + j]);
            b[r] -= factor * b[c];
        }
    }
    for c in (0..n).rev() {
        let known: f64 = (c + 1..n).map(|j| a[c * n + j] * b[j]).sum();
        b[c] = (b[c] - known) / a[c * n + c];
    }
    Some(())
}

// ---------------------------------------------------------------------------------------------
// The likelihood
// ---------------------------------------------------------------------------------------------

/// The sum in twice the precision, which is how Stata adds the observations up.
fn total(values: &[f64]) -> f64 {
    let (mut sum, mut lost) = (0.0_f64, 0.0);
    for &value in values {
        let next = sum + value;
        let (large, small) = if sum.abs() >= value.abs() {
            (sum, value)
        } else {
            (value, sum)
        };
        lost += (large - next) + small;
        sum = next;
    }
    sum + lost
}

/// The log likelihood of the coefficients, the ARMA terms and sigma.
struct Model<'a> {
    /// The outcome by period, NaN where there is no observation, and the regressors.
    y: &'a [f64],
    x: &'a [f64],
    kx: usize,
    factors: &'a [Factor],
    /// How far each parameter moves for a derivative, relative to its usual step.
    scale: Vec<f64>,
    /// The largest `|parameter * gradient|` at which the fit may stop.
    gtol: f64,
    cancel: CancelToken,
}

impl Model<'_> {
    /// The log density of every observation, in the order of time.
    fn densities(&self, b: &[f64]) -> Option<Vec<f64>> {
        let (beta, rest) = b.split_at(self.kx);
        let (sigma, coefs) = rest.split_last()?;
        let mut filter = Filter::new(self.factors, coefs, *sigma)?;
        let mut out = Vec::with_capacity(self.y.len());
        for (t, y) in self.y.iter().enumerate() {
            let fit = self.x[t * self.kx..].iter().zip(beta);
            let u = y - fit.map(|(x, b)| x * b).sum::<f64>();
            let (mean, var) = filter.step((!y.is_nan()).then_some(u));
            if !y.is_nan() {
                let v = u - mean;
                out.push(-0.5 * ((2.0 * std::f64::consts::PI).ln() + var.ln() + v * v / var));
            }
        }
        out.iter().all(|l| l.is_finite()).then_some(out)
    }

    /// The step for the derivative of a parameter, and the densities below and above.
    ///
    /// Black-box: a step has to change the log likelihood by `1e-8` to `1e-7` of it, on the side
    /// below. The search for one starts at the last step for this parameter and goes to where the
    /// parabola through the last three points (the first one is 0) would be in the middle. All
    /// steps have single precision.
    fn sides(&self, b: &[f64], j: usize, f0: f64, start: f64) -> Option<Side> {
        let run = |by: f64| {
            let mut b = b.to_vec();
            b[j] += by;
            self.densities(&b)
        };
        let bound = |part: f64| (f0.abs() + part) * part;
        let (low, high) = (bound(1e-8), bound(1e-7));
        let aim = 0.5 * (low + high);
        let mut points = vec![(0.0, 0.0)];
        let mut h = start;
        for _ in 0..50 {
            let step = f64::from(h as f32);
            let below = run(-step)?;
            let change = (total(&below) - f0).abs();
            if (low..=high).contains(&change) {
                let side = |above| Side {
                    h,
                    step,
                    below,
                    above,
                };
                return run(step).map(side);
            }
            points.push((h, change));
            h = match points[..] {
                [.., p, q, r] => {
                    let slope = (q.1 - p.1) / (q.0 - p.0);
                    let bend = ((r.1 - q.1) / (r.0 - q.0) - slope) / (r.0 - p.0);
                    let linear = slope - bend * (p.0 + q.0);
                    let constant = p.1 - p.0 * (linear + bend * p.0);
                    let root = (linear * linear + 4.0 * bend * (aim - constant)).sqrt();
                    let roots = [root, -root].map(|root| (root - linear) / (2.0 * bend));
                    let roots = roots.into_iter().filter(|h| *h > 0.0 && h.is_finite());
                    let far = |root: &f64| (root - h).abs();
                    roots
                        .min_by(|p, q| far(p).total_cmp(&far(q)))
                        .unwrap_or(h * aim / change)
                }
                _ if change < low => 3.0 * h,
                _ => h / 3.0,
            };
        }
        None
    }
}

/// The densities at a step below and above a point.
struct Side {
    h: f64,
    step: f64,
    below: Vec<f64>,
    above: Vec<f64>,
}

impl OptEvaluator<SessionError> for Model<'_> {
    fn dim(&self) -> usize {
        self.scale.len()
    }

    fn eval(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, SessionError> {
        let mut out = EvalOutput {
            value: None,
            grad: None,
            hess: None,
            scores: None,
            opg: None,
        };
        let Some(own) = self.densities(b) else {
            return Ok(out);
        };
        let (f0, n, k) = (total(&own), own.len(), b.len());
        out.value = Some(f0);
        if todo == 0 {
            return Ok(out);
        }
        let mut sides: Vec<Side> = Vec::with_capacity(k);
        for j in 0..k {
            self.check_cancel()?;
            let unit = (b[j].abs() + 1e-3) * 1e-3;
            let Some(side) = self.sides(b, j, f0, self.scale[j] * unit) else {
                out.value = None;
                return Ok(out);
            };
            self.scale[j] = side.h / unit;
            sides.push(side);
        }
        let mut scores = vec![0.0; n * k];
        for (j, side) in sides.iter().enumerate() {
            for (i, (above, below)) in side.above.iter().zip(&side.below).enumerate() {
                scores[i * k + j] = (above - below) / (2.0 * side.step);
            }
        }
        let slope = |j: usize| {
            let own: Vec<f64> = scores[j..].iter().step_by(k).copied().collect();
            total(&own)
        };
        out.grad = Some((0..k).map(slope).collect());
        out.scores = Some((n, scores));
        if todo >= 2 {
            let ends = |side: &Side| [total(&side.below), total(&side.above)];
            let ends: Vec<[f64; 2]> = sides.iter().map(ends).collect();
            let both = |i: usize, j: usize, sign: f64| {
                let mut b = b.to_vec();
                b[i] += sign * sides[i].step;
                b[j] += sign * sides[j].step;
                self.densities(&b).map_or(f64::NAN, |own| total(&own))
            };
            let mut hess = vec![0.0; k * k];
            for j in 0..k {
                let ([below, above], h) = (ends[j], sides[j].step);
                hess[j * (k + 1)] = (above - 2.0 * f0 + below) / (h * h);
                for i in 0..j {
                    let single = 2.0 * f0 - below - above - ends[i][0] - ends[i][1];
                    let value =
                        (both(i, j, 1.0) + both(i, j, -1.0) + single) / (2.0 * h * sides[i].step);
                    hess[i * k + j] = value;
                    hess[j * k + i] = value;
                }
            }
            out.hess = Some(hess);
        }
        Ok(out)
    }

    /// Measured on 360 fits: Stata's last bits in the updates bring `arima` no closer to its results.
    fn exact_updates(&self) -> bool {
        false
    }

    fn settled(&self, b: &[f64], grad: &[f64]) -> bool {
        b.iter().zip(grad).all(|(b, g)| (b * g).abs() <= self.gtol)
    }

    fn has_grad(&self) -> bool {
        true
    }

    fn has_hess(&self) -> bool {
        true
    }

    fn has_scores(&self) -> bool {
        true
    }

    fn check_cancel(&self) -> Result<(), SessionError> {
        self.cancel.check()
    }
}

// ---------------------------------------------------------------------------------------------
// Starting values
// ---------------------------------------------------------------------------------------------

/// The regressors by period (NaN in a gap) that stay in the model; the constant is the last one.
///
/// Black-box: the raw products are swept, first with the constant and then always with the largest
/// one that is left, where the outcome takes part. A regressor that has at most `1e-9` of its raw
/// sum of squares left goes. The order of the operations decides which one of `a`, `b` and `a+b`
/// that is.
fn independent(y: &[f64], x: &[Vec<f64>], constant: bool) -> Vec<usize> {
    let all: Vec<&[f64]> = std::iter::once(y)
        .chain(x.iter().map(Vec::as_slice))
        .collect();
    let k = all.len();
    let at = |i: usize, j: usize| i.min(j) * k + i.max(j);
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        for j in i..k {
            let pairs = all[i].iter().zip(all[j]).filter(|(p, _)| !p.is_nan());
            a[at(i, j)] = pairs.map(|(p, q)| p * q).sum();
        }
    }
    let raw: Vec<f64> = (0..k).map(|i| a[at(i, i)]).collect();
    let (mut left, mut kept): (Vec<usize>, _) = ((0..k).collect(), Vec::new());
    let mut first = constant.then_some(k - 1);
    loop {
        let own = |i: usize| a[at(i, i)];
        let free = left.iter().copied().filter(|&i| own(i) > 1e-9 * raw[i]);
        let largest = free.reduce(|p, i| if own(i) > own(p) { i } else { p });
        let Some(p) = first.take().or(largest) else {
            break;
        };
        left.retain(|&i| i != p);
        kept.extend(p.checked_sub(1));
        for (from, &i) in left.iter().enumerate() {
            let share = a[at(i, p)] / a[at(p, p)];
            for &j in &left[from..] {
                a[at(i, j)] -= share * a[at(j, p)];
            }
        }
    }
    kept.sort_unstable();
    kept
}

/// A least-squares fit over the rows without a missing value.
struct Regression {
    coefs: Vec<f64>,
    /// Missing outside of these rows.
    residuals: Vec<f64>,
    /// The root of the mean square residual, or `None` with less than two rows.
    sigma: Option<f64>,
}

/// Regress `y` on the columns `x`. A column that depends on earlier ones gets a 0.
fn regress(y: &[f64], x: &[Vec<f64>]) -> Regression {
    let whole = |i: &usize| !y[*i].is_nan() && x.iter().all(|column| !column[*i].is_nan());
    let rows: Vec<usize> = (0..y.len()).filter(whole).collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let pick = |column: &[f64]| rows.iter().map(|&i| column[i]).collect::<Vec<f64>>();
    // Gram-Schmidt, where every column is cleared of the earlier ones twice.
    let mut basis: Vec<Option<Vec<f64>>> = Vec::with_capacity(x.len());
    let mut upper = vec![vec![0.0; x.len() + 1]; x.len()];
    let mut clear = |own: &mut [f64], at: usize, basis: &[Option<Vec<f64>>]| {
        for (q, row) in basis.iter().zip(&mut upper) {
            let Some(q) = q else { continue };
            let part = dot(q, own);
            own.iter_mut().zip(q).for_each(|(v, q)| *v -= part * q);
            row[at] += part;
        }
    };
    let mut sizes = Vec::with_capacity(x.len());
    for (at, column) in x.iter().enumerate() {
        let mut own = pick(column);
        let before = dot(&own, &own);
        clear(&mut own, at, &basis);
        clear(&mut own, at, &basis);
        let size = dot(&own, &own);
        let free = size > 1e-18 * before;
        sizes.push(size.sqrt());
        basis.push(free.then(|| own.iter().map(|v| v / size.sqrt()).collect()));
    }
    let mut rest = pick(y);
    let before = dot(&rest, &rest);
    clear(&mut rest, x.len(), &basis);
    clear(&mut rest, x.len(), &basis);
    if dot(&rest, &rest) <= 1e-26 * before {
        rest.fill(0.0);
    }
    let mut coefs = vec![0.0; x.len()];
    for at in (0..x.len()).rev() {
        if basis[at].is_some() {
            let known: f64 = (at + 1..x.len()).map(|j| upper[at][j] * coefs[j]).sum();
            coefs[at] = (upper[at][x.len()] - known) / sizes[at];
        }
    }
    let sigma = (rows.len() > 1).then(|| (dot(&rest, &rest) / rows.len() as f64).sqrt());
    let mut residuals = vec![f64::NAN; y.len()];
    rows.iter()
        .zip(rest)
        .for_each(|(&row, rest)| residuals[row] = rest);
    Regression {
        coefs,
        residuals,
        sigma,
    }
}

/// The starting values of the ARMA terms and sigma, from the residuals `u` of least squares by
/// period (NaN where there is no observation), whose root mean square is `sigma`.
///
/// Black-box: the terms of `ar()` and `ma()` come from a regression of the residuals on their lags
/// and on the lags of the errors of a long autoregression. The AR terms shrink until their sum is
/// at most .95, and each MA term stays within .95. Seasonal terms start at 0, and so do all when
/// that regression has less than two rows.
fn starting_values(u: &[f64], sigma: f64, factors: &[Factor]) -> Result<Vec<f64>, SessionError> {
    let terms: usize = factors.iter().map(|f| f.ar.len() + f.ma.len()).sum();
    let mut out = vec![0.0; terms];
    out.push(sigma);
    let Some(Factor { ar, ma, .. }) = factors.first().filter(|f| f.season == 1) else {
        return Ok(out);
    };
    let lagged = |values: &[f64], lag: usize| -> Vec<f64> {
        let at = |t: usize| t.checked_sub(lag).map_or(f64::NAN, |t| values[t]);
        (0..values.len()).map(at).collect()
    };
    let least = *ar.iter().chain(ma).min().unwrap_or(&1);
    let near = [u.to_vec(), lagged(u, least), lagged(u, least + 1)];
    let known = |t: &usize| near.iter().all(|values| !values[*t].is_nan());
    match (0..u.len()).filter(known).count() {
        0 => return Err(SessionError::runtime(2000, "no observations")),
        1 => return Err(SessionError::runtime(2001, "insufficient observations")),
        _ => {}
    }
    let mut x: Vec<Vec<f64>> = ar.iter().map(|&lag| lagged(u, lag)).collect();
    if !ma.is_empty() {
        // Black-box: the first of these (first lag, `m` lags) with `2m - 1` whole rows, or 6 lags.
        let fits = |&(first, m): &(usize, usize)| {
            let whole = |row: &&[f64]| !row[..m].iter().chain(row.last()).any(|v| v.is_nan());
            u.windows(first + m).filter(whole).count() + 1 >= 2 * m
        };
        let lengths = [(1, 31), (1, 26), (1, 21), (1, 16), (least, 11)];
        let (first, m) = lengths.into_iter().find(fits).unwrap_or((least, 6));
        let mut long: Vec<Vec<f64>> = (first..first + m).map(|lag| lagged(u, lag)).collect();
        long.push(vec![1.0; u.len()]);
        let errors = regress(u, &long).residuals;
        x.extend(ma.iter().map(|&lag| lagged(&errors, lag)));
    }
    let fit = regress(u, &x);
    if let Some(sigma) = fit.sigma {
        let (own_ar, own_ma) = fit.coefs.split_at(ar.len());
        let sum = own_ar.iter().sum::<f64>().abs();
        let shrink = if sum > 0.95 { 0.95 / sum } else { 1.0 };
        let ar = own_ar.iter().map(|v| v * shrink);
        let ma = own_ma.iter().map(|v| v.clamp(-0.95, 0.95));
        let pairs = out.iter_mut().zip(ar.chain(ma));
        pairs.for_each(|(out, v)| *out = v);
        out[terms] = sigma;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// The command
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct Options {
    factors: Vec<Factor>,
    /// How often `arima()` takes differences, and how often `sarima()` takes them over a season.
    diff: usize,
    seasonal: (usize, usize),
    constant: bool,
    vce: Option<VceSpec>,
    technique: Option<String>,
    config: OptConfig,
    gtol: f64,
    /// Whether `iterate()` tells where to stop: then it is no error not to converge.
    capped: bool,
    level: f64,
    /// Whether there is an option that changes the model, which a replay does not take.
    model: bool,
}

/// Lags have to be positive whole numbers in ascending order, orders only whole numbers from 0.
fn whole_numbers(option: &str, raw: &str, lags: bool) -> Result<Vec<usize>, SessionError> {
    let fail = |rc| SessionError::runtime(rc, format!("{option}({raw}) invalid"));
    let list = expand_numlist(&raw.replace(',', " "))?;
    if list.iter().any(|v| *v < f64::from(u8::from(lags))) {
        return Err(fail(125));
    }
    if list.iter().any(|v| v.fract() != 0.0) {
        return Err(fail(126));
    }
    if lags && list.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(fail(124));
    }
    Ok(list.iter().map(|v| *v as usize).collect())
}

impl Options {
    #[allow(clippy::too_many_lines)]
    fn read(raw: &str) -> Result<Self, SessionError> {
        let mut out = Self {
            constant: true,
            gtol: 0.05,
            level: DEFAULT_CONFIDENCE_LEVEL,
            ..Self::default()
        };
        // The lags by season, in the order of `ma()`, `mma()` and then `mar()`.
        let (mut plain, mut seasonal_ma, mut seasonal_ar) = (Factor::default(), vec![], vec![]);
        let mut given: Vec<String> = Vec::new();
        for OptionToken { name, arg, .. } in split_option_tokens(raw) {
            let word = name.as_str();
            let refused = || SessionError::runtime(198, format!("option {word} not allowed"));
            let deferred = || SessionError::not_implemented(format!("arima with {word}"));
            let number = |raw: &str| {
                let number = typed_number(raw.trim()).filter(|v| *v >= 0.0);
                number.ok_or_else(|| SessionError::runtime(198, format!("{word}() invalid")))
            };
            let orders = |raw: &str, count: usize| {
                let list = whole_numbers(word, raw, false)?;
                let wrong = |rc| SessionError::runtime(rc, format!("{word}({raw}) invalid"));
                match list.len() {
                    len if len < count => Err(wrong(122)),
                    len if len > count => Err(wrong(123)),
                    _ => Ok(list),
                }
            };
            let conflicts: &[&str] = match word {
                "ar" | "ma" => &["arima"],
                "arima" => &["ar", "ma"],
                "mar" | "mma" => &["sarima"],
                "sarima" => &["mar", "mma"],
                _ => &[],
            };
            let once = matches!(word, "ar" | "ma" | "arima" | "sarima" | "vce");
            let clash = |old: &String| conflicts.contains(&old.as_str()) || once && old == word;
            if given.iter().any(clash) {
                return Err(refused());
            }
            given.push(name.clone());
            let before = out.model;
            out.model = true;
            match (word, arg.as_deref()) {
                ("ar", Some(raw)) => plain.ar = whole_numbers(word, raw, true)?,
                ("ma", Some(raw)) => plain.ma = whole_numbers(word, raw, true)?,
                ("arima", Some(raw)) => {
                    let orders = orders(raw, 3)?;
                    (plain.ar, plain.ma) = ((1..=orders[0]).collect(), (1..=orders[2]).collect());
                    out.diff = orders[1];
                }
                ("sarima", Some(raw)) => {
                    let orders = orders(raw, 4)?;
                    let season = orders[3];
                    if season < 2 {
                        return Err(refused());
                    }
                    out.seasonal = (orders[1], season);
                    seasonal_ar.push((season, (1..=orders[0]).collect()));
                    seasonal_ma.push((season, (1..=orders[2]).collect()));
                }
                ("mar" | "mma", Some(raw)) => {
                    let (lags, season) = raw.rsplit_once(',').ok_or_else(refused)?;
                    let lags = whole_numbers(word, lags, true)?;
                    let season = whole_numbers(word, season, true)?;
                    let list = if word == "mar" {
                        &mut seasonal_ar
                    } else {
                        &mut seasonal_ma
                    };
                    let [season] = season[..] else {
                        return Err(refused());
                    };
                    if season < 2 || lags.is_empty() || list.iter().any(|(old, _)| *old == season) {
                        return Err(refused());
                    }
                    list.push((season, lags));
                }
                (_, None) if abbrev(word, "noconstant", 6) => out.constant = false,
                ("vce", Some(raw)) => {
                    let kind = parse_vce(raw).map_err(|_| refused())?;
                    match kind {
                        VceSpec::Oim | VceSpec::Opg | VceSpec::Robust => out.vce = Some(kind),
                        VceSpec::Cluster(_) => return Err(deferred()),
                        _ => return Err(refused()),
                    }
                }
                (_, None) if abbrev(word, "robust", 1) => out.vce = Some(VceSpec::Robust),
                ("hessian", None) => out.vce = Some(VceSpec::Oim),
                ("opg", None) => out.vce = Some(VceSpec::Opg),
                (_, Some(raw)) if abbrev(word, "technique", 4) => {
                    let list = raw.split_whitespace().collect::<Vec<_>>().join(" ");
                    let schedule = TechniqueSchedule::parse(&list).map_err(|_| refused())?;
                    out.config.schedule = schedule;
                    out.technique = Some(list).filter(|list| !list.is_empty());
                }
                (_, Some(raw)) if abbrev(word, "iterate", 3) => {
                    // Black-box: -1 is the default.
                    if raw.trim() != "-1" {
                        out.config.max_iter = number(raw)? as usize;
                        out.capped = true;
                    }
                }
                (_, Some(raw)) if abbrev(word, "tolerance", 3) => out.config.ptol = number(raw)?,
                (_, Some(raw)) if abbrev(word, "ltolerance", 4) => out.config.vtol = number(raw)?,
                (_, Some(raw)) if abbrev(word, "nrtolerance", 5) => {
                    out.config.nrtol = number(raw)?;
                }
                ("gtolerance", Some(raw)) => out.gtol = number(raw)?,
                ("nonrtolerance", None) => out.config.ignore_nrtol = true,
                (_, None) if abbrev(word, "diffuse", 2) => return Err(deferred()),
                (_, None) if abbrev(word, "difficult", 5) => {
                    out.config.singular_h = SingularHMethod::Hybrid;
                }
                ("condition" | "collinear", None)
                | ("p0" | "state0" | "from" | "constraints", Some(_)) => {
                    return Err(deferred());
                }
                (
                    "detail" | "savespace" | "nohead" | "vsquish" | "nolstretch" | "lstretch",
                    None,
                ) => {}
                (_, _) if is_level_option(word) => {
                    (out.level, out.model) = (parse_level_option(arg.as_deref())?, before);
                }
                (_, _) if abbrev(word, "noheader", 5) => return Err(refused()),
                (_, _) if is_ignorable_ml_option(word) => out.model = before,
                _ => return Err(refused()),
            }
        }
        if !plain.ar.is_empty() || !plain.ma.is_empty() {
            plain.season = 1;
            out.factors.push(plain);
        }
        // Black-box: the seasons of `mma()` come before those that only `mar()` has.
        for (season, ma) in seasonal_ma {
            let ar = Vec::new();
            out.factors.push(Factor { season, ar, ma });
        }
        for (season, ar) in seasonal_ar {
            match out.factors.iter_mut().find(|f| f.season == season) {
                Some(factor) => factor.ar = ar,
                None => out.factors.push(Factor {
                    season,
                    ar,
                    ma: Vec::new(),
                }),
            }
        }
        out.factors.retain(|f| !f.ar.is_empty() || !f.ma.is_empty());
        let (ar_max, ma_max) = degrees(&out.factors);
        if ar_max.max(ma_max + 1) > MAX_STATES {
            let text = format!("arima with lags beyond {MAX_STATES}");
            return Err(SessionError::not_implemented(text));
        }
        Ok(out)
    }

    fn vce(&self) -> VceSpec {
        self.vce.clone().unwrap_or(match &self.technique {
            None => VceSpec::Opg,
            Some(_) if self.config.schedule.is_single_bhhh() => VceSpec::Opg,
            Some(_) => VceSpec::Oim,
        })
    }
}

/// The name of a variable under the differences of the model.
fn differenced(
    session: &StataSession,
    name: &str,
    options: &Options,
) -> Result<TsVarRef, SessionError> {
    let plain = || TsVarRef {
        chain: TsChain::default(),
        var: name.to_string(),
    };
    let mut out = parse_ts_varname(name).unwrap_or_else(plain);
    let data = session.dataset();
    let at = resolve_ts_base_var_index(data, &out.var)?;
    out.var.clone_from(&data.variables()[at].name);
    out.chain.diff += options.diff as u32;
    let (times, season) = options.seasonal;
    let seasons = std::iter::repeat_n(season as u32, times);
    out.chain.seasonal.extend(seasons);
    Ok(out)
}

/// The observation of each period from the first to the last one, from the times of all of them.
fn time_axis(times: &[f64], delta: f64) -> Result<Vec<Option<usize>>, SessionError> {
    let first = times.iter().copied().fold(f64::INFINITY, f64::min);
    let last = times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let periods = ((last - first) / delta).round();
    if periods > 1e6 + 100.0 * times.len() as f64 {
        return Err(SessionError::not_implemented("arima over a gap this long"));
    }
    let mut axis = vec![None; periods as usize + 1];
    for (i, time) in times.iter().enumerate() {
        axis[((time - first) / delta).round() as usize] = Some(i);
    }
    Ok(axis)
}

/// The rows of one series, in the order of time.
struct Series {
    mask: Vec<bool>,
    times: Vec<f64>,
    panels: Vec<f64>,
    delta: f64,
}

/// Sort the data by time, and refuse rows (`mask`, before the sort) that are not from one series.
///
/// Black-box: the data stay sorted, also after an error. A time that occurs twice stops the
/// command, also outside of its rows.
fn one_series(session: &mut StataSession, mask: &[bool]) -> Result<Series, SessionError> {
    let [time, panel] = tsset_names(session);
    if time.is_empty() {
        return Err(time_not_set());
    }
    let (times, panels) = (numbers(session, &time)?, panel_numbers(session, &panel)?);
    let mut order: Vec<usize> = (0..mask.len()).collect();
    let by_time = |&a: &usize, &b: &usize| {
        let ids = panels[a].total_cmp(&panels[b]);
        ids.then(times[a].total_cmp(&times[b]))
    };
    order.sort_by(by_time);
    exec_sort(session, &format!("{panel} {time}"))?;
    let out = Series {
        mask: order.iter().map(|&i| mask[i]).collect(),
        times: order.iter().map(|&i| times[i]).collect(),
        panels: order.iter().map(|&i| panels[i]).collect(),
        delta: ts_delta(session.dataset()),
    };
    let same = |i: usize| out.panels[i].to_bits() == out.panels[i - 1].to_bits();
    let close = |i: usize| same(i) && out.times[i] - out.times[i - 1] < out.delta;
    if (1..mask.len()).any(close) {
        return Err(SessionError::runtime(451, "repeated time values in sample"));
    }
    if kept_panels(&out.panels, &out.mask).1 {
        return Err(not_one_panel());
    }
    Ok(out)
}

/// Execute `arima`.
pub(crate) fn exec_arima(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| fit(session, rest))
    })
}

#[allow(clippy::too_many_lines)]
fn fit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, raw) = split_options_relocated(rest)?;
    let options = Options::read(&raw)?;
    let last = session.active_estimation().map(|est| est.cmd.as_str());
    if main.trim().is_empty() && options.model && last == Some("arima") {
        return Err(SessionError::runtime(198, "invalid syntax"));
    }
    let display = DisplayOptions::default();
    if try_replay_cmd(session, "arima", &main, options.level, display)? {
        return Ok(());
    }
    let (body, weight) = extract_weight_clause_with_default(&main, WeightKind::Analytic)?;
    match weight.map(|weight| weight.kind) {
        None => {}
        Some(WeightKind::Importance) => {
            return Err(SessionError::not_implemented("arima with iweights"));
        }
        Some(_) => return Err(SessionError::runtime(101, "weights not allowed")),
    }
    let (names, _, _) = extract_if_in(&body)?;
    let names = names.trim();
    if names.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let qualifiers = &body.trim_start()[names.len()..];
    let [time, panel] = tsset_names(session);
    if time.is_empty() {
        return Err(time_not_set());
    }

    // The outcome and the regressors, with the differences of the model.
    let names = expand_plain_wildcards(session.dataset(), names)?;
    let (outcome, others) = split_first_var_token(&names)?;
    let outcome = differenced(session, &outcome, &options)?;
    let depvar = outcome.canonical_name();
    let mut regressors: Vec<String> = Vec::new();
    for term in &parse_factor_varlist(others)?.terms {
        let [
            FactorAtom::Continuous {
                var,
                omitted: false,
                ..
            },
        ] = &term.atoms[..]
        else {
            let text = "factor variables and interactions not allowed";
            return Err(SessionError::runtime(101, text));
        };
        let name = differenced(session, var, &options)?.canonical_name();
        // Black-box: a regressor that is listed twice, or is the outcome, does not count.
        if name != depvar && !regressors.contains(&name) {
            regressors.push(name);
        }
    }
    let list = format!("{depvar} {} {qualifiers}", regressors.join(" "));
    let spec = ModelDataSpec {
        eq_is_depvar: true,
        include_constant: options.constant,
        extra_numeric: std::slice::from_ref(&time),
        // Black-box: unlike in the other commands for one series, rows without a panel leave.
        extra_any: if panel.is_empty() {
            &[]
        } else {
            std::slice::from_ref(&panel)
        },
        allowed_weights: &[],
        deferred_weights: &[],
        has_depvar: true,
    };
    let data = match build_model_data(session, &list, &spec) {
        // A string variable has no numbers, so that it only leaves no observations.
        Err(e) if matches!(e.rc(), 109 | 2000 | 2001) => {
            one_series(session, &vec![false; session.dataset().n_obs()])?;
            return Err(SessionError::runtime(2000, "no observations"));
        }
        data => data?,
    };
    let n = data.sample.n_kept();
    let times = numbers(session, &time)?;
    let times: Vec<f64> = data.sample.kept_rows().iter().map(|&i| times[i]).collect();
    let Series { mask, delta, .. } = one_series(session, &data.sample.kept_mask())?;
    if n < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let axis = time_axis(&times, delta)?;
    let by_period = |values: &[f64]| -> Vec<f64> {
        let at = |i: &Option<usize>| i.map_or(f64::NAN, |i| values[i]);
        axis.iter().map(at).collect()
    };
    let y = by_period(&data.y);
    let columns = &data.expanded.full_columns;
    let columns: Vec<Vec<f64>> = columns.iter().map(|column| by_period(column)).collect();
    // Black-box: collinear regressors leave the model altogether.
    let kept = independent(&y, &columns, options.constant);
    let columns: Vec<Vec<f64>> = kept.iter().map(|&c| columns[c].clone()).collect();
    let kx = kept.len();
    let row = |t: usize| columns.iter().map(move |column| column[t]);
    let x: Vec<f64> = (0..axis.len()).flat_map(row).collect();

    let linear = regress(&y, &columns);
    let factors = &options.factors;
    let mut sigma = linear.sigma.unwrap_or(0.0);
    if kept.is_empty() {
        // Black-box: without regressors and constant, sigma starts at the standard deviation.
        let around_mean = regress(&y, &[vec![1.0; y.len()]]).sigma;
        sigma = around_mean.unwrap_or(0.0) * (n as f64 / (n - 1) as f64).sqrt();
    }
    if sigma == 0.0 {
        let rc = if factors.is_empty() { 1400 } else { 301 };
        return Err(SessionError::runtime(rc, "initial values not feasible"));
    }
    let mut start = linear.coefs;
    start.extend(starting_values(&linear.residuals, sigma, factors)?);

    let mut config = options.config.clone();
    if options.technique.is_none() {
        config.schedule = TechniqueSchedule::parse("bhhh 5 bfgs 10").unwrap_or_default();
    }
    let k = start.len();
    let mut model = Model {
        y: &y,
        x: &x,
        kx,
        factors,
        scale: vec![1.0; k],
        gtol: options.gtol,
        cancel: session.cancel_token().clone(),
    };
    let res = optimize_derivative(&mut model, &start, &config)?;
    if res.error_code != 0 {
        return Err(SessionError::runtime(res.return_code, res.error_text));
    }
    let failed = !res.converged && !options.capped;
    let vce = options.vce();
    let v = match (&vce, &res.scores, &res.v_opg) {
        (VceSpec::Opg, _, Some(v)) => v.clone(),
        (VceSpec::Robust, Some((n, scores)), _) => {
            sandwich_vce(&res.v_oim, k, scores, *n, None, false, None, *n as f64)
        }
        _ => res.v_oim.clone(),
    };
    let rank = sym_invsym_pivoted(&v, k, config.sweeps).1;

    // The names. Black-box: the equation has the plain name of the outcome.
    let mut design = data.expanded.spec;
    let mut at = 0..;
    design
        .columns
        .retain(|_| at.next().is_some_and(|c| kept.binary_search(&c).is_ok()));
    for column in &mut design.columns {
        column.stripe.0.clone_from(&outcome.var);
    }
    design.equation.clone_from(&outcome.var);
    let slope = |c: &FittedComponent| *c != FittedComponent::Constant;
    let slopes = |c: &usize| design.columns[*c].components.iter().any(slope);
    let covariates: Vec<usize> = (0..kx).filter(slopes).collect();
    let names = covariates.iter().map(|&c| &design.columns[c].stripe.1);
    let mut covariate_names: String = names.map(|name| format!(" {name}")).collect();
    if covariates.is_empty() {
        covariate_names.push_str("_NONE");
    }
    let own = [&depvar, "eq1"][usize::from(depvar != outcome.var)];
    let mut eqnames = vec![own.to_string(); kx];
    for factor in factors {
        let season = factor.season;
        let equation = match season {
            1 => "ARMA".to_string(),
            _ => format!("ARMA{season}"),
        };
        for (kind, lags) in [("ar", &factor.ar), ("ma", &factor.ma)] {
            for lag in lags {
                let term = format!("L{lag}.{kind}").replace("L1.", "L.");
                let column = aux_column_spec(&equation, &term);
                design.columns.push(column);
                eqnames.push(format!("{}{season}_terms", kind.to_uppercase()));
            }
        }
    }
    design.columns.push(aux_column_spec("sigma", "_cons"));
    eqnames.push("SIGMA".to_string());
    let stripes: Vec<_> = design.columns.iter().map(|c| c.stripe.clone()).collect();
    // Black-box: two equations of one name are an error when they are next to each other.
    let same = |(equation, _): &(String, String)| *equation == outcome.var;
    if kx > 0 && same(&stripes[kx]) {
        session.clear_estimation();
        let text = format!("two equations {}", outcome.var);
        return Err(SessionError::runtime(322, text));
    }
    if outcome.var != "sigma" && stripes[kx..].iter().any(same) {
        let text = format!("arima with an outcome named {}", outcome.var);
        return Err(SessionError::not_implemented(text));
    }
    let mut equations: Vec<&String> = stripes.iter().map(|(equation, _)| equation).collect();
    equations.dedup();

    let tested: Vec<usize> = covariates.iter().copied().chain(kx..k - 1).collect();
    let (chi2, df_m) = wald_invsym(&res.params, &v, k, &tested);
    let df_m = [df_m as f64, f64::NAN][usize::from(tested.is_empty())];
    // Black-box: `e(p)` belongs to the test of the regressors alone, if there is an equation.
    let own = [&covariates, &tested][usize::from(kx == 0)];
    let (alone, df_alone) = wald_invsym(&res.params, &v, k, own);
    let p = match own[..] {
        [] => f64::NAN,
        _ => chi2_tail(df_alone as f64, alone),
    };
    let ends = [f64::min, f64::max].map(|end| times.iter().copied().reduce(end).unwrap_or(0.0));
    let starts_gap = |pair: &&[Option<usize>]| pair[0].is_some() && pair[1].is_none();
    let gaps = axis.windows(2).filter(starts_gap).count();
    let (ar_max, ma_max) = degrees(factors);
    let mut scalars = BTreeMap::new();
    for (name, value) in [
        ("rc", if failed { 430.0 } else { 0.0 }),
        ("ll", res.value),
        ("converged", f64::from(u8::from(res.converged))),
        ("rank", rank as f64),
        ("k", k as f64),
        ("k_dv", 1.0),
        ("ic", res.iterations as f64),
        ("N", n as f64),
        ("k_eq_model", 1.0),
        ("sigma", res.params[k - 1]),
        ("p", p),
        ("df_m", df_m),
        ("chi2", chi2),
        ("k1", kx as f64),
        ("tmin", ends[0]),
        ("tmax", ends[1]),
        ("k_eq", equations.len() as f64),
        ("N_gaps", gaps as f64),
        ("ar_max", ar_max as f64),
        ("ma_max", ma_max as f64),
    ] {
        put(&mut scalars, name, value);
    }

    let words = |lags: &[usize]| {
        let words: Vec<String> = lags.iter().map(ToString::to_string).collect();
        words.join(" ")
    };
    let seasons: Vec<usize> = factors.iter().map(|f| f.season).collect();
    let mut macros = BTreeMap::new();
    let mut lists = [("ar", 0), ("ma", 0)];
    for factor in factors {
        for ((kind, count), lags) in lists.iter_mut().zip([&factor.ar, &factor.ma]) {
            let (name, text) = match factor.season {
                1 => (kind.to_string(), words(lags)),
                season => {
                    *count += usize::from(!lags.is_empty());
                    (
                        format!("m{kind}{count}"),
                        format!("{}, {season}", words(lags)),
                    )
                }
            };
            if !lags.is_empty() {
                macros.insert(name, text);
            }
        }
    }
    let variable = session.dataset().variable(&time);
    let format = variable.map_or_else(String::new, |v| v.display_format.clone());
    let as_time = |time| {
        let text = format_display(StataNum::from_f64(time), &format);
        text.unwrap_or_default().trim().to_string()
    };
    let schedule = &config.schedule.entries;
    let techniques: Vec<&str> = schedule.iter().map(|(t, _)| t.as_str()).collect();
    let steps: Vec<usize> = schedule.iter().map(|(_, steps)| *steps).collect();
    let tech_steps = [String::new(), words(&steps)][usize::from(steps.len() > 1)].clone();
    let robust = vce == VceSpec::Robust;
    let vcetype = match vce {
        VceSpec::Opg => "OPG",
        VceSpec::Robust => "Semirobust",
        _ => "OIM",
    };
    let criterion = ["log likelihood", "log pseudolikelihood"][usize::from(robust)];
    for (name, text) in [
        ("cmd", "arima"),
        ("cmdline", format!("arima {}", rest.trim()).as_str()),
        ("timevar", &time),
        ("tsfmt", &format),
        ("k_aux", "1"),
        ("predict", "arima_p"),
        ("estat_cmd", "arima_estat"),
        ("covariates", &covariate_names),
        ("marginsnotok", "stdp mse Residuals YResiduals"),
        ("marginsok", "xb y default"),
        ("eqnames", &eqnames.join(" ")),
        ("seasons", &words(&seasons)),
        ("tmins", &as_time(ends[0])),
        ("tmaxs", &as_time(ends[1])),
        ("chi2type", "Wald"),
        ("vcetype", vcetype),
        ("vce", vce.stata_name()),
        ("opt", "ml"),
        ("title", "ARIMA regression"),
        ("depvar", &depvar),
        ("ml_method", "rdu0"),
        ("user", "arima_dr"),
        ("crittype", criterion),
        ("tech", options.technique.as_deref().unwrap_or("")),
        ("technique", &techniques.join(" ")),
        ("tech_steps", &tech_steps),
        ("properties", "b V"),
    ] {
        if !text.is_empty() {
            put_macros(&mut macros, &[(name, text)]);
        }
    }

    // Black-box: sigma has the class of a variance.
    let mut classes = vec![0.0; k];
    classes[k - 1] = 100.0;
    let mut classes = row_matrix(&classes);
    classes.col_stripes.clone_from(&stripes);
    let mut log = res.ilog[res.ilog.len().saturating_sub(20)..].to_vec();
    log.resize(20, 0.0);
    let mut extra_matrices = BTreeMap::from([
        ("b_pclass".to_string(), classes),
        ("gradient".to_string(), row_matrix(&res.grad)),
        ("ilog".to_string(), row_matrix(&log)),
    ]);
    if robust {
        let cells = res.v_oim.into_iter().map(MatrixCell::Finite).collect();
        let names = (1..=k).map(|i| (format!("eq{i}"), "_cons".to_string()));
        let names: Vec<_> = names.collect();
        let v_model = StataMatrix::new(k, k, names.clone(), names, cells);
        extra_matrices.insert("V_modelbased".to_string(), v_model);
    }
    let result = EstimationResult {
        cmd: "arima".to_string(),
        depvar,
        title: "ARIMA regression".to_string(),
        stripes,
        b: res.params,
        v,
        scalars,
        macros,
        extra_matrices,
        esample: mask,
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Unsupported,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_owned_with_display(session, options.level, display)?;
    if failed {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// predict
// ---------------------------------------------------------------------------------------------

/// The statistics of `predict` and their labels.
const STATISTICS: [(&str, usize, &str); 6] = [
    ("xb", 2, "xb prediction"),
    ("y", 1, "y prediction"),
    ("residuals", 1, "residual"),
    ("yresiduals", 2, "y residual"),
    ("mse", 3, "MSE of xb"),
    ("stdp", 4, "S.E. of the prediction"),
];

/// Execute `predict [type] newvar [if] [in] [, statistic dynamic(t) t0(t) structural]`.
///
/// Black-box: the filter runs over the rows of `if` and `in`, also where they are not in the
/// estimation sample. From the time of `dynamic()` on it takes no more values, and before the time
/// of `t0()` there are no predictions.
pub(crate) fn predict_arima(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let columns = est.design.columns.iter().flat_map(|c| &c.components);
    let mut names = vec![est.depvar.clone()];
    names.extend(columns.filter_map(|component| match component {
        FittedComponent::Continuous { var, .. } => Some(var.clone()),
        _ => None,
    }));
    with_ts_columns(session, false, |session| {
        let (values, name, storage, label) = predictions(session, est, &names, rest)?;
        add_prediction_variable(session, &name, storage, &values, &label)?;
        Ok(())
    })
}

type Predictions = (Vec<Option<f64>>, String, StataStorageType, String);

#[allow(clippy::too_many_lines)]
fn predictions(
    session: &mut StataSession,
    est: &EstimationResult,
    names: &[String],
    rest: &str,
) -> Result<Predictions, SessionError> {
    let (main, raw) = split_options(rest);
    let (mut chosen, mut structural, mut equation) = (None, false, false);
    let (mut dynamic, mut from) = (None, None);
    for OptionToken { name, arg, .. } in split_option_tokens(raw) {
        let word = name.as_str();
        let refused = || SessionError::runtime(198, format!("option {word} not allowed"));
        let time = |raw: &str| match eval_scalar_expr(session, raw)? {
            StataScalar::Float(time) => Ok((time, raw.trim().to_string())),
            _ => Err(SessionError::not_implemented(format!("{word}({raw})"))),
        };
        let statistic = STATISTICS
            .iter()
            .find(|(full, min, _)| abbrev(word, full, *min));
        match (statistic, arg.as_deref()) {
            (Some(own), None) if chosen.is_none() => chosen = Some(own),
            (None, None) if abbrev(word, "structural", 2) => structural = true,
            (None, Some(raw)) if abbrev(word, "dynamic", 1) => dynamic = Some(time(raw)?),
            (None, Some(raw)) if abbrev(word, "t0", 1) => from = Some(time(raw)?),
            (None, Some(raw)) if abbrev(word, "equation", 2) => {
                let raw = raw.trim();
                equation = raw == est.design.equation || raw == "#1";
                if !equation {
                    // Black-box: the equations of the lags have no variables to predict from.
                    let rc = match est.stripes.iter().any(|(name, _)| name == raw) {
                        _ if raw == "sigma" || raw.starts_with('#') => 199,
                        true => 111,
                        false => 303,
                    };
                    let text = format!("predict, equation({raw}) after arima");
                    return Err(SessionError::runtime(rc, text));
                }
            }
            _ => return Err(refused()),
        }
    }
    let (statistic, _, title) = chosen.unwrap_or(&STATISTICS[0]);
    let undo = statistic.starts_with('y');
    let linear = equation || *statistic == "stdp";
    let alone =
        matches!(*statistic, "xb" | "stdp") && dynamic.is_none() && from.is_none() && !structural;
    // Black-box: a time between two whole numbers is only for the predictions without `y`.
    let whole = |(time, _): &(f64, String)| !undo || time.fract() == 0.0;
    if linear && !alone || !dynamic.as_ref().is_none_or(whole) {
        return Err(SessionError::runtime(198, "options do not go together"));
    }
    let (head, mask) = predict_head_and_mask(session, main)?;
    let default_type = session.default_numeric_type();
    let vars = parse_predict_targets(session, &head, 1, default_type)?.vars;
    let [(name, storage)] = &vars[..] else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let series = one_series(session, &mask)?;
    let (mask, times, panels, delta) = (series.mask, series.times, series.panels, series.delta);
    materialize_ts_columns(session, names)?;
    // The columns of the regressors: another equation can have the same name.
    let k = est.b.len();
    let kx = est.scalars.get("k1").map_or(0, |kx| match kx {
        StataScalar::Float(kx) => (*kx as usize).min(k - 1),
        _ => 0,
    });
    let mut design = est.design.clone();
    design.columns.truncate(kx);
    let (design, eq) = (&design, est.design.equation.as_str());
    let n = mask.len();
    let mut out = vec![None; n];
    if linear && kx == 0 {
        let text = "this prediction after arima without regressors and constant";
        return Err(SessionError::not_implemented(text));
    }
    if linear {
        for row in (0..n).filter(|&row| mask[row]) {
            out[row] = match *statistic {
                "stdp" => eval_equation_stdp(design, &est.v, k, eq, session, row)?,
                _ => eval_equation_xb(design, &est.b, eq, session, row)?,
            };
        }
        let title = [title, "Linear prediction"][usize::from(*statistic == "xb")];
        return Ok((out, name.clone(), *storage, title.to_string()));
    }

    let terms = &est.stripes[kx..k - 1];
    let plain = terms.iter().any(|(equation, _)| equation == "ARMA");
    let kind = match (&dynamic, structural) {
        (Some((_, raw)), true) => format!("structural dyn({raw})"),
        (Some((_, raw)), false) => format!("dyn({raw})"),
        (None, true) if plain && *statistic == "mse" => "structural ".to_string(),
        (None, true) => "structural one-step".to_string(),
        (None, false) => "one-step".to_string(),
    };
    let start = from
        .as_ref()
        .map_or_else(String::new, |(_, raw)| format!(" t0({raw})"));
    let label = format!("{title}, {kind}{start}");

    // The periods, counted from the first row that is predicted.
    let used: Vec<usize> = (0..n).filter(|&i| mask[i] && !times[i].is_nan()).collect();
    let Some(&any) = used.first() else {
        return Ok((out, name.clone(), *storage, label));
    };
    let first = used.iter().map(|&i| times[i]).fold(f64::INFINITY, f64::min);
    let period = |time: f64| ((time - first) / delta).round() as i64;
    // Black-box: a time between two periods stands for the later one.
    let not_before = |time: f64| ((time - first) / delta - 1e-9).ceil() as i64;
    let axis = time_axis(&used.iter().map(|&i| times[i]).collect::<Vec<_>>(), delta)?;
    let begin = from
        .as_ref()
        .map_or(0, |(time, _)| not_before(*time).max(0));
    let stop = dynamic
        .as_ref()
        .map_or(i64::MAX, |(time, _)| not_before(*time));

    // The process of the disturbances.
    let mut factors: Vec<Factor> = Vec::new();
    for (equation, term) in terms {
        let season = equation.trim_start_matches("ARMA").parse().unwrap_or(1);
        let (lag, kind) = term
            .trim_start_matches('L')
            .split_once('.')
            .unwrap_or_default();
        let lag = lag.parse().unwrap_or(1);
        if factors.last().is_none_or(|f| f.season != season) {
            factors.push(Factor {
                season,
                ..Factor::default()
            });
        }
        match factors.last_mut() {
            Some(factor) if kind == "ar" => factor.ar.push(lag),
            Some(factor) => factor.ma.push(lag),
            None => {}
        }
    }
    let filter = Filter::new(&factors, &est.b[kx..k - 1], est.b[k - 1]);
    let mut filter =
        filter.ok_or_else(|| SessionError::runtime(504, "matrix has missing values"))?;
    // Black-box: without `ar()` and `ma()` the option changes nothing.
    let structural = structural && plain;

    let outcome = &names[0];
    let operators = |name: &String| {
        parse_ts_varname(name).unwrap_or_else(|| TsVarRef {
            chain: TsChain::default(),
            var: name.clone(),
        })
    };
    let base = operators(outcome);
    // From `dynamic()` on Stata also computes such regressors from its predictions.
    let recursive = names[1..]
        .iter()
        .any(|name| operators(name).var == base.var);
    if undo && base.chain.shift != 0 || recursive && dynamic.is_some() && *statistic != "mse" {
        let text = format!("this prediction after arima {}", names.join(" "));
        return Err(SessionError::not_implemented(text));
    }
    let levels = numbers(session, &base.var)?;
    let outcomes = numbers(session, outcome)?;
    // Black-box: the differences are undone one by one, the longest season last. The rows that are
    // not predicted keep the observed values of every one of them.
    let mut steps = base.chain.seasonal;
    steps.sort_unstable();
    steps.splice(0..0, std::iter::repeat_n(1, base.chain.diff as usize));
    let mut past: Vec<HashMap<i64, f64>> = Vec::new();
    if undo {
        let own = |i: &usize| !times[*i].is_nan() && panels[*i].to_bits() == panels[any].to_bits();
        let observed = (0..n).filter(own).map(|i| (period(times[i]), levels[i]));
        let mut level: HashMap<i64, f64> = observed.collect();
        for &step in steps.iter().rev() {
            let lag = |at: &i64| level.get(&(at - i64::from(step))).unwrap_or(&f64::NAN);
            let next = level.iter().map(|(at, value)| (*at, value - lag(at)));
            let next = next.collect();
            past.insert(0, std::mem::replace(&mut level, next));
        }
    }

    // Black-box: a gap moves the process on, but not one just before the first row of `dynamic()`.
    let (mut gap, mut forecasts) = (0, false);
    for (at, row) in (0..).zip(&axis).filter(|(at, _)| *at >= begin) {
        let Some(row) = row.map(|i| used[i]) else {
            gap += 1;
            continue;
        };
        if !structural && (at < stop || forecasts) {
            for _ in 0..gap {
                filter.step(None);
            }
        }
        (gap, forecasts) = (0, at >= stop);
        let xb = eval_equation_xb(design, &est.b, eq, session, row)?.unwrap_or(f64::NAN);
        let u = outcomes[row] - xb;
        let start = structural.then(|| filter.clone());
        let (mean, var) = filter.step(Some(u).filter(|u| !u.is_nan() && at < stop && !structural));
        if let Some(start) = start {
            filter = start;
        }
        let mut fit = xb + mean;
        for (&step, level) in steps.iter().zip(&mut past) {
            fit += level.get(&(at - i64::from(step))).unwrap_or(&f64::NAN);
            if at >= stop {
                level.insert(at, fit);
            }
        }
        let value = match *statistic {
            "residuals" => outcomes[row] - fit,
            "yresiduals" => levels[row] - fit,
            "mse" => var,
            _ => fit,
        };
        out[row] = Some(value).filter(|v| v.is_finite());
    }
    Ok((out, name.clone(), *storage, label))
}
