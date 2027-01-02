//! `stcox, shared()`: the records of a group share a gamma frailty with mean 1 and variance `theta`.
//!
//! For a given `theta`, the coefficients and the log frailties `nu` of the groups maximize the partial
//! likelihood plus a penalty (Therneau and Grambsch 2000, chapter 9). The maximum over them is the
//! profile likelihood of `theta`. Black-box: Stata 19.5 takes the variance of the coefficients from the
//! information of coefficients and frailties at the estimate of `theta`, which it treats as known.

use super::{
    CellKey, CoxProblem, FailTime, OuterSums, Ties, Twofold, cell_key, data_of, squares_of_rows,
    sym_invsym_pivoted,
};
use crate::dataset::StataNum;
use crate::estimation::mixed_effects::{cholesky_lower, cholesky_solve};
use crate::estimation::result::{AbsorbedFeRows, AregSampleSignature, EstimationResult};
use crate::session::{CancelToken, SessionError, StataSession};

pub(super) struct Shared<'a> {
    problem: &'a CoxProblem,
    p: usize,
    /// Per record.
    group: &'a [usize],
    /// Failures per group.
    deaths: Vec<f64>,
    times: Vec<FailTime>,
    /// The records by the time at which they end and start, the last one first.
    by_end: Vec<usize>,
    by_start: Vec<usize>,
}

/// The maximum for one `theta`.
#[derive(Clone)]
pub(super) struct Maximum {
    pub(super) b: Vec<f64>,
    pub(super) nu: Vec<f64>,
    pub(super) ll: f64,
    pub(super) v: Vec<f64>,
}

pub(super) struct FrailtyFit {
    pub(super) at: Maximum,
    pub(super) theta: f64,
    pub(super) se: f64,
}

struct Derivs {
    ll: f64,
    /// By the coefficients, then by the frailties.
    grad: Vec<f64>,
    neg_h: Vec<f64>,
}

fn no_end() -> SessionError {
    SessionError::runtime(430, "convergence not achieved")
}

impl<'a> Shared<'a> {
    pub(super) fn new(problem: &'a CoxProblem, group: &'a [usize], groups: usize) -> Self {
        let rows: Vec<usize> = (0..problem.t.len()).collect();
        let last_first = |time: &[f64]| {
            let mut order = rows.clone();
            order.sort_by(|&i, &j| time[j].total_cmp(&time[i]));
            order
        };
        let mut deaths = vec![0.0; groups];
        for &i in rows.iter().filter(|&&i| problem.d[i]) {
            deaths[group[i]] += 1.0;
        }
        Self {
            problem,
            p: problem.p_main,
            group,
            deaths,
            times: problem.fail_times(&rows),
            by_end: last_first(&problem.t),
            by_start: last_first(&problem.t0),
        }
    }

    /// The partial likelihood with a coefficient for each group, and its derivatives.
    fn evaluate(&self, b: &[f64], nu: &[f64]) -> Derivs {
        let Self { problem, p, .. } = *self;
        let (n, q) = (self.group.len(), p + nu.len());
        let row = |i: usize| &problem.x[i * p..][..p];
        let index = |i: usize| problem.eta_main(i, b) + nu[self.group[i]];
        let eta: Vec<f64> = (0..n).map(index).collect();
        let top = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let hazard: Vec<f64> = eta.iter().map(|eta| (eta - top).exp()).collect();

        // The sums over a risk set: of the hazards, of those times the covariates, and by group.
        let add = |sums: &mut [Twofold], i: usize, sign: f64| {
            let r = sign * hazard[i];
            sums[q] = sums[q].plus(Twofold::product(r, 1.0));
            for (sum, x) in sums.iter_mut().zip(row(i)) {
                *sum = sum.plus(Twofold::product(r, *x));
            }
            let own = &mut sums[p + self.group[i]];
            *own = own.plus(Twofold::product(r, 1.0));
        };
        let mut sums = vec![Twofold::default(); q + 1];
        let mut failing = sums.clone();
        let mut ends = self.by_end.iter().peekable();
        let mut starts = self.by_start.iter().peekable();
        let mut squares = OuterSums::square(q, problem.threads);
        let mut mean = vec![0.0; q];
        // The hazard at each failure time, and how much less of it the failing records have.
        let mut steps = vec![Twofold::default(); self.times.len()];
        let mut less = vec![0.0; n];
        let mut ll = 0.0;
        for (time, step) in self.times.iter().zip(&mut steps).rev() {
            while let Some(&i) = ends.next_if(|&&i| problem.t[i] >= time.time) {
                add(&mut sums, i, 1.0);
            }
            while let Some(&i) = starts.next_if(|&&i| problem.t0[i] >= time.time) {
                add(&mut sums, i, -1.0);
            }
            let m = time.deaths.len();
            ll += time.deaths.iter().map(|&i| eta[i] - top).sum::<f64>();
            if problem.ties == Ties::Breslow || m == 1 {
                let total = sums[q].value();
                let means = mean.iter_mut().zip(&sums);
                means.for_each(|(mean, sum)| *mean = sum.value() / total);
                squares.add(-(m as f64), &mean);
                *step = Twofold::of(m as f64 / total);
                ll -= m as f64 * total.ln();
                continue;
            }
            failing.fill(Twofold::default());
            time.deaths.iter().for_each(|&i| add(&mut failing, i, 1.0));
            let mut reduced = 0.0;
            for k in 0..m {
                let share = k as f64 / m as f64;
                let rest = |a: usize| sums[a].minus(failing[a].times(share)).value();
                let total = rest(q);
                let means = mean.iter_mut().enumerate();
                means.for_each(|(a, mean)| *mean = rest(a) / total);
                squares.add(-1.0, &mean);
                *step = step.plus(Twofold::of(1.0 / total));
                reduced += share / total;
                ll -= total.ln();
            }
            time.deaths.iter().for_each(|&i| less[i] = reduced);
        }
        let mut neg_h = squares.finish();

        // The other part of the information: every record counts as the failures expected of it.
        // The hazard of late times can be far below that of the first ones, so the sums over all earlier
        // times need more digits than a plain number has.
        for k in 1..steps.len() {
            steps[k] = steps[k].plus(steps[k - 1]);
        }
        let until = |time: f64| match self.times.partition_point(|at| at.time <= time) {
            0 => Twofold::default(),
            k => steps[k - 1],
        };
        let expected = |i: usize| {
            let sum = until(problem.t[i]).minus(until(problem.t0[i])).value();
            hazard[i] * (sum - less[i])
        };
        let expected: Vec<f64> = (0..n).map(expected).collect();
        let main = squares_of_rows(&problem.x, p, |i| expected[i], problem.threads);
        for a in 0..p {
            let cells = neg_h[a * q..][..p].iter_mut().zip(&main[a * p..][..p]);
            cells.for_each(|(h, m)| *h += m);
        }
        let mut grad = vec![0.0; q];
        for (i, expected) in expected.iter().enumerate() {
            let own = p + self.group[i];
            let rest = f64::from(u8::from(problem.d[i])) - expected;
            for (a, x) in row(i).iter().enumerate() {
                grad[a] += rest * x;
                neg_h[a * q + own] += expected * x;
                neg_h[own * q + a] += expected * x;
            }
            grad[own] += rest;
            neg_h[own * (q + 1)] += expected;
        }
        Derivs { ll, grad, neg_h }
    }

    /// What the frailties add to the likelihood, without a loss of digits for a small `theta`.
    fn penalty(&self, nu: &[f64], theta: f64) -> f64 {
        let own = |(nu, d): (&f64, &f64)| {
            let ties: f64 = (1..*d as usize).map(|j| (j as f64 * theta).ln_1p()).sum();
            (nu - nu.exp_m1()) / theta + d - (theta.recip() + d) * (d * theta).ln_1p() + ties
        };
        nu.iter().zip(&self.deaths).map(own).sum()
    }

    /// The derivative of the profile likelihood by `theta`: that of the penalty.
    fn slope(&self, nu: &[f64], theta: f64) -> f64 {
        let own = |(nu, d): (&f64, &f64)| {
            let ties = (1..*d as usize).map(|j| j as f64 / (1.0 + j as f64 * theta));
            let rest = (nu.exp_m1() - nu) + ((d * theta).ln_1p() - d * theta);
            rest / (theta * theta) + ties.sum::<f64>()
        };
        nu.iter().zip(&self.deaths).map(own).sum()
    }

    /// The maximum for `theta`, by Newton steps from `start`.
    fn maximize(
        &self,
        theta: f64,
        start: &Maximum,
        cancel: &CancelToken,
    ) -> Result<Maximum, SessionError> {
        let (p, g) = (self.p, self.deaths.len());
        let q = p + g;
        let mut at = start.clone();
        at.ll = f64::NEG_INFINITY;
        let mut step = vec![0.0; q];
        let mut last = false;
        for _ in 0..100 {
            cancel.check()?;
            let moved = |from: &[f64], step: &[f64]| -> Vec<f64> {
                from.iter().zip(step).map(|(b, s)| b + s).collect()
            };
            let (mut b, mut nu, mut derivs);
            let mut halvings = 0;
            loop {
                (b, nu) = (moved(&at.b, &step[..p]), moved(&at.nu, &step[p..]));
                derivs = self.evaluate(&b, &nu);
                derivs.ll += self.penalty(&nu, theta);
                if derivs.ll >= at.ll - 1e-10 * at.ll.abs() {
                    break;
                }
                halvings += 1;
                if halvings > 40 {
                    return Err(no_end());
                }
                step.iter_mut().for_each(|s| *s *= 0.5);
            }
            let Derivs {
                ll,
                mut grad,
                mut neg_h,
            } = derivs;
            for (k, nu) in nu.iter().enumerate() {
                grad[p + k] -= nu.exp_m1() / theta;
                neg_h[(p + k) * (q + 1)] += nu.exp() / theta;
            }
            // Without the frailties: what is left of the information of the coefficients.
            let block =
                |rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| -> Vec<f64> {
                    let row = |a: usize| &neg_h[a * q..][columns.clone()];
                    rows.flat_map(row).copied().collect()
                };
            let factor = cholesky_lower(&block(p..q, p..q), g).ok_or_else(no_end)?;
            let cross = block(0..p, p..q);
            let solve = |rhs: &[f64]| cholesky_solve(&factor, rhs, g);
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let solved: Vec<Vec<f64>> = cross.chunks_exact(g).map(solve).collect();
            let mut left = block(0..p, 0..p);
            let mut rest = grad[..p].to_vec();
            for (a, solved) in solved.iter().enumerate() {
                rest[a] -= dot(solved, &grad[p..]);
                for (c, cross) in cross.chunks_exact(g).enumerate() {
                    left[a * p + c] -= dot(solved, cross);
                }
            }
            super::symmetrize(&mut left, p);
            let (v, _) = sym_invsym_pivoted(&left, p);
            at = Maximum { b, nu, ll, v };
            if last {
                return Ok(at);
            }
            let by_b: Vec<f64> = (0..p).map(|a| dot(&at.v[a * p..][..p], &rest)).collect();
            let mut by_nu = solve(&grad[p..]);
            for (solved, step) in solved.iter().zip(&by_b) {
                by_nu
                    .iter_mut()
                    .zip(solved)
                    .for_each(|(n, s)| *n -= s * step);
            }
            step = by_b;
            step.extend(by_nu);
            let size = step.iter().fold(0.0, |most: f64, s| most.max(s.abs()));
            if !size.is_finite() {
                return Err(no_end());
            }
            last = size < 1e-6;
        }
        Err(no_end())
    }

    /// The fit, with `cox` as the one without frailties.
    ///
    /// Black-box: Stata looks for `theta` from 1 on. If the likelihood grows all the way down to 0, it
    /// ends with a `theta` like 1e-16 and the fit without frailties, or with r(430): the rounding of
    /// the last digits decides. Here such a fit has a `theta` of 0.
    pub(super) fn fit(
        &self,
        cox: Maximum,
        cancel: &CancelToken,
    ) -> Result<FrailtyFit, SessionError> {
        let mut near = cox.clone();
        let mut slope = |theta: f64| -> Result<(f64, Maximum), SessionError> {
            near = self.maximize(theta, &near, cancel)?;
            Ok((self.slope(&near.nu, theta), near.clone()))
        };
        // The places of `ln(theta)` where the likelihood still grows and where it falls.
        let (mut low, mut high) = (None, None);
        let mut s = 0.0;
        while low.is_none() || high.is_none() {
            let (up, _) = slope(f64::exp(s))?;
            let at = Some((s, up * f64::exp(s)));
            if up > 0.0 {
                (low, s) = (at, s + 1.0);
            } else {
                (high, s) = (at, s - 1.0);
            }
            if s < -16.0 {
                let (theta, se) = (0.0, 0.0);
                return Ok(FrailtyFit { at: cox, theta, se });
            }
            if s > 10.0 {
                return Err(no_end());
            }
        }
        let ((mut low, mut up), (mut high, mut down)) = low.zip(high).ok_or_else(no_end)?;
        let mut grew = None;
        for _ in 0..60 {
            if high - low < 1e-10 {
                break;
            }
            // False position; an end that stays twice counts for half (Illinois).
            s = (low * down - high * up) / (down - up);
            if !(s > low && s < high) {
                s = 0.5 * (low + high);
            }
            let here = slope(f64::exp(s))?.0 * f64::exp(s);
            let before = if here > 0.0 { low } else { high };
            let half = if grew.replace(here > 0.0) == Some(here > 0.0) {
                0.5
            } else {
                1.0
            };
            if here > 0.0 {
                (low, up, down) = (s, here, down * half);
            } else {
                (high, down, up) = (s, here, up * half);
            }
            if here == 0.0 || (s - before).abs() < 1e-10 {
                break;
            }
        }
        let theta = s.exp();
        let h = 1e-4 * theta;
        let curvature = (slope(theta - h)?.0 - slope(theta + h)?.0) / (2.0 * h);
        let (_, at) = slope(theta)?;
        let se = curvature.sqrt().recip();
        Ok(FrailtyFit { at, theta, se })
    }
}

/// Checks that the data are still those of `stcox`. Gives the log frailty of each row in the sample,
/// `None` without `shared()`.
///
/// Black-box Stata 19.5: in the risk sets of residuals, baseline functions and `estat phtest` it counts
/// like an offset. Changed data are r(459), a variable that is gone r(111).
pub(in crate::estimation) fn of_rows(
    session: &StataSession,
    est: &EstimationResult,
    sample: &[bool],
) -> Result<Option<Vec<f64>>, SessionError> {
    let changed = || SessionError::runtime(459, "data have changed since estimation");
    if let Some(taken) = &est.areg_sample_signature
        && signature(session, est, sample)? != *taken
    {
        return Err(changed());
    }
    if !est.macros.contains_key("shared") {
        return Ok(None);
    }
    let effects = est.absorbed_fe.first().ok_or_else(changed)?;
    let effects = AbsorbedFeRows::new(effects, session.dataset());
    let mut rows = vec![0.0; sample.len()];
    for (row, nu) in rows.iter_mut().enumerate().filter(|(row, _)| sample[*row]) {
        *nu = effects.evaluate_row(row)?.ok_or_else(changed)?;
    }
    Ok(Some(rows))
}

/// Tells whether the sample still holds the numbers of the fit, in any order.
///
/// Black-box Stata 19.5: the variables of `e(datasignaturevars)` and the weight count, each on its own
/// (values that two records swap are not seen), with their storage types.
pub(super) fn signature(
    session: &StataSession,
    est: &EstimationResult,
    sample: &[bool],
) -> Result<AregSampleSignature, SessionError> {
    let mix = |hash: u64, word: u64| {
        let hash = (hash ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        hash ^ (hash >> 32)
    };
    let listed = est.macros.get("datasignaturevars").into_iter();
    let weight = est
        .macros
        .get("wexp")
        .map(|text| text.trim_matches([' ', '=']));
    let (mut hash_sum, mut hash_xor) = (0_u64, 0_u64);
    for name in listed
        .flat_map(|names| names.split_whitespace())
        .chain(weight)
    {
        // The data hold `x`, not `L.x`.
        let name = name.rsplit('.').next().unwrap_or(name);
        let data = data_of(session, name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        let kind = format!("{:?}", data.storage_type());
        let kind = kind.bytes().fold(0, |hash, byte| mix(hash, byte.into()));
        let text = data.storage_type().is_string();
        let mut sum = 0_u64;
        for row in (0..sample.len()).filter(|&row| sample[row]) {
            let word = match data.get_num(row) {
                Some(StataNum::Finite(value)) => (value + 0.0).to_bits(),
                Some(StataNum::Missing(code)) => code as u64,
                None if text => match cell_key(session, name, row) {
                    Some(CellKey::Bytes(bytes)) => {
                        bytes.iter().fold(1, |hash, &byte| mix(hash, byte.into()))
                    }
                    _ => 0,
                },
                None => 0,
            };
            sum = sum.wrapping_add(mix(mix(kind, word), 1));
        }
        hash_sum = mix(hash_sum, sum);
        hash_xor = mix(hash_xor, sum.rotate_left(32));
    }
    Ok(AregSampleSignature {
        n_esample: sample.iter().filter(|&&row| row).count(),
        absorb_var: String::new(),
        weight_expr: None,
        hash_sum,
        hash_xor,
    })
}
