//! Log likelihoods of Poisson and negative binomial outcomes: for one row, and for a block of rows
//! at a time.
//!
//! In a block every number has the bits of the function for one row, by the same operations in the
//! same order. What depends only on the outcome is computed once for each different outcome, and
//! `exp`, `ln` and `ln_1p` for many rows at a time.

use std::collections::HashMap;
use std::f64::consts::{E, PI};
use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;
use statrs::consts::{LN_2_SQRT_E_OVER_PI, LN_PI};
use statrs::function::gamma::ln_gamma;

use crate::dataset::FxBuildHasher;
use crate::estimation::heavy_math::{LN_SQRT_2PI, digamma_diff, ln_gamma_diff, trigamma_diff};
use crate::estimation::row_blocks::ROWS;
use crate::parallel::for_each_task;

/// Different outcomes whose numbers one thread computes at a time.
const OUTCOMES: usize = 8 * ROWS;

/// One number for each row of a block.
pub(crate) type Column = [f64; ROWS];

/// `ln Gamma(z)` less Stirling's formula.
pub(crate) fn stirling_error(z: f64) -> f64 {
    if z < 16.0 {
        return ln_gamma(z) - ((z - 0.5) * z.ln() - z + LN_SQRT_2PI);
    }
    let s = 1.0 / (z * z);
    (1.0 / 12.0 - s * (1.0 / 360.0 - s * (1.0 / 1260.0 - s / 1680.0))) / z
}

/// `ln Gamma(y + m) - ln Gamma(m) - y ln(m)`, also for a `y` that is not small beside a large `m`.
fn ln_rising(y: f64, m: f64) -> f64 {
    if y > 64.0 && m > 1e5 {
        return (y + m - 0.5) * (y / m).ln_1p() - y + stirling_error(y + m) - stirling_error(m);
    }
    ln_gamma_diff(y, m) - y * m.ln()
}

/// [`digamma_diff`] and [`trigamma_diff`].
#[inline]
fn polygamma_diffs(y: f64, m: f64) -> [f64; 2] {
    let whole = y as u8;
    if whole <= 64 && f64::from(whole) == y {
        let mut sums = [0.0; 2];
        for j in 0..whole {
            let d = m + f64::from(j);
            sums[0] += 1.0 / d;
            sums[1] -= 1.0 / (d * d);
        }
        return sums;
    }
    [digamma_diff(y, m), trigamma_diff(y, m)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NbDispersion {
    Mean,
    Constant,
}

/// `alpha` or `delta` at its logarithm `theta`.
fn dispersion(theta: f64) -> f64 {
    theta.clamp(-35.0, 35.0).exp()
}

/// NB2 (`dispersion(mean)`) of one outcome.
#[derive(Clone, Copy)]
struct Nb2 {
    y: f64,
    eta: f64,
    mu: f64,
    alpha: f64,
    /// `1 / alpha`.
    m: f64,
    /// `ln(1 + alpha mu)`.
    ln1p: f64,
}

impl Nb2 {
    /// The log likelihood. `constant` is `ln_rising(y, m) - ln(y!)`.
    #[inline(always)]
    fn ll(self, constant: f64) -> f64 {
        constant + self.y * self.eta - (self.m + self.y) * self.ln1p
    }

    /// The derivatives by `eta` and `ln(alpha)`, then the second ones by `eta`, by both and by
    /// `ln(alpha)`, given [`polygamma_diffs`].
    #[inline(always)]
    fn derivs(self, [digamma, trigamma]: [f64; 2]) -> [f64; 5] {
        let Self {
            y, mu, alpha, m, ..
        } = self;
        let one_plus = 1.0 + alpha * mu;
        let square = one_plus * one_plus;
        let d_eta = (y - mu) / one_plus;
        let d2_eta = -mu * (1.0 + alpha * y) / square;
        let g_theta = -m * (digamma - self.ln1p + alpha * (mu - y) / one_plus);
        let d2_eta_theta = -alpha * mu * (y - mu) / square;
        let d2_theta = -g_theta + m * m * trigamma + (alpha * mu * mu + y) / square;
        [d_eta, g_theta, d2_eta, d2_eta_theta, d2_theta]
    }
}

/// Whether an outcome of [`Nb2`] is as good as a Poisson one.
#[inline(always)]
fn nb2_is_poisson(alpha: f64, mu: f64) -> bool {
    alpha * mu < 1e-12 && alpha < 1e-12
}

/// Whether the squares in the derivatives of [`Nb2`] overflow.
#[inline(always)]
fn nb2_overflows(alpha: f64, mu: f64) -> bool {
    alpha * mu > 1e100
}

/// Evaluate NB2 (`dispersion(mean)`) log-likelihood and derivatives w.r.t. `(eta, theta = ln alpha)`.
#[inline]
pub(crate) fn nb2_obs_derivs(y: f64, eta: f64, theta: f64) -> (f64, f64, f64, f64, f64, f64) {
    let (mu, alpha) = (eta.exp(), dispersion(theta));
    if nb2_is_poisson(alpha, mu) {
        // Exact Poisson limit as alpha -> 0
        let ll = y * eta - mu - ln_gamma(y + 1.0);
        let d_eta = y - mu;
        let d2_eta = -mu;
        return (ll, d_eta, 0.0, d2_eta, 0.0, 0.0);
    }
    let (am, m) = (alpha * mu, 1.0 / alpha);
    let row = Nb2 {
        y,
        eta,
        mu,
        alpha,
        m,
        ln1p: am.ln_1p(),
    };
    let ll = row.ll(ln_rising(y, m) - ln_gamma(y + 1.0));
    let polygammas = polygamma_diffs(y, m);
    let [d_eta, g_theta, d2_eta, d2_eta_theta, d2_theta] = row.derivs(polygammas);
    if nb2_overflows(alpha, mu) {
        let one_plus = 1.0 + am;
        let (share, rest) = (am / one_plus, mu / one_plus);
        let d2_theta = -g_theta + m * m * polygammas[1] + share * rest;
        return (ll, -rest, g_theta, 0.0, share * rest, d2_theta);
    }
    (ll, d_eta, g_theta, d2_eta, d2_eta_theta, d2_theta)
}

/// NB1 (`dispersion(constant)`) of one outcome, with everything that does not depend on `eta`.
#[derive(Clone, Copy)]
pub(crate) struct Nb1Row {
    y: f64,
    delta: f64,
    /// `ln(1 / (1 + delta))`.
    ln_p: f64,
    ln_factorial: f64,
}

impl Nb1Row {
    #[inline]
    pub(crate) fn new(y: f64, theta: f64) -> Self {
        let delta = dispersion(theta);
        Self {
            y,
            delta,
            ln_p: -delta.ln_1p(),
            ln_factorial: ln_gamma(y + 1.0),
        }
    }

    /// Whether the outcome is as good as a Poisson one.
    fn is_poisson(self) -> bool {
        self.delta < 1e-12
    }

    #[inline]
    pub(crate) fn ll(self, eta: f64) -> f64 {
        let m = eta.exp() / self.delta;
        self.ll_with(eta, m, ln_rising(self.y, m))
    }

    /// [`Self::ll`], given `m = exp(eta) / delta` and `ln_rising(y, m)`.
    #[inline(always)]
    fn ll_with(self, eta: f64, m: f64, rising: f64) -> f64 {
        let Self { y, ln_p, .. } = self;
        // ln(1 - p) = theta + ln_p, and so y * ln(m) + y * ln(1 - p) = y * (eta + ln_p).
        rising - self.ln_factorial + m * ln_p + y * (eta + ln_p)
    }

    /// The derivatives by `eta` and `theta = ln(delta)`, then the second ones by `eta`, by both and
    /// by `theta`.
    #[inline]
    pub(crate) fn derivs(self, eta: f64) -> [f64; 5] {
        let mu = eta.exp();
        self.derivs_with(mu, polygamma_diffs(self.y, mu / self.delta))
    }

    /// [`Self::derivs`], given `mu = exp(eta)` and [`polygamma_diffs`].
    #[inline(always)]
    fn derivs_with(self, mu: f64, [digamma, t_term]: [f64; 2]) -> [f64; 5] {
        let Self { y, delta, .. } = self;
        let (m, p) = (mu / delta, 1.0 / (1.0 + delta));
        let d_term = digamma + self.ln_p;
        let d_eta = m * d_term;
        let d2_eta = m * d_term + m * m * t_term;
        let d_theta = -m * d_term + p * (y - mu);
        let d2_eta_theta = -m * d_term - m * m * t_term - p * mu;
        let one_m_p = 1.0 - p;
        let d2_theta = m * d_term + m * m * t_term + p * (mu - one_m_p * (y - mu));
        [d_eta, d_theta, d2_eta, d2_eta_theta, d2_theta]
    }
}

/// Evaluate NB1 (`dispersion(constant)`) log-likelihood and derivatives w.r.t. `(eta, theta = ln delta)`.
#[inline]
pub(crate) fn nb1_obs_derivs(y: f64, eta: f64, theta: f64) -> (f64, f64, f64, f64, f64, f64) {
    let row = Nb1Row::new(y, theta);
    if row.is_poisson() {
        let mu = eta.exp();
        return (y * eta - mu - row.ln_factorial, y - mu, 0.0, -mu, 0.0, 0.0);
    }
    let [d_eta, d_theta, d2_eta, d2_eta_theta, d2_theta] = row.derivs(eta);
    (row.ll(eta), d_eta, d_theta, d2_eta, d2_eta_theta, d2_theta)
}

/// The outcomes of a count model. There are usually far fewer different ones than rows.
pub(crate) struct Counts<'a> {
    pub(crate) y: &'a [f64],
    /// The place of each outcome in `different`.
    places: Vec<u32>,
    different: Vec<f64>,
    /// `ln(y!)` of each different outcome.
    ln_factorial: Vec<f64>,
    /// Threads for the numbers of the different outcomes.
    threads: usize,
}

impl<'a> Counts<'a> {
    pub(crate) fn new(y: &'a [f64], threads: usize) -> Self {
        // Small whole numbers need no search.
        const SMALL: usize = 1 << 12;
        const NEW: u32 = u32::MAX;
        let mut small = vec![NEW; SMALL];
        let mut others: HashMap<u64, u32, FxBuildHasher> = HashMap::default();
        let mut different = Vec::new();
        let place = |&y: &f64| {
            let whole = y as usize;
            let place = if whole < SMALL && whole as f64 == y {
                &mut small[whole]
            } else {
                others.entry(y.to_bits()).or_insert(NEW)
            };
            if *place == NEW {
                *place = different.len() as u32;
                different.push(y);
            }
            *place
        };
        let places = y.iter().map(place).collect();
        let mut ln_factorial: Vec<f64> = different.iter().map(|y| y + 1.0).collect();
        for_each_task(
            threads,
            ln_factorial.chunks_mut(OUTCOMES).collect(),
            |numbers| {
                for numbers in numbers.chunks_mut(ROWS) {
                    Arch::new().dispatch(LnGammas(numbers));
                }
            },
        );
        Self {
            y,
            places,
            different,
            ln_factorial,
            threads,
        }
    }

    pub(crate) fn different(&self) -> &[f64] {
        &self.different
    }

    /// `ln(y!)` of each different outcome.
    pub(crate) fn ln_factorials(&self) -> &[f64] {
        &self.ln_factorial
    }

    /// The numbers of the outcomes of `rows`, from a table for the different ones.
    #[inline]
    pub(crate) fn look_up(&self, table: &[f64], rows: &Range<usize>) -> Column {
        let mut found = [0.0; ROWS];
        for (found, &place) in found.iter_mut().zip(&self.places[rows.clone()]) {
            *found = table[place as usize];
        }
        found
    }

    pub(crate) fn outcomes(&self, rows: &Range<usize>) -> Column {
        let mut y = [0.0; ROWS];
        y[..rows.len()].copy_from_slice(&self.y[rows.clone()]);
        y
    }

    /// The Poisson log likelihood of each of the `rows`, and the mean in `mu`.
    pub(crate) fn poisson(
        &self,
        rows: Range<usize>,
        eta: &Column,
        mu: &mut Column,
        ll: &mut Column,
    ) {
        let (n, y) = (rows.len(), self.outcomes(&rows));
        let ln_factorial = self.look_up(&self.ln_factorial, &rows);
        mu[..n].copy_from_slice(&eta[..n]);
        vmath::exp(&mut mu[..n]);
        for k in 0..n {
            ll[k] = y[k] * eta[k] - mu[k] - ln_factorial[k];
        }
    }

    /// The mean-dispersion model where `ln(alpha)` is `theta` for all rows. Without `derivs` it has
    /// only the log likelihood.
    pub(crate) fn mean_dispersion(&self, theta: f64, derivs: bool) -> MeanDispersion<'_> {
        let m = [1.0 / dispersion(theta); ROWS];
        let outcomes = self.different.len();
        let mut constants = vec![0.0; outcomes];
        let [mut digamma, mut trigamma] = [(); 2].map(|()| vec![0.0; outcomes]);
        let tasks = (constants
            .chunks_mut(OUTCOMES)
            .zip(self.different.chunks(OUTCOMES)))
        .zip(self.ln_factorial.chunks(OUTCOMES))
        .zip(
            digamma
                .chunks_mut(OUTCOMES)
                .zip(trigamma.chunks_mut(OUTCOMES)),
        );
        for_each_task(
            self.threads,
            tasks.collect(),
            |(((constants, all), ln_factorial), (digamma, trigamma))| {
                for start in (0..all.len()).step_by(ROWS) {
                    let own = start..all.len().min(start + ROWS);
                    let (n, mut y) = (own.len(), [0.0; ROWS]);
                    y[..n].copy_from_slice(&all[own.clone()]);
                    let found = risings(n, &y, &m, derivs);
                    for (k, i) in own.clone().enumerate() {
                        constants[i] = found.rising[k] - ln_factorial[i];
                    }
                    digamma[own.clone()].copy_from_slice(&found.digamma[..n]);
                    trigamma[own].copy_from_slice(&found.trigamma[..n]);
                }
            },
        );
        MeanDispersion {
            counts: self,
            theta,
            constants,
            digamma,
            trigamma,
        }
    }

    /// The log likelihood of the mean-dispersion model for each of the `rows` with its own
    /// `ln(alpha)`, `theta`, and the derivatives if there is space for them: the numbers of
    /// [`nb2_obs_derivs`].
    pub(crate) fn own_dispersions(
        &self,
        rows: Range<usize>,
        eta: &Column,
        theta: &Column,
        out: &mut [Column],
    ) {
        let (n, y) = (rows.len(), self.outcomes(&rows));
        let mut alpha = theta.map(|theta| theta.clamp(-35.0, 35.0));
        vmath::exp(&mut alpha[..n]);
        let m = alpha.map(|alpha| 1.0 / alpha);
        let Risings {
            rising,
            digamma,
            trigamma,
        } = risings(n, &y, &m, out.len() > 1);
        let ln_factorial = self.look_up(&self.ln_factorial, &rows);
        Arch::new().dispatch(Nb2Rows {
            n,
            y,
            eta,
            theta,
            alpha,
            m,
            constant: std::array::from_fn(|k| rising[k] - ln_factorial[k]),
            digamma,
            trigamma,
            out,
        });
    }

    /// The log likelihood of the constant-dispersion model for each of the `rows`, and the
    /// derivatives if there is space for them: the numbers of [`nb1_obs_derivs`].
    pub(crate) fn constant_dispersion(
        &self,
        rows: Range<usize>,
        eta: &Column,
        theta: f64,
        out: &mut [Column],
    ) {
        let (n, y) = (rows.len(), self.outcomes(&rows));
        let row = Nb1Row::new(0.0, theta);
        if row.is_poisson() {
            for k in 0..n {
                put_row(out, k, nb1_obs_derivs(y[k], eta[k], theta));
            }
            return;
        }
        Arch::new().dispatch(Nb1Rows {
            n,
            row,
            y,
            eta,
            ln_factorial: self.look_up(&self.ln_factorial, &rows),
            out,
        });
    }
}

/// Puts those numbers of row `k` into `out` that it has space for.
fn put_row(out: &mut [Column], k: usize, row: (f64, f64, f64, f64, f64, f64)) {
    let row = [row.0, row.1, row.2, row.3, row.4, row.5];
    out.iter_mut().zip(row).for_each(|(out, v)| out[k] = v);
}

/// See [`Counts::mean_dispersion`].
pub(crate) struct MeanDispersion<'a> {
    counts: &'a Counts<'a>,
    theta: f64,
    /// For each different outcome: `ln_rising(y, m) - ln(y!)` and [`polygamma_diffs`].
    constants: Vec<f64>,
    digamma: Vec<f64>,
    trigamma: Vec<f64>,
}

impl MeanDispersion<'_> {
    /// The log likelihood of each of the `rows`, and the derivatives if there is space for them: the
    /// numbers of [`nb2_obs_derivs`].
    pub(crate) fn rows(&self, rows: Range<usize>, eta: &Column, out: &mut [Column]) {
        let counts = self.counts;
        let slopes = |table: &[f64]| match out.len() {
            1 => [0.0; ROWS],
            _ => counts.look_up(table, &rows),
        };
        let alpha = dispersion(self.theta);
        Arch::new().dispatch(Nb2Rows {
            n: rows.len(),
            y: counts.outcomes(&rows),
            eta,
            theta: &[self.theta; ROWS],
            alpha: [alpha; ROWS],
            m: [1.0 / alpha; ROWS],
            constant: counts.look_up(&self.constants, &rows),
            digamma: slopes(&self.digamma),
            trigamma: slopes(&self.trigamma),
            out,
        });
    }
}

/// The first `n` rows of a block of the mean-dispersion model; see [`Nb2`].
struct Nb2Rows<'a> {
    n: usize,
    y: Column,
    eta: &'a Column,
    theta: &'a Column,
    alpha: Column,
    m: Column,
    constant: Column,
    digamma: Column,
    trigamma: Column,
    out: &'a mut [Column],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Nb2Rows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self {
            n,
            y,
            eta,
            theta,
            alpha,
            m,
            constant,
            digamma,
            trigamma,
            out,
        } = self;
        let mut mu = *eta;
        vmath::exp(&mut mu[..n]);
        let mut ln1p: Column = std::array::from_fn(|k| alpha[k] * mu[k]);
        vmath::ln_1p(&mut ln1p[..n]);
        let row = |k: usize| Nb2 {
            y: y[k],
            eta: eta[k],
            mu: mu[k],
            alpha: alpha[k],
            m: m[k],
            ln1p: ln1p[k],
        };
        for k in 0..n {
            out[0][k] = row(k).ll(constant[k]);
        }
        if let [_, d_eta, d_theta, d2_eta, d2_eta_theta, d2_theta] = out {
            for k in 0..n {
                [
                    d_eta[k],
                    d_theta[k],
                    d2_eta[k],
                    d2_eta_theta[k],
                    d2_theta[k],
                ] = row(k).derivs([digamma[k], trigamma[k]]);
            }
        }
        let special = |k: usize| nb2_is_poisson(alpha[k], mu[k]) | nb2_overflows(alpha[k], mu[k]);
        if (0..n).fold(false, |any, k| any | special(k)) {
            for k in (0..n).filter(|&k| special(k)) {
                put_row(out, k, nb2_obs_derivs(y[k], eta[k], theta[k]));
            }
        }
    }
}

/// The first `n` rows of a block of the constant-dispersion model. `row` has their `delta`.
struct Nb1Rows<'a> {
    n: usize,
    row: Nb1Row,
    y: Column,
    eta: &'a Column,
    ln_factorial: Column,
    out: &'a mut [Column],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Nb1Rows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self {
            n,
            row,
            y,
            eta,
            ln_factorial,
            out,
        } = self;
        let mut mu = *eta;
        vmath::exp(&mut mu[..n]);
        let m: Column = std::array::from_fn(|k| mu[k] / row.delta);
        let found = risings(n, &y, &m, out.len() > 1);
        let row = |k: usize| Nb1Row {
            y: y[k],
            ln_factorial: ln_factorial[k],
            ..row
        };
        for k in 0..n {
            out[0][k] = row(k).ll_with(eta[k], m[k], found.rising[k]);
        }
        if let [_, d_eta, d_theta, d2_eta, d2_eta_theta, d2_theta] = out {
            for k in 0..n {
                [
                    d_eta[k],
                    d_theta[k],
                    d2_eta[k],
                    d2_eta_theta[k],
                    d2_theta[k],
                ] = row(k).derivs_with(mu[k], [found.digamma[k], found.trigamma[k]]);
            }
        }
    }
}

/// `ln P(y > 0)` of the first rows of a block with means `mu`, and its derivatives by `eta` and by
/// `theta`, the logarithm of the dispersion, if there is space for them. The result tells the rows
/// that need the function for one row, because the probability is tiny.
pub(crate) fn ln_positive(
    kind: NbDispersion,
    theta: f64,
    mu: &[f64],
    out: &mut [Column],
) -> [bool; ROWS] {
    let par = dispersion(theta);
    if par < 1e-12 {
        // As good as Poisson outcomes.
        return [true; ROWS];
    }
    Arch::new().dispatch(LnPositive { kind, par, mu, out })
}

/// See [`ln_positive`].
struct LnPositive<'a> {
    kind: NbDispersion,
    /// `exp(theta)`
    par: f64,
    mu: &'a [f64],
    out: &'a mut [Column],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for LnPositive<'_> {
    type Output = [bool; ROWS];

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Self::Output {
        let Self { kind, par, mu, out } = self;
        let n = mu.len();
        // The size of the negative binomial distribution, `ln(1 + par)` or `ln(1 + par mu)`, and
        // `ln P(0)`.
        let [mut size, mut logs, mut ln_zero] = [[0.0; ROWS]; 3];
        match kind {
            NbDispersion::Mean => {
                size = [1.0 / par; ROWS];
                logs.iter_mut().zip(mu).for_each(|(v, mu)| *v = par * mu);
                vmath::ln_1p(&mut logs[..n]);
            }
            NbDispersion::Constant => {
                size.iter_mut().zip(mu).for_each(|(v, mu)| *v = mu / par);
                logs = [par.ln_1p(); ROWS];
            }
        }
        let mut needs_one = [false; ROWS];
        for k in 0..n {
            ln_zero[k] = -size[k] * logs[k];
            needs_one[k] = -ln_zero[k] < 1e-12;
        }
        let mut positive = ln_zero;
        vmath::exp_m1(&mut positive[..n]);
        positive[..n].iter_mut().for_each(|v| *v = -*v);
        // A zero outcome is nearly impossible.
        let certain = |k: usize| ln_zero[k] < -50.0;
        let ln_positive = &mut out[0];
        ln_positive[..n].copy_from_slice(&positive[..n]);
        vmath::ln(&mut ln_positive[..n]);
        for (k, v) in ln_positive[..n].iter_mut().enumerate() {
            *v = if certain(k) { 0.0 } else { *v };
        }
        if let [_, d_eta, d_theta] = out {
            let mut ratio = ln_zero;
            vmath::exp(&mut ratio[..n]);
            for k in 0..n {
                let ratio = ratio[k] / positive[k];
                let (q, by_eta) = match kind {
                    NbDispersion::Mean => {
                        let q = 1.0 / (1.0 + par * mu[k]);
                        (q, -mu[k] * q)
                    }
                    NbDispersion::Constant => (1.0 / (1.0 + par), ln_zero[k]),
                };
                let by_theta = size[k] * logs[k] - mu[k] * q;
                d_eta[k] = if certain(k) { 0.0 } else { -ratio * by_eta };
                d_theta[k] = if certain(k) { 0.0 } else { -ratio * by_theta };
            }
        }
        needs_one
    }
}

/// [`ln_rising`] and [`polygamma_diffs`] of each row of a block.
struct Risings {
    rising: Column,
    digamma: Column,
    trigamma: Column,
}

/// The first `n` rows, with [`polygamma_diffs`] only if there are `slopes`.
fn risings(n: usize, y: &Column, m: &Column, slopes: bool) -> Risings {
    let [mut rising, mut digamma, mut trigamma] = [[0.0; ROWS]; 3];
    // The rows where it is a difference of two `ln_gamma`, and the arguments of these.
    let (mut list, mut count) = ([0_u16; ROWS], 0);
    let [mut above, mut below, mut ln_m] = [[0.0; ROWS]; 3];
    for k in 0..n {
        let (y, m) = (y[k], m[k]);
        if y > 0.0 && m > 0.0 && m <= 1e5 {
            list[count] = k as u16;
            (above[count], below[count], ln_m[count]) = (y + m, m, m);
            count += 1;
        } else if !(y == 0.0 && m > 0.0 && m.is_finite()) {
            rising[k] = ln_rising(y, m);
        }
    }
    ln_gammas(&mut above[..count]);
    ln_gammas(&mut below[..count]);
    vmath::ln(&mut ln_m[..count]);
    for (j, &k) in list[..count].iter().enumerate() {
        let k = usize::from(k);
        rising[k] = above[j] - below[j] - y[k] * ln_m[j];
    }
    if slopes {
        for k in 0..n {
            [digamma[k], trigamma[k]] = polygamma_diffs(y[k], m[k]);
        }
    }
    Risings {
        rising,
        digamma,
        trigamma,
    }
}

/// Replaces up to [`ROWS`] numbers `m` by [`ln_gamma_diff`] of the outcomes `y` and them.
pub(crate) fn ln_gamma_diffs(y: &[f64], m: &mut [f64]) {
    // The rows where it is a difference of two `ln_gamma`, and the arguments of these.
    let (mut list, mut count) = ([0_u16; ROWS], 0);
    let [mut above, mut below] = [[0.0; ROWS]; 2];
    for (k, (&y, m)) in y.iter().zip(&mut *m).enumerate() {
        if y > 0.0 && *m > 0.0 && *m <= 1e5 {
            list[count] = k as u16;
            (above[count], below[count]) = (y + *m, *m);
            count += 1;
        } else {
            *m = ln_gamma_diff(y, *m);
        }
    }
    ln_gammas(&mut above[..count]);
    ln_gammas(&mut below[..count]);
    for (&k, (above, below)) in list[..count].iter().zip(above.iter().zip(&below)) {
        m[usize::from(k)] = above - below;
    }
}

/// Replaces up to [`ROWS`] numbers `m` by [`digamma_diff`] of the outcomes `y` and them.
pub(crate) fn digamma_diffs_of(y: &[f64], m: &mut [f64]) {
    polygamma_diffs_of(y, m, digamma_diff, false);
}

/// Replaces up to [`ROWS`] numbers `m` by [`trigamma_diff`] of the outcomes `y` and them.
pub(crate) fn trigamma_diffs_of(y: &[f64], m: &mut [f64]) {
    polygamma_diffs_of(y, m, trigamma_diff, true);
}

/// `of_one` for each row. For a small whole number `y`, that is a sum of `y` terms: of `1 / (m + j)`,
/// or of `-1 / (m + j)^2` if they are `squared`.
fn polygamma_diffs_of(y: &[f64], m: &mut [f64], of_one: fn(f64, f64) -> f64, squared: bool) {
    // The outcomes for which it is a sum with so many terms.
    const MOST: usize = 64;
    let terms = |y: f64| {
        let whole = usize::from(y as u8);
        (whole <= MOST && whole as f64 == y).then_some(whole)
    };
    // How many rows have more terms than that. They come first here, so the loop for one term goes
    // through rows that all have it.
    let mut more = [0_usize; MOST + 1];
    for (&y, m) in y.iter().zip(&mut *m) {
        match terms(y) {
            Some(terms) => more[..terms].iter_mut().for_each(|more| *more += 1),
            None => *m = of_one(y, *m),
        }
    }
    let mut next = more;
    let (mut rows, mut own) = ([0_u16; ROWS], [0.0; ROWS]);
    let mut listed = 0;
    for (k, (&y, m)) in y.iter().zip(&*m).enumerate() {
        if let Some(terms) = terms(y) {
            let place = &mut next[terms];
            (rows[*place], own[*place]) = (k as u16, *m);
            *place += 1;
            listed += 1;
        }
    }
    let mut sums = [0.0; ROWS];
    Arch::new().dispatch(Harmonic {
        m: &own,
        more: &more[..MOST],
        squared,
        sums: &mut sums,
    });
    for (&k, sum) in rows[..listed].iter().zip(sums) {
        m[usize::from(k)] = sum;
    }
}

/// Adds `1 / (m + j)`, or `-1 / (m + j)^2`, for each `j` to the first `more[j]` of the sums.
struct Harmonic<'a> {
    m: &'a Column,
    more: &'a [usize],
    squared: bool,
    sums: &'a mut Column,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Harmonic<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        for (j, &rows) in self.more.iter().enumerate() {
            if rows == 0 {
                return;
            }
            let sums = self.sums[..rows].iter_mut().zip(self.m);
            if self.squared {
                for (sum, m) in sums {
                    let d = m + j as f64;
                    *sum -= 1.0 / (d * d);
                }
            } else {
                for (sum, m) in sums {
                    *sum += 1.0 / (m + j as f64);
                }
            }
        }
    }
}

/// `ln(y!)` of each of the outcomes.
pub(crate) fn ln_factorials(y: &[f64]) -> Vec<f64> {
    let (table, mut all) = (LnFactorials::up_to(y), y.to_vec());
    all.chunks_mut(ROWS).for_each(|y| table.of(y));
    all
}

/// `ln(y!)`, from a table for whole numbers that are not large.
pub(crate) struct LnFactorials(Vec<f64>);

impl LnFactorials {
    /// With a table that is worth it for these `values`.
    pub(crate) fn up_to(values: &[f64]) -> Self {
        let most = values.len().min(1 << 12);
        let whole = |&&v: &&f64| (v as usize) < most && (v as usize) as f64 == v;
        let top = values
            .iter()
            .filter(whole)
            .fold(0.0, |top: f64, &v| top.max(v));
        let mut table: Vec<f64> = (0..=top as usize).map(|y| y as f64 + 1.0).collect();
        table.chunks_mut(ROWS).for_each(ln_gammas);
        Self(table)
    }

    /// Replaces up to [`ROWS`] numbers `y >= 0` by `ln Gamma(y + 1)`.
    pub(crate) fn of(&self, y: &mut [f64]) {
        let Self(table) = self;
        let known = |y: f64| (y as usize) < table.len() && (y as usize) as f64 == y;
        if y.iter().all(|&y| known(y)) {
            y.iter_mut().for_each(|y| *y = table[*y as usize]);
        } else {
            y.iter_mut().for_each(|y| *y += 1.0);
            ln_gammas(y);
        }
    }
}

/// Replaces up to [`ROWS`] positive numbers by [`ln_gamma`] of them.
pub(crate) fn ln_gammas(x: &mut [f64]) {
    Arch::new().dispatch(LnGammas(x));
}

/// See [`ln_gammas`].
struct LnGammas<'a>(&'a mut [f64]);

/// The constants of [`ln_gamma`].
const GAMMA_R: f64 = 10.900511;
#[allow(clippy::excessive_precision)]
const GAMMA_DK: [f64; 11] = [
    2.48574089138753565546e-5,
    1.05142378581721974210,
    -3.45687097222016235469,
    4.51227709466894823700,
    -2.98285225323576655721,
    1.05639711577126713077,
    -1.95428773191645869583e-1,
    1.70970543404441224307e-2,
    -5.71926117404305781283e-4,
    4.63399473359905636708e-6,
    -2.71994908488607703910e-9,
];

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for LnGammas<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self(x) = self;
        let n = x.len();
        let (mut sums, mut powers) = ([GAMMA_DK[0]; ROWS], [0.0; ROWS]);
        let (sums, powers) = (&mut sums[..n], &mut powers[..n]);
        for (j, d) in GAMMA_DK.iter().enumerate().skip(1) {
            let j = j as f64;
            for (sum, &x) in sums.iter_mut().zip(&*x) {
                *sum += d / if x < 0.5 { j - x } else { x + j - 1.0 };
            }
        }
        for (power, &x) in powers.iter_mut().zip(&*x) {
            *power = (if x < 0.5 { 0.5 - x } else { x - 0.5 } + GAMMA_R) / E;
        }
        vmath::ln(sums);
        vmath::ln(powers);
        let logs = sums.iter().zip(&*powers);
        if x.iter().fold(true, |all, &x| all & (x >= 0.5)) {
            for (x, (sum, power)) in x.iter_mut().zip(logs) {
                *x = sum + LN_2_SQRT_E_OVER_PI + (*x - 0.5) * power;
            }
            return;
        }
        for (x, (sum, power)) in x.iter_mut().zip(logs) {
            *x = if *x < 0.5 {
                LN_PI - (PI * *x).sin().ln() - sum - LN_2_SQRT_E_OVER_PI - (0.5 - *x) * power
            } else {
                sum + LN_2_SQRT_E_OVER_PI + (*x - 0.5) * power
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of every size, in no order.
    fn draws(n: usize, seed: u64) -> impl Iterator<Item = f64> {
        let mut state = seed;
        std::iter::repeat_with(move || {
            state = state
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        })
        .take(n)
    }

    fn assert_same(new: f64, old: f64, what: impl std::fmt::Debug) {
        let same = new.to_bits() == old.to_bits() || (new.is_nan() && old.is_nan());
        assert!(same, "{new:?} instead of {old:?} at {what:?}");
    }

    #[test]
    fn log_gammas_of_a_block_have_the_bits_of_the_library() {
        let sizes = [1e-300, 1e-5, 0.3, 1.0, 3.0, 40.0, 1e4, 1e9, 1e300];
        for (seed, size) in sizes.into_iter().enumerate() {
            let x: Vec<f64> = draws(2_000, seed as u64)
                .map(|u| size * (u + 1e-9))
                .collect();
            for x in x.chunks(ROWS) {
                let mut found = x.to_vec();
                ln_gammas(&mut found);
                for (&x, found) in x.iter().zip(found) {
                    assert_same(found, ln_gamma(x), x);
                }
            }
        }
    }

    /// Outcomes with many of the same, whole and not, small and large.
    #[test]
    fn differences_for_many_rows_have_the_bits_of_single_ones() {
        const N: usize = 3_000;
        for kind in 0..6 {
            let y = outcomes(kind, N);
            for (seed, size) in [1.0, 6.0, 25.0].into_iter().enumerate() {
                let m: Vec<f64> = draws(N, seed as u64)
                    .map(|u| (size * (2.0 * u - 1.0)).exp())
                    .collect();
                let [mut gammas, mut digammas] = [m.clone(), m.clone()];
                for (at, y) in y.chunks(ROWS - 3).enumerate() {
                    let own = at * (ROWS - 3)..at * (ROWS - 3) + y.len();
                    ln_gamma_diffs(y, &mut gammas[own.clone()]);
                    digamma_diffs_of(y, &mut digammas[own]);
                }
                for (i, (&y, &m)) in y.iter().zip(&m).enumerate() {
                    let known = [ln_gamma_diff(y, m), digamma_diff(y, m)].map(f64::to_bits);
                    let found = [gammas[i], digammas[i]].map(f64::to_bits);
                    assert_eq!(found, known, "{kind} {y} {m}");
                }
            }
            let known: Vec<u64> = y.iter().map(|y| ln_gamma(y + 1.0).to_bits()).collect();
            let found: Vec<u64> = ln_factorials(&y).into_iter().map(f64::to_bits).collect();
            assert_eq!(found, known, "{kind}");
        }
    }

    fn outcomes(kind: usize, n: usize) -> Vec<f64> {
        let u = draws(n, 77 + kind as u64);
        let outcome = |u: f64| match kind {
            0 => (6.0 * u * u).floor(),
            1 => (300.0 * u * u * u).floor(),
            2 => (4.0 * u).floor() / 2.0,
            3 => 90.0 * u,
            4 if u < 0.5 => 0.0,
            4 => (1.0 / (1.0 - u)).powi(4).floor(),
            _ => 10f64.powf(40.0 * u).floor(),
        };
        u.map(outcome).collect()
    }

    /// Calls `check` for blocks of rows with indexes and logarithms of the dispersion of all sizes.
    fn for_blocks(mut check: impl FnMut(&Counts<'_>, Range<usize>, &Column, &Column)) {
        const N: usize = 1_000;
        for kind in 0..6 {
            let y = outcomes(kind, N);
            let counts = Counts::new(&y, 1);
            for (seed, (size, theta)) in [
                (3.0, 2.0),
                (3.0, 30.0),
                (30.0, 5.0),
                (500.0, 40.0),
                (720.0, 60.0),
                (1.0, 0.0),
            ]
            .into_iter()
            .enumerate()
            {
                let seed = 100 * kind as u64 + seed as u64;
                let index: Vec<f64> = draws(N, seed).map(|u| size * (2.0 * u - 1.0)).collect();
                let theta = draws(N, seed + 50).map(|u| theta * (2.0 * u - 1.0));
                let theta: Vec<f64> = theta.collect();
                for start in (0..N).step_by(ROWS) {
                    let rows = start..N.min(start + ROWS);
                    let column = |v: &[f64]| {
                        let mut column = [0.0; ROWS];
                        column[..rows.len()].copy_from_slice(&v[rows.clone()]);
                        column
                    };
                    let (mut eta, mut theta) = (column(&index), column(&theta));
                    // Rows without a likelihood.
                    (eta[0], eta[1], theta[2]) = (f64::NAN, f64::INFINITY, f64::NAN);
                    check(&counts, rows.clone(), &eta, &theta);
                }
            }
        }
    }

    type Row = (f64, f64, f64, f64, f64, f64);

    fn check_rows(
        y: &[f64],
        found: &[Column],
        eta: &Column,
        theta: impl Fn(usize) -> f64,
        one: impl Fn(f64, f64, f64) -> Row,
    ) {
        for (k, &y) in y.iter().enumerate() {
            let old = one(y, eta[k], theta(k));
            let old = [old.0, old.1, old.2, old.3, old.4, old.5];
            for (j, (found, old)) in found.iter().zip(old).enumerate() {
                assert_same(found[k], old, (j, y, eta[k], theta(k)));
            }
        }
    }

    #[test]
    fn blocks_have_the_bits_of_single_rows() {
        for_blocks(|counts, rows, eta, theta| {
            let y = &counts.y[rows.clone()];
            for numbers in [1, 6] {
                let mut out = [[0.0; ROWS]; 6];
                let out = &mut out[..numbers];
                counts.own_dispersions(rows.clone(), eta, theta, out);
                check_rows(y, out, eta, |k| theta[k], nb2_obs_derivs);
                for &theta in &theta[2..8] {
                    let shared = counts.mean_dispersion(theta, numbers > 1);
                    shared.rows(rows.clone(), eta, out);
                    check_rows(y, out, eta, |_| theta, nb2_obs_derivs);
                    counts.constant_dispersion(rows.clone(), eta, theta, out);
                    check_rows(y, out, eta, |_| theta, nb1_obs_derivs);
                }
            }
            let [mut mu, mut ll] = [[0.0; ROWS]; 2];
            counts.poisson(rows, eta, &mut mu, &mut ll);
            for (k, &y) in y.iter().enumerate() {
                assert_same(mu[k], eta[k].exp(), eta[k]);
                let old = y * eta[k] - eta[k].exp() - ln_gamma(y + 1.0);
                assert_same(ll[k], old, (y, eta[k]));
            }
        });
    }

    /// The numbers of single rows as they were before the blocks: sums of [`digamma_diff`] and the
    /// like one after the other.
    #[test]
    fn both_polygammas_have_the_bits_of_each() {
        for kind in 0..6 {
            for (y, u) in outcomes(kind, 2_000).into_iter().zip(draws(2_000, 5)) {
                let m = 10f64.powf(20.0 * u - 8.0);
                let [first, second] = polygamma_diffs(y, m);
                assert_same(first, digamma_diff(y, m), (y, m));
                assert_same(second, trigamma_diff(y, m), (y, m));
            }
            let y = outcomes(kind, ROWS);
            let m: Vec<f64> = draws(ROWS, 7).map(|u| 10f64.powf(20.0 * u - 8.0)).collect();
            let [mut first, mut second] = [m.clone(), m.clone()];
            digamma_diffs_of(&y, &mut first);
            trigamma_diffs_of(&y, &mut second);
            for (k, (&y, &m)) in y.iter().zip(&m).enumerate() {
                assert_same(first[k], digamma_diff(y, m), (y, m));
                assert_same(second[k], trigamma_diff(y, m), (y, m));
            }
        }
    }
}
